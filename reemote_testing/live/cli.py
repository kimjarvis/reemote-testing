"""Command-line interface for live fixture validation and execution."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from .manifest import load_manifest, load_scenario_cases, validate_tree
from .schema import FAMILIES, SchemaError
from .seeds import format_seed_summary_lines, import_seeds
from .session import LiveConfigError, LiveSession, load_inventory


def _add_run_arguments(p: argparse.ArgumentParser, *, harvest: bool) -> None:
    p.add_argument("-i", "--inventory", required=True, help="Path to JSON inventory")
    p.add_argument("--data-root", default="tests/fixtures/live")
    p.add_argument("--manifest", default=None)
    p.add_argument("--family", action="append", choices=list(FAMILIES), default=None)
    p.add_argument("--host", action="append", default=None, help="Host name or glob pattern")
    p.add_argument("--tag", action="append", default=None)
    p.add_argument("--module", action="append", default=None)
    p.add_argument("--attr", action="append", default=None, help="Fact/op attribute filter (repeatable)")
    p.add_argument("--kind", choices=("facts", "operations"), default=None)
    p.add_argument("-k", dest="keyword", default=None, help="Substring filter on scenario id")
    p.add_argument("--allow-system-wide", action="store_true")
    p.add_argument("--preflight", action="store_true", help="Run preflight on selected hosts up front")
    p.add_argument(
        "--capture",
        dest="capture_enabled",
        action="store_true",
        default=harvest,
        help="Write redacted failure diagnostic bundles (default on for harvest)",
    )
    p.add_argument("--no-capture", dest="capture_enabled", action="store_false")
    p.add_argument(
        "--capture-dir",
        default=None,
        help="Spool root (default: .cache/live-captures/<utc-timestamp>)",
    )
    p.add_argument("--report-json", default=None)
    p.add_argument("--junitxml", default=None)
    p.add_argument("--timeout", type=float, default=None)
    p.add_argument("--require-executed", action="store_true")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m reemote_testing.live",
        description="Live fixture validation and SSH scenario runner.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    v = sub.add_parser("validate", help="Offline manifest and scenario schema validation")
    v.add_argument(
        "--data-root",
        default="tests/fixtures/live",
        help="Live scenario data root directory (default: tests/fixtures/live)",
    )
    v.add_argument(
        "--manifest",
        default=None,
        help="Live manifest JSON path (default: <data-root>/manifest.json)",
    )

    r = sub.add_parser("run", help="Run live scenarios against SSH hosts in an inventory")
    _add_run_arguments(r, harvest=False)

    h = sub.add_parser(
        "harvest",
        help="Run live scenarios and harvest differentially verified offline candidates",
    )
    _add_run_arguments(h, harvest=True)

    s = sub.add_parser(
        "seeds",
        help="Borrow offline fixture inputs into staged live seed skeletons (never into tests/)",
    )
    s.add_argument(
        "--offline-dir",
        default="tests/fixtures/modules",
        help="Offline fixture data root (default: tests/fixtures/modules)",
    )
    s.add_argument(
        "--manifest",
        default=None,
        help="Offline manifest JSON path (default: <offline-dir>/../manifest.json)",
    )
    s.add_argument("--module", action="append", default=None, help="Module filter (repeatable)")
    s.add_argument("--attr", action="append", default=None, help="Attribute/op filter (repeatable)")
    s.add_argument("--kind", choices=("facts", "operations"), default=None)
    s.add_argument("--limit", type=int, default=None, help="Max cases per selected leaf directory")
    s.add_argument(
        "--include-disabled",
        action="store_true",
        help="Also borrow from disabled offline manifest entries (default: enabled and alias only)",
    )
    s.add_argument(
        "--out",
        default=".cache/live-seeds",
        help="Staging directory outside tests/ (default: .cache/live-seeds)",
    )
    return parser


def _write_junit(path: Path, suite: Any, secrets: set[str]) -> None:
    from .session import redact

    root = ET.Element("testsuite")
    counters = suite.counters
    root.set("name", "reemote-live")
    root.set("tests", str(len(suite.reports)))
    root.set("failures", str(counters.get("failed_pairs", 0)))
    root.set("skipped", str(counters.get("not_applicable_pairs", 0) + counters.get("disabled_skips", 0)))
    for report in suite.reports:
        case_el = ET.SubElement(
            root,
            "testcase",
            {
                "classname": redact(report.scenario_id, secrets),
                "name": redact(report.host_name, secrets),
            },
        )
        if report.status in ("failed", "quarantined", "blocked"):
            msg = redact(report.error_message or report.message or report.status, secrets)
            fail_el = ET.SubElement(case_el, "failure", {"message": msg or report.status})
            fail_el.text = redact(report.traceback_tail or report.secondary_error or "", secrets)
        elif report.status in ("skipped", "not_applicable"):
            ET.SubElement(
                case_el,
                "skipped",
                {"message": redact(report.message or report.status, secrets) or ""},
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")


def _cmd_validate(args: argparse.Namespace) -> int:
    data_root = Path(args.data_root)
    manifest_path = Path(args.manifest) if args.manifest else data_root / "manifest.json"
    errors = validate_tree(data_root, manifest_path)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        print(f"Live validation failed with {len(errors)} error(s).", file=sys.stderr)
        return 1
    print(f"Live validation OK: {data_root} ({manifest_path})")
    return 0


async def _run_async(args: argparse.Namespace, entries: list[dict[str, Any]], cases: list[Any]):
    async with LiveSession(
        entries=entries,
        allow_system_wide=args.allow_system_wide,
        run_id=None,
        capture_dir=args.capture_dir,
        capture_enabled=args.capture_enabled,
        harvest_enabled=args.subcommand == "harvest",
        families=args.family,
        host_filters=args.host,
        tags=args.tag,
        preflight_upfront=args.preflight,
    ) as session:
        suite = await session.run_all(cases, timeout_override=args.timeout)
    suite.counters = session.summary_counters()
    suite.quarantine = dict(session.quarantine)
    suite.close_errors = list(session.close_errors)
    return suite, session


def _cmd_run(args: argparse.Namespace) -> int:
    entries = load_inventory(args.inventory)
    data_root = Path(args.data_root)
    manifest_path = Path(args.manifest) if args.manifest else data_root / "manifest.json"
    manifest = load_manifest(manifest_path)
    cases = load_scenario_cases(
        manifest,
        data_root,
        kind=args.kind,
        modules=args.module,
        keyword=args.keyword,
        include_disabled=True,
    )
    if args.attr:
        selected_attrs = set(args.attr)
        cases = [c for c in cases if c.key.rsplit(".", 1)[1] in selected_attrs]
    enabled_count = sum(1 for case in cases if case.status == "enabled")

    # Reject bad enabled scenario schemas and unarmed system-wide tier before touching hosts.
    from .manifest import validated_case_data

    system_wide_ids: list[str] = []
    for case in cases:
        if case.status != "enabled":
            continue
        _, data = validated_case_data(case, timeout_override=args.timeout)
        if data["tier"] == "system-wide" and not args.allow_system_wide:
            system_wide_ids.append(case.scenario_id)
    if system_wide_ids:
        raise LiveConfigError(
            "system-wide live scenarios selected without --allow-system-wide: "
            f"{sorted(system_wide_ids)}. Pass --allow-system-wide or narrow --module/-k."
        )

    from datetime import UTC, datetime

    from .capture import guard_capture_root, process_pending_candidates

    spool = None
    if args.capture_enabled or args.subcommand == "harvest":
        default_spool = Path(".cache/live-captures") / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        spool = guard_capture_root(args.capture_dir or default_spool)
        args.capture_dir = str(spool)

    suite, session = asyncio.run(_run_async(args, entries, cases))
    # Synchronous differential replay AFTER asyncio.run has closed its loop.
    pending = getattr(session, "pending_candidates", None) or []
    harvest_report = None
    if spool is not None and (pending or args.subcommand == "harvest"):
        harvest_report = process_pending_candidates(
            pending, spool, secrets=getattr(session, "secrets", set())
        )
    counters = session.summary_counters()
    report_dict = suite.to_dict(secrets_set=session.secrets)
    report_dict["counters"] = counters

    if args.report_json:
        report_path = Path(args.report_json)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report_dict, indent=2, sort_keys=True), encoding="utf-8")
    if args.junitxml:
        _write_junit(Path(args.junitxml), suite, session.secrets)

    print(f"RUN_ID: {session.run_id}")
    print(f"Live counters: {json.dumps(counters, sort_keys=True)}")
    if harvest_report is not None:
        print(
            f"Harvest spool: {harvest_report['capture_dir']} "
            f"verified: {harvest_report['verified_count']} "
            f"rejected: {harvest_report['rejected_count']} "
            f"refused: {harvest_report['refused_count']}"
        )
    for report in suite.reports:
        if report.capture_path:
            print(f"Diagnostic bundle ({report.host_name}): {report.capture_path}")

    if not entries:
        print("0 hosts in inventory; 0 scenarios executed")
    elif not session.selected_hosts:
        print("0 selected hosts matched filters; 0 scenarios executed")
    elif enabled_count == 0:
        print("scenarios_selected: 0; 0 scenarios executed")

    failed_or_quarantined = counters["failed_pairs"] > 0 or counters["quarantined_hosts"] > 0
    if failed_or_quarantined:
        for report in suite.reports:
            if report.status in ("failed", "quarantined", "blocked"):
                print(
                    f"FAILED {report.scenario_id} on {report.host_name} "
                    f"({report.phase}): {report.error_message or report.message}",
                    file=sys.stderr,
                )
        return 1
    if args.require_executed and counters["executed_pairs"] == 0:
        print("--require-executed specified but executed_pairs == 0", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.subcommand == "validate":
            return _cmd_validate(args)
        if args.subcommand in ("run", "harvest"):
            return _cmd_run(args)
        if args.subcommand == "seeds":
            report = import_seeds(
                offline_dir=args.offline_dir,
                manifest_path=args.manifest,
                out=args.out,
                modules=args.module,
                attrs=args.attr,
                kind=args.kind,
                limit=args.limit,
                include_disabled=args.include_disabled,
            )
            for line in format_seed_summary_lines(report):
                print(line)
            if report["errors"]:
                for err in report["errors"]:
                    print(f"SEED ERROR: {err}", file=sys.stderr)
                return 1
            return 0
    except (LiveConfigError, SchemaError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except (OSError, ValueError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    parser.error(f"unknown subcommand {args.subcommand!r}")
    return 2
