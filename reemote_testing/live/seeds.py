"""Borrow scenario inputs from offline fixtures into staged live seed skeletons.

Staged skeletons intentionally omit ``expect``/``expect_exception`` so they
always fail live anti-vacuity schema validation until a human reviews them,
writes real assertions (and ``setup`` pre-state), moves them into
``tests/fixtures/live/``, and updates the live ``manifest.json``.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml

from .schema import (
    FAMILIES,
    FORBIDDEN_KWARG_KEYS,
    SYSTEM_WIDE_OPERATIONS,
    SchemaError,
    validate_scenario,
)

SCENARIO_SUFFIXES = {".yaml", ".yml", ".json"}
DEFAULT_FACT_TIER = "isolated"
DEFAULT_OPERATION_TIER = "system-wide"
STAGING_REPORT_NAME = "import-report.json"

# Conservative reviewed whitelist of operations safe to run at tier ``isolated``
# once their paths/targets point under ``${RUN_DIR}``. Every other operation
# defaults to ``system-wide`` unless a reviewer explicitly downgrades it.
ISOLATED_OPERATIONS = frozenset({"files.file", "files.put"})

# Module-level defaults for operations: package/service/account/system modules
# mutate host-global state and are conservatively ``system-wide``.
MODULE_OPERATION_TIERS: dict[str, str] = {
    "apk": "system-wide",
    "apt": "system-wide",
    "cargo": "system-wide",
    "crontab": "system-wide",
    "dnf": "system-wide",
    "files": DEFAULT_OPERATION_TIER,
    "firewalld": "system-wide",
    "gem": "system-wide",
    "go": "system-wide",
    "iptables": "system-wide",
    "nftables": "system-wide",
    "npm": "system-wide",
    "pip": "system-wide",
    "server": "system-wide",
    "systemd": "system-wide",
    "ufw": "system-wide",
    "uv": "system-wide",
    "yum": "system-wide",
}

HOISTED_KWARG_MAP = {
    "_sudo": "sudo",
    "_su": "su",
    "_doas": "doas",
    "_env": "env",
}

def classify_tier(kind: str, key: str) -> str:
    """Return conservative live tier for ``kind`` ('facts'/'operations') and ``key``."""
    if kind == "facts":
        return DEFAULT_FACT_TIER
    if kind != "operations":
        raise ValueError(f"unknown live kind {kind!r}")
    module_name, _ = key.rsplit(".", 1)
    if key in SYSTEM_WIDE_OPERATIONS:
        return "system-wide"
    if key in ISOLATED_OPERATIONS:
        return "isolated"
    return MODULE_OPERATION_TIERS.get(module_name, DEFAULT_OPERATION_TIER)


def _is_relative_to(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _guard_staging_dir(out_path: Path, offline_dir: Path) -> None:
    forbidden = [offline_dir.resolve(), Path("tests/fixtures").resolve()]
    forbidden.extend(
        parent.resolve() for parent in offline_dir.resolve().parents if parent.name == "fixtures"
    )
    for root in forbidden:
        if _is_relative_to(out_path, root):
            raise ValueError(
                f"seed staging directory {out_path} must not be inside {root}; "
                "stage under .cache/live-seeds (or another non-tree scratch dir)"
            )
    if out_path.exists() and not out_path.is_dir():
        raise ValueError(f"seed staging output exists and is not a directory: {out_path}")


def _safe_part(value: str, label: str) -> str:
    if not value or value in (".", "..") or "/" in value or "\\" in value:
        raise ValueError(f"invalid {label} path component {value!r}")
    return value


def _case_files(leaf_dir: Path) -> list[Path]:
    if not leaf_dir.is_dir():
        return []
    return sorted(
        (
            p
            for p in leaf_dir.iterdir()
            if p.is_file() and p.suffix in SCENARIO_SUFFIXES and not p.name.startswith(".")
        ),
        key=lambda p: p.name,
    )


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(path)


def _load_offline_manifest(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SchemaError(f"cannot load offline manifest {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise SchemaError(f"offline manifest {path} must be a JSON object")
    for section in ("facts", "operations"):
        if section in raw and not isinstance(raw[section], dict):
            raise SchemaError(f"offline manifest section {section!r} must be an object")
    return raw


def _named_op_params(op_func: Any) -> set[str] | None:
    import inspect

    if op_func is None or not callable(op_func):
        return None
    named: set[str] = set()
    for name, param in inspect.signature(op_func).parameters.items():
        if name == "ctx":
            continue
        if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
            named.add(name)
    return named


def _load_case_file(path: Path) -> Mapping[str, Any]:
    # Offline .json files come from pyinfra and may carry trailing commas, which
    # YAML flow syntax accepts; reemote_testing.testgen also loads via safe_load.
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise SchemaError(f"{path}: offline case root must be a mapping")
    return data


def _build_skeleton(
    *,
    kind: str,
    manifest_key: str,
    resolved_key: str,
    entry: Mapping[str, Any],
    case: Mapping[str, Any],
    case_name: str,
    source_path: Path,
    op_func: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    notes: list[str] = []
    review_lines: list[str] = []
    schema_warnings: list[str] = []
    dropped_fields: list[str] = []
    hoisted: list[str] = []

    offline_status = str(entry.get("status") or "unknown")
    original_family = case.get("family", entry.get("family"))

    skeleton: dict[str, Any] = {
        "description": f"Borrowed live seed for {resolved_key} from offline {manifest_key}/{case_name}",
        "tier": classify_tier(kind, resolved_key),
        "seeded_from": _display_path(source_path),
    }

    families: list[str] | None = None
    if isinstance(original_family, str) and original_family in FAMILIES:
        families = [original_family]
        skeleton["families"] = families
    elif original_family is not None:
        notes.append(
            f"offline family {original_family!r} is not a live family {list(FAMILIES)}; reviewer must set families"
        )

    if resolved_key != manifest_key:
        notes.append(f"resolved from offline alias {manifest_key} to {resolved_key}")

    dropped_kwargs: list[str] = []
    unknown_kwargs_dropped: list[str] = []
    hoisted_env_bad = False

    if kind == "facts":
        if "arg" in case:
            skeleton["arg"] = copy.deepcopy(case["arg"])
    else:
        raw_args = case.get("args", [])
        if isinstance(raw_args, list):
            skeleton["args"] = copy.deepcopy(raw_args)
        elif raw_args is not None:
            skeleton["args"] = [copy.deepcopy(raw_args)]
            notes.append(f"offline args was non-list {type(raw_args).__name__}; wrapped in list")
        raw_kwargs = case.get("kwargs") or {}
        if not isinstance(raw_kwargs, Mapping):
            raise SchemaError(f"{source_path}: offline kwargs must be a mapping")
        kwargs = copy.deepcopy(dict(raw_kwargs))

        for pyinfra_key, live_key in HOISTED_KWARG_MAP.items():
            if pyinfra_key in kwargs:
                value = kwargs.pop(pyinfra_key)
                if live_key == "env" and isinstance(value, Mapping):
                    if all(isinstance(v, str) for v in value.values()):
                        value = dict(value)
                    else:
                        value = {str(k): str(v) for k, v in value.items()}
                        hoisted_env_bad = True
                skeleton[live_key] = value
                hoisted.append(live_key)

        declared_dropped = set(entry.get("allowed_dropped_kwargs") or []) | set(
            case.get("allowed_dropped_kwargs") or []
        )
        dropped_set: set[str] = set()
        for key_name in sorted(declared_dropped):
            if key_name in kwargs:
                kwargs.pop(key_name, None)
                dropped_set.add(key_name)
                dropped_kwargs.append(key_name)
        for forbidden_key in sorted(FORBIDDEN_KWARG_KEYS & set(kwargs)):
            kwargs.pop(forbidden_key, None)
            dropped_set.add(forbidden_key)
            if forbidden_key not in dropped_kwargs:
                dropped_kwargs.append(forbidden_key)

        named_params = _named_op_params(op_func)
        if named_params is not None:
            for extra_key in sorted(set(kwargs) - named_params):
                kwargs.pop(extra_key, None)
                unknown_kwargs_dropped.append(extra_key)
                notes.append(f"dropped non-signature kwarg {extra_key!r} from skeleton kwargs")
        skeleton["kwargs"] = kwargs

        if declared_dropped:
            review_lines.append(
                f"# REVIEW: offline fixture relied on dropped kwargs {sorted(declared_dropped)} (allowed_dropped_kwargs); "
                f"removed from kwargs: {sorted(dropped_kwargs)}"
            )
        if hoisted_env_bad:
            review_lines.append("# REVIEW: hoisted _env values stringified; verify before running")

    copied_keys = {"arg", "args", "kwargs", "family"}
    dropped_fields.extend(sorted(set(case.keys()) - copied_keys))
    if "facts" in case and isinstance(case["facts"], Mapping) and case["facts"]:
        stub_facts = sorted(str(k).split(" ", 1)[0] for k in case["facts"])
    else:
        stub_facts = []

    if "local_files" in case:
        review_lines.append(
            "# REVIEW: offline local_files dropped; provide source content via 'io:' strings or setup steps"
        )
        notes.append("offline local_files dropped; manual source-file handling required (use 'io:' or setup)")
    if stub_facts:
        notes.append(
            f"canned facts stubs dropped ({', '.join(stub_facts)}); recreate pre-state with setup or verify real state"
        )
    if "noop_description" in case:
        notes.append(
            "offline case was a no-op case; live run needs setup establishing pre-state or expect.changed adjusted"
        )
    if "require_platform" in case:
        notes.append(
            f"offline controller require_platform={case['require_platform']!r} dropped (not target families)"
        )
    if "exception" in case:
        notes.append(
            f"offline case expected exception {case['exception']!r}; review expect_exception (phase/name)"
        )

    if notes:
        skeleton["notes"] = " | ".join(notes)

    # Non-assertion structural check to flag bad arg/kwarg types early for review.
    try:
        validate_scenario(
            skeleton,
            kind,
            key=resolved_key,
            label=f"seed {resolved_key}/{case_name}",
            require_assertions=False,
        )
    except SchemaError as exc:
        schema_warnings.append(str(exc))
        review_lines.append(f"# REVIEW: schema warning: {exc}")

    review_lines.append(
        "# TODO(live): write real expect (or expect_exception) and setup assertions before moving into tests/fixtures/live/"
    )
    record = {
        "offline_key": manifest_key,
        "resolved_key": resolved_key,
        "kind": kind,
        "case_name": case_name,
        "offline_status": offline_status,
        "source_file": _display_path(source_path),
        "tier": skeleton["tier"],
        "families": skeleton.get("families"),
        "hoisted_globals": hoisted,
        "dropped_kwargs": dropped_kwargs,
        "unknown_kwargs_dropped": unknown_kwargs_dropped,
        "allowed_dropped_kwargs": sorted(set(entry.get("allowed_dropped_kwargs") or [])),
        "dropped_fields": dropped_fields,
        "dropped_fact_stubs": stub_facts,
        "local_files_flagged": "local_files" in case,
        "review_notes": notes,
        "schema_warnings": schema_warnings,
        "_header_comments": review_lines,
    }
    return skeleton, record


def _render_seed_yaml(skeleton: Mapping[str, Any], record: Mapping[str, Any]) -> str:
    header = [
        "# STAGED SEED SKELETON -- NOT RUNNABLE AS-IS (no expect assertions).",
        f"# Source: {record['source_file']} (offline status: {record['offline_status']}).",
        "# Review, add real expect/setup assertions, move to tests/fixtures/live/, and update live manifest.json.",
    ]
    header.extend(record["_header_comments"])
    body = yaml.safe_dump(dict(skeleton), sort_keys=False, allow_unicode=True, default_flow_style=False)
    return "\n".join(header) + "\n" + body


def _unique_stem(base_stem: str, used: set[str]) -> str:
    clean = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in base_stem) or "seed"
    candidate = clean
    index = 2
    while candidate in used:
        candidate = f"{clean}_{index}"
        index += 1
    used.add(candidate)
    return candidate


def _attr_matches(
    attr_filters: list[str] | None,
    module_name: str,
    attr_name: str,
    resolved_key: str,
) -> bool:
    if not attr_filters:
        return True
    manifest_key = f"{module_name}.{attr_name}"
    for spec in attr_filters:
        if spec in (attr_name, manifest_key, resolved_key):
            return True
    return False


def import_seeds(
    offline_dir: str | Path = "tests/fixtures/modules",
    manifest_path: str | Path | None = None,
    *,
    out: str | Path = ".cache/live-seeds",
    modules: Iterable[str] | None = None,
    attrs: Iterable[str] | None = None,
    kind: str | None = None,
    limit: int | None = None,
    include_disabled: bool = False,
) -> dict[str, Any]:
    """Import offline fixture inputs into staged live seed skeletons under ``out``.

    Only ``enabled`` (and ``alias`` resolved to ``target``) offline entries are
    selected by default; ``include_disabled=True`` also borrows from ``disabled``
    entries. Returns the import report dict, also written to
    ``<out>/import-report.json``. Writes nothing outside ``out``.
    """
    offline_path = Path(offline_dir).resolve()
    if not offline_path.is_dir():
        raise ValueError(f"offline fixture directory not found: {offline_path}")
    if manifest_path is None:
        manifest_file = Path(offline_dir).parent / "manifest.json"
    else:
        manifest_file = Path(manifest_path)
    manifest_file = manifest_file.resolve()
    if not manifest_file.is_file():
        raise ValueError(f"offline manifest file not found: {manifest_file}")
    if kind not in (None, "facts", "operations"):
        raise ValueError(f"kind must be 'facts', 'operations' or None, got {kind!r}")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError(f"limit must be a positive integer, got {limit!r}")

    out_path = Path(out).resolve()
    _guard_staging_dir(out_path, offline_path)
    out_path.mkdir(parents=True, exist_ok=True)

    offline_manifest = _load_offline_manifest(manifest_file)
    module_filter = set(modules) if modules else None
    attr_filters = list(attrs) if attrs else None
    allowed_statuses = {"enabled", "alias"} | ({"disabled"} if include_disabled else set())

    # Resolve symbols lazily once per key for signature checks (no network).
    op_cache: dict[str, Any] = {}

    def _op_for(key: str) -> Any:
        if key not in op_cache:
            from .schema import resolve_operation

            try:
                op_cache[key] = resolve_operation(key)
            except SchemaError:
                op_cache[key] = None
        return op_cache[key]

    results: list[dict[str, Any]] = []
    errors: list[str] = []
    skipped_entries: list[dict[str, str]] = []
    used_stems: dict[tuple[str, str], set[str]] = {}
    entries_seen = 0
    entries_selected = 0

    for section in ("facts", "operations"):
        if kind is not None and section != kind:
            continue
        for manifest_key, entry in sorted((offline_manifest.get(section) or {}).items()):
            if not isinstance(entry, dict):
                skipped_entries.append({"key": manifest_key, "reason": "entry is not an object"})
                continue
            entries_seen += 1
            status = str(entry.get("status") or "")
            if status not in allowed_statuses:
                skipped_entries.append({"key": manifest_key, "reason": f"status {status or 'missing'} not selected"})
                continue
            if "." not in manifest_key:
                skipped_entries.append({"key": manifest_key, "reason": "key is not '<module>.<attr>'"})
                continue
            module_name, attr_name = manifest_key.rsplit(".", 1)
            if module_filter is not None and module_name not in module_filter:
                continue

            resolved_key = manifest_key
            if status == "alias":
                target = entry.get("target")
                if not isinstance(target, str) or not target.strip():
                    errors.append(f"{manifest_key}: alias entry has no target")
                    continue
                resolved_key = target if "." in target else f"{module_name}.{target}"
            target_module, target_attr = resolved_key.rsplit(".", 1)

            if not _attr_matches(attr_filters, module_name, attr_name, resolved_key):
                continue
            entries_selected += 1

            case_dir = offline_path / module_name / attr_name
            files = _case_files(case_dir)
            if not files and resolved_key != manifest_key:
                fallback_dir = offline_path / target_module / target_attr
                files = _case_files(fallback_dir)
            if limit is not None:
                files = files[:limit]

            leaf_used = used_stems.setdefault((target_module, target_attr), set())
            for source_file in files:
                try:
                    case = _load_case_file(source_file)
                except (OSError, yaml.YAMLError, SchemaError) as exc:
                    errors.append(str(exc))
                    continue
                case_name = source_file.stem
                try:
                    skeleton, record = _build_skeleton(
                        kind=section,
                        manifest_key=manifest_key,
                        resolved_key=resolved_key,
                        entry=entry,
                        case=case,
                        case_name=case_name,
                        source_path=source_file,
                        op_func=_op_for(resolved_key) if section == "operations" else None,
                    )
                except (SchemaError, ValueError, TypeError) as exc:
                    errors.append(f"{source_file}: {exc}")
                    continue

                safe_mod = _safe_part(target_module, "module")
                safe_attr = _safe_part(target_attr, "attr")
                staged_stem = _unique_stem(case_name, leaf_used)
                target_file = out_path / safe_mod / safe_attr / f"{staged_stem}.yaml"
                target_file.parent.mkdir(parents=True, exist_ok=True)
                target_file.write_text(_render_seed_yaml(skeleton, record), encoding="utf-8")

                record["staged_case_name"] = staged_stem
                record["staged_file"] = str(target_file)
                results.append(record)

    report = {
        "offline_dir": str(offline_path),
        "manifest": str(manifest_file),
        "out": str(out_path),
        "include_disabled": include_disabled,
        "entries_seen": entries_seen,
        "entries_selected": entries_selected,
        "cases_written": len(results),
        "skipped_entries": skipped_entries,
        "errors": errors,
        "results": results,
    }
    (out_path / STAGING_REPORT_NAME).write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def format_seed_summary_lines(report: Mapping[str, Any]) -> list[str]:
    """Human-readable per-file summary lines for CLI and logs."""
    lines: list[str] = []
    for record in report["results"]:
        hoisted = ",".join(record["hoisted_globals"]) or "-"
        dropped = ",".join(record["dropped_kwargs"]) or "-"
        facts = ",".join(record["dropped_fact_stubs"]) or "-"
        line = (
            f"SEED {record['source_file']} -> {record['staged_file']} "
            f"(key={record['resolved_key']} tier={record['tier']} "
            f"hoisted={hoisted} dropped_kwargs={dropped} dropped_facts_stubs={facts})"
        )
        lines.append(line)
        if record["allowed_dropped_kwargs"]:
            lines.append(
                f"  REVIEW: offline fixture relied on allowed_dropped_kwargs "
                f"{record['allowed_dropped_kwargs']} (removed from skeleton kwargs: {record['dropped_kwargs']})"
            )
        if record["local_files_flagged"]:
            lines.append("  REVIEW: local_files dropped; manual source-file handling ('io:' or setup) needed")
        if record["dropped_fact_stubs"]:
            lines.append(
                f"  REVIEW: canned facts stubs dropped {record['dropped_fact_stubs']}; "
                "recreate pre-state via setup"
            )
        for warning in record["schema_warnings"]:
            lines.append(f"  REVIEW: schema warning: {warning}")
    lines.append(
        f"Seeds staged: {report['cases_written']} skeleton(s) from "
        f"{report['entries_selected']} selected offline entr(ies) into {report['out']} "
        f"(errors={len(report['errors'])}; staged skeletons are outside tests/ and fail live anti-vacuity validation)."
    )
    return lines
