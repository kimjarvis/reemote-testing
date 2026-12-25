"""Approach D: live capture, candidate construction, differential replay, promotion."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import copy
import hashlib
import io
import json
import re
import tempfile
import traceback
import unittest
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import yaml
from freezegun import freeze_time
from reemote.core import FactCache, OpContext
from reemote.hosts import Host

from reemote_testing import util
from reemote_testing.facts import _primary_command, make_fact_tests
from reemote_testing.operations import make_operation_tests

PORTABLE_RUN_DIR = "/tmp/reemote-fixture-live"
DEFAULT_CAPTURE_ROOT = ".cache/live-captures"
REDACTED = "***REDACTED***"
CLOCK_FACT_NAMES = frozenset({"AptUpdateStamp", "AptUpdateTime", "Uptime", "Time", "Date"})
ISO_DATETIME_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}")
MAX_DIAGNOSTIC_RECORDS = 500


class CaptureRefusedError(RuntimeError):
    """Raised when a capture write carries inventory private key material."""


@dataclass
class RecordingHost(Host):
    """Persistent Host subclass recording exact _run_shell strings when active.

    Subclasses Host so all transport and privilege-escalation methods run
    unmodified; defines none of the simulator seam stores. ``records`` holds
    only the active-window shells used for candidate harvesting, while
    ``diagnostic_records`` keeps a bounded recent history for failure bundles.
    """

    recording_active: bool = field(default=False, init=False, repr=False)
    records: list[dict[str, Any]] = field(default_factory=list, init=False, repr=False)
    diagnostic_records: list[dict[str, Any]] = field(
        default_factory=list, init=False, repr=False
    )
    transfers: list[dict[str, Any]] = field(default_factory=list, init=False, repr=False)

    async def _run_shell(self, shell: str) -> Any:
        result = await super()._run_shell(shell)
        stdout = getattr(result, "stdout", None)
        stderr = getattr(result, "stderr", None)
        record = {
            "shell": shell,
            "exit_status": getattr(result, "exit_status", 0),
            "stdout": stdout if isinstance(stdout, str) else ("" if stdout is None else str(stdout)),
            "stderr": stderr if isinstance(stderr, str) else ("" if stderr is None else str(stderr)),
        }
        self.diagnostic_records.append(record)
        if len(self.diagnostic_records) > MAX_DIAGNOSTIC_RECORDS:
            del self.diagnostic_records[:-MAX_DIAGNOSTIC_RECORDS]
        if self.recording_active:
            self.records.append(dict(record))
        return result

    async def upload_file(self, src: Any, remote: str) -> None:
        if self.recording_active:
            self.transfers.append({"type": type(self).__name__ + ".upload_file", "dest": str(remote)})
        await super().upload_file(src, remote)

    def clear_records(self) -> None:
        """Reset the active-window shell and transfer logs."""
        self.records.clear()
        self.transfers.clear()


@contextlib.contextmanager
def recording_window(host: Host, active: bool = True):
    """Temporarily set ``host.recording_active`` and always restore it."""
    previous = getattr(host, "recording_active", False)
    host.recording_active = active
    try:
        yield host
    finally:
        host.recording_active = previous


class RecordingFactCache(FactCache):
    """FactCache recording JSON-normalized values into FixtureFactCache keys."""

    def __init__(self, host: Host, phase: str = "apply"):
        super().__init__(host, phase=phase)
        self.harvested_facts: dict[str, Any] = {}
        self._entries: dict[str, dict[str, Any]] = {}
        self.saw_datetime = False
        self.saw_clock_fact = False

    async def get(self, fact_cls, *args, **kwargs):
        value = await super().get(fact_cls, *args, **kwargs)
        fact_name = util.fact_name_for(fact_cls)
        kwargs_str = util.fact_kwargs_str(fact_cls, args, kwargs)
        norm = util.json_roundtrip(value)
        # Record on every get (including memoized hits) so repeated reads of
        # different key shapes never omit an entry FixtureFactCache needs.
        self.harvested_facts[util.fact_composite_key(fact_name, kwargs_str)] = norm
        self._entries.setdefault(fact_name, {})[kwargs_str] = norm
        if _contains_datetime(value):
            self.saw_datetime = True
        if fact_cls.__name__ in CLOCK_FACT_NAMES:
            self.saw_clock_fact = True
        return value

    def fixture_facts(self) -> dict[str, Any]:
        """Return fixture facts with composite keys and consolidated nested maps.

        FixtureFactCache checks the flat composite string key first and then the
        nested ``{fact_name: {kwargs_str: value}}`` mapping, so emitting both
        avoids bare-key shadowing across multiple argument sets.
        """
        out = dict(self.harvested_facts)
        for fact_name, by_kwargs in self._entries.items():
            non_empty = {k: v for k, v in by_kwargs.items() if k}
            if non_empty:
                out[fact_name] = non_empty
        return out


def _contains_datetime(value: Any) -> bool:
    if isinstance(value, (datetime, date)):
        return True
    if isinstance(value, Mapping):
        return any(_contains_datetime(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_datetime(v) for v in value)
    if isinstance(value, str):
        return bool(ISO_DATETIME_RE.search(value))
    return False


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def guard_capture_root(path: str | Path) -> Path:
    """Resolve a capture spool directory, refusing any tests/ tree location."""
    spool = Path(path).expanduser().resolve()
    cwd = Path.cwd().resolve()
    if _is_relative_to(spool, cwd) and "tests" in spool.relative_to(cwd).parts:
        raise ValueError(
            f"capture spool {spool} must not be inside a tests/ tree; "
            "use a gitignored scratch dir such as .cache/live-captures"
        )
    forbidden = [(cwd / "tests").resolve(), (cwd / "tests" / "fixtures").resolve()]
    for root in forbidden:
        if _is_relative_to(spool, root):
            raise ValueError(
                f"capture spool {spool} must not be inside {root}; "
                "use .cache/live-captures or another non-tree directory"
            )
    return spool


def _secret_strings(secrets_set: Iterable[str] | None) -> list[str]:
    return sorted(
        {s for s in (secrets_set or ()) if isinstance(s, str) and len(s) >= 4},
        key=len,
        reverse=True,
    )


def assert_no_key_material(obj_or_text: Any, secrets_set: Iterable[str] | None) -> None:
    """Refuse payloads containing inventory private key material (never partially redact)."""
    text = obj_or_text if isinstance(obj_or_text, str) else json.dumps(obj_or_text, default=str)
    if re.search(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----", text):
        raise CaptureRefusedError("capture payload contains private key header material")
    for secret in _secret_strings(secrets_set):
        if "PRIVATE KEY" not in secret:
            continue
        if secret in text:
            raise CaptureRefusedError("capture payload contains inventory private key material")
        # Catch partial key leaks by checking PEM body lines of substantial length.
        for line in secret.splitlines():
            stripped = line.strip()
            if len(stripped) >= 32 and stripped in text:
                raise CaptureRefusedError("capture payload contains inventory private key fragment")


def assert_no_secrets(text: str, secrets_set: Iterable[str] | None) -> None:
    """Verify serialized output retains no plaintext or base64 password secret."""
    for secret in _secret_strings(secrets_set):
        if "PRIVATE KEY" in secret:
            continue
        if secret in text:
            raise CaptureRefusedError("capture payload still contains an unredacted secret")
        encoded = base64.b64encode(secret.encode("utf-8")).decode("ascii")
        if encoded != secret and encoded in text:
            raise CaptureRefusedError("capture payload still contains a base64 secret")


def _redact_and_serialize_json(obj: Any, secrets_set: Iterable[str] | None) -> str:
    from .session import redact

    assert_no_key_material(obj, secrets_set)
    redacted = redact(obj, set(secrets_set or ()))
    text = json.dumps(redacted, indent=2, sort_keys=True, default=util.json_default)
    text = redact(text, set(secrets_set or ()))
    assert_no_key_material(text, secrets_set)
    assert_no_secrets(text, secrets_set)
    return text + "\n"


def _redact_and_serialize_yaml(obj: Any, secrets_set: Iterable[str] | None) -> str:
    from .session import redact

    assert_no_key_material(obj, secrets_set)
    redacted = redact(obj, set(secrets_set or ()))
    text = yaml.safe_dump(redacted, sort_keys=False, width=120)
    text = redact(text, set(secrets_set or ()))
    assert_no_key_material(text, secrets_set)
    assert_no_secrets(text, secrets_set)
    return text


def _safe_filename_part(text: str, limit: int = 110) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("._") or "case"
    digest = hashlib.sha1(str(text).encode("utf-8")).hexdigest()[:8]
    return f"{cleaned[:limit]}-{digest}"


def build_portable_replacements(
    *, run_dir: str | None = None, run_id: str | None = None, case_slug: str | None = None
) -> dict[str, str]:
    """Map expanded run paths and template tokens to portable fixture strings.

    Only full run_dir paths and braced ${...} tokens are replaced literally; bare
    case_slug substrings are intentionally NOT replaced (they would corrupt
    parameter names such as ``create_remote_dir`` containing ``create``).
    """
    repl: dict[str, str] = {
        "${RUN_DIR}": PORTABLE_RUN_DIR,
        "${RUN_ID}": "fixture-run",
        "${CASE_SLUG}": "fixture-case",
    }
    if run_dir:
        repl[run_dir] = PORTABLE_RUN_DIR
    if run_id:
        repl[run_id] = "fixture-run"
    return repl


def portable_value(value: Any, replacements: Mapping[str, str]) -> Any:
    """Recursively replace strings (and mapping keys) with portable tokens."""
    ordered = sorted(replacements.items(), key=lambda kv: len(kv[0]), reverse=True)

    def _walk(item: Any) -> Any:
        if isinstance(item, str):
            for old, new in ordered:
                if old:
                    item = item.replace(old, new)
            return item
        if isinstance(item, Mapping):
            return {_walk(k): _walk(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [_walk(v) for v in item]
        return item

    return _walk(value)


def build_shell_results(
    records: Iterable[Mapping[str, Any]], *, exclude_shell: str | None = None
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Deduplicate recorded shells into FixtureHost shell_results + conflicts."""
    shell_results: dict[str, dict[str, Any]] = {}
    conflicts: list[dict[str, Any]] = []
    for rec in records:
        shell = rec["shell"]
        if exclude_shell is not None and shell == exclude_shell:
            continue
        normalized = util.normalize_shell_record(rec)
        if shell in shell_results:
            if shell_results[shell] != normalized:
                conflicts.append(
                    {"shell": shell, "first": shell_results[shell], "second": normalized}
                )
            continue
        shell_results[shell] = normalized
    return shell_results, conflicts


def _portable_record(rec: Mapping[str, Any], replacements: Mapping[str, str]) -> dict[str, Any]:
    """Apply path portability mapping to a recorded shell record."""
    return {
        "shell": portable_value(str(rec.get("shell", "")), replacements),
        "exit_status": rec.get("exit_status", 0),
        "stdout": portable_value(rec.get("stdout", ""), replacements),
        "stderr": portable_value(rec.get("stderr", ""), replacements),
    }


def build_fact_candidate(
    *,
    fact_cls: type,
    scenario: Mapping[str, Any],
    actual: Any,
    records: list[Mapping[str, Any]],
    replacements: Mapping[str, str],
    provenance: Mapping[str, Any],
    ctx_vars: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Build an offline fact fixture candidate or return a non-emittable reason."""
    from .schema import expand_vars

    portable_records = [_portable_record(rec, replacements) for rec in records]
    raw_arg = scenario.get("arg", [])
    live_arg = expand_vars(raw_arg, ctx_vars) if ctx_vars is not None else raw_arg
    arg_value = portable_value(live_arg, replacements)
    try:
        # Compute primary command on the EXPANDED live arg (matching shell
        # quoting of what actually ran), then map run_dir to portable path.
        computed_live = _primary_command(fact_cls, live_arg)
        computed = portable_value(computed_live, replacements) if computed_live else None
    except Exception:  # noqa: BLE001 - fall back to recorded first shell
        computed = None
    first_shell = portable_records[0]["shell"] if portable_records else None
    primary_command = computed or first_shell
    if not primary_command:
        return None, {"reason": "no_shell_command_recorded", "detail": "fact ran no _run_shell commands"}
    matching = [rec for rec in portable_records if rec["shell"] == primary_command]
    if not matching:
        return None, {
            "reason": "primary_command_not_recorded",
            "detail": f"primary command {primary_command!r} absent from recorded shells",
        }
    primary = matching[0]
    primary_norm = util.normalize_shell_record(primary)
    for extra in matching[1:]:
        if util.normalize_shell_record(extra) != primary_norm:
            return None, {
                "reason": "replay_conflict",
                "conflicts": [
                    {"shell": primary_command, "first": primary_norm, "second": util.normalize_shell_record(extra)}
                ],
            }
    candidate: dict[str, Any] = {}
    if "arg" in scenario:
        candidate["arg"] = arg_value
    candidate["command"] = primary_command
    candidate["output"] = primary["stdout"]
    if primary["exit_status"] != 0:
        candidate["exit_status"] = primary["exit_status"]
    if primary["stderr"]:
        candidate["stderr"] = primary["stderr"]
    shell_results, conflicts = build_shell_results(portable_records, exclude_shell=primary_command)
    if conflicts:
        return None, {"reason": "replay_conflict", "conflicts": conflicts}
    if shell_results:
        candidate["shell_results"] = shell_results
    candidate["fact"] = portable_value(util.json_roundtrip(actual), replacements)
    candidate["capture"] = dict(provenance)
    return candidate, None


def _json_input_value(value: Any) -> Any:
    """Convert scenario args/kwargs into JSON-serializable offline fixture values."""
    if isinstance(value, io.StringIO):
        return "io:" + value.getvalue()
    if isinstance(value, io.IOBase):
        raise TypeError(f"non-StringIO stream {type(value).__name__} cannot be serialized")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(k): _json_input_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_input_value(v) for v in value]
    raise TypeError(f"non-JSON-serializable input value of type {type(value).__name__}")


def build_operation_candidate(
    *,
    scenario: Mapping[str, Any],
    ctx_vars: Mapping[str, str],
    p1: Any,
    cache: Any,
    records: list[Mapping[str, Any]],
    replacements: Mapping[str, str],
    provenance: Mapping[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Build an offline operation fixture candidate from pass 1 or a skip reason."""
    if scenario.get("expect_exception") is not None:
        return None, {
            "reason": "expect_exception_not_harvestable",
            "detail": "expect_exception scenarios have no converged command list to harvest",
        }
    portable_records = [_portable_record(rec, replacements) for rec in records]
    shell_results, conflicts = build_shell_results(portable_records)
    if conflicts:
        return None, {"reason": "replay_conflict", "conflicts": conflicts}
    try:
        raw_args = expand_vars_portable(scenario.get("args") or [], ctx_vars, replacements)
        raw_kwargs = expand_vars_portable(scenario.get("kwargs") or {}, ctx_vars, replacements)
        args = _json_input_value(raw_args)
        kwargs = _json_input_value(raw_kwargs)
        if scenario.get("sudo"):
            kwargs["_sudo"] = True
        if scenario.get("su"):
            kwargs["_su"] = True
        if scenario.get("doas"):
            kwargs["_doas"] = True
        if scenario.get("env") is not None:
            kwargs["_env"] = _json_input_value(scenario["env"])
        json.dumps(kwargs)
        json.dumps(args)
    except (TypeError, ValueError) as exc:
        return None, {"reason": "non_json_kwargs", "detail": str(exc)}

    elevated = bool(scenario.get("sudo") or scenario.get("su") or scenario.get("doas"))
    candidate: dict[str, Any] = {}
    if args:
        candidate["args"] = args
    candidate["kwargs"] = kwargs
    if cache is not None and hasattr(cache, "fixture_facts"):
        candidate["facts"] = portable_value(copy.deepcopy(cache.fixture_facts()), replacements)
    else:
        candidate["facts"] = {}
    if shell_results:
        candidate["shell_results"] = shell_results
    candidate["commands"] = portable_value(
        json.loads(json.dumps(p1.normalized, default=util.json_default)), replacements
    )
    if elevated:
        candidate["elevated"] = True
    if p1.reason:
        candidate["reason"] = portable_value(p1.reason, replacements)
    time_iso = provenance.get("pass1_started_at")
    if time_iso and (
        (cache is not None and (cache.saw_datetime or cache.saw_clock_fact))
        or "cache_valid_time" in kwargs
    ):
        candidate["time"] = time_iso
    prov = dict(provenance)
    prov["transfers"] = copy.deepcopy(getattr(p1, "transfers", []) or [])
    candidate["capture"] = prov
    return candidate, None


def expand_vars_portable(value: Any, ctx_vars: Mapping[str, str], replacements: Mapping[str, str]) -> Any:
    from .schema import expand_vars

    return portable_value(expand_vars(value, ctx_vars), replacements)


def _assert_running_outside_loop() -> None:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise RuntimeError(
        "differential offline replay calls asyncio.run() internally and must not run on "
        "an active event loop thread; run after asyncio.run() returns or via asyncio.to_thread"
    )


def _json_strict_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(
            _json_strict_equal(left[k], right[k]) for k in left
        )
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _json_strict_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return left == right


async def _offline_collect_changed(
    *,
    op_func: Any,
    candidate: Mapping[str, Any],
    family: str,
) -> tuple[bool, Any, list[Any]]:
    """Collect op once on FixtureHost from candidate stubs to verify ctx.changed."""
    host = util.FixtureHost(family=candidate.get("family") or family)
    cache = util.FixtureFactCache(host, facts=candidate.get("facts") or {})
    raw_kwargs = dict(candidate.get("kwargs") or {})
    sudo = bool(raw_kwargs.pop("_sudo", False))
    su = bool(raw_kwargs.pop("_su", False))
    doas = bool(raw_kwargs.pop("_doas", False))
    env = raw_kwargs.pop("_env", None)
    parsed_kwargs = util.parse_value(raw_kwargs)
    args = util.parse_value(candidate.get("args") or [])
    args, op_kwargs = util.coerce_operation_arguments(op_func, args, parsed_kwargs)
    ctx = OpContext(host=host, facts=cache, sudo=sudo, su=su, doas=doas, planning=False)
    try:
        commands = [cmd async for cmd in op_func(ctx, *args, **op_kwargs)]
        normalized = util.parse_commands(
            commands, ctx=ctx, env=env, elevated=bool(candidate.get("elevated", False))
        )
        return ctx.changed, ctx.reason, normalized
    finally:
        stack = [args, op_kwargs]
        while stack:
            item = stack.pop()
            if isinstance(item, io.IOBase):
                item.close()
            elif isinstance(item, Mapping):
                stack.extend(item.values())
            elif isinstance(item, (list, tuple)):
                stack.extend(item)


def replay_candidate_snapshot(
    snapshot: Mapping[str, Any],
    *,
    base_import_path: str | None = None,
) -> dict[str, Any]:
    """Run the real offline test factory on one candidate outside any event loop.

    Returns a result dict with ``ok`` and failure diagnostics. Never writes
    into any fixture tree itself; callers write verified/ or rejected/ files.
    """
    _assert_running_outside_loop()
    base_import_path = base_import_path or snapshot.get("base_import_path") or "reemote.modules"
    candidate = copy.deepcopy(dict(snapshot["candidate"]))
    kind = snapshot["kind"]
    key = snapshot["key"]
    module_name, attr_name = key.rsplit(".", 1)
    family = snapshot.get("family") or "Ubuntu"
    label = snapshot.get("scenario_id") or f"{key}/{snapshot.get('case_name', 'candidate')}"

    with tempfile.TemporaryDirectory(prefix="reemote-live-replay-") as tmp:
        leaf = Path(tmp) / "candidate" / module_name / attr_name
        leaf.mkdir(parents=True, exist_ok=True)
        (leaf / "candidate.yaml").write_text(
            yaml.safe_dump(candidate, sort_keys=False, width=120), encoding="utf-8"
        )
        if kind == "facts":
            tc_cls = make_fact_tests(base_import_path, key, leaf, family=family)
        else:
            tc_cls = make_operation_tests(
                base_import_path,
                key,
                leaf,
                family=family,
                elevated=bool(candidate.get("elevated", False)),
                time=candidate.get("time"),
            )
        method_names = sorted(m for m in dir(tc_cls) if m.startswith("test_"))
        if len(method_names) != 1:
            return {
                "ok": False,
                "label": label,
                "stage": "factory",
                "reason": f"expected 1 generated test method, found {method_names}",
            }
        tc = tc_cls(method_names[0])
        result = unittest.TestResult()
        stdout_buf, stderr_buf = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                tc.run(result)
        except Exception as exc:  # noqa: BLE001 - factory errors must become rejection diagnostics
            return {
                "ok": False,
                "label": label,
                "stage": "factory_exception",
                "reason": f"{type(exc).__name__}: {exc}",
                "traceback_tail": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-4000:],
            }
        replay_output = (stdout_buf.getvalue() + stderr_buf.getvalue())[-6000:]
        if not result.wasSuccessful() or result.skipped:
            failures = [
                f"{test.id()}: {err}" for test, err in (list(result.failures) + list(result.errors))
            ]
            reason = (failures[0] if failures else "offline test was skipped or failed")[-4000:]
            return {
                "ok": False,
                "label": label,
                "stage": "offline_factory",
                "reason": reason,
                "replay_output": replay_output,
            }

    # Stage 2: explicit live-vs-candidate differential equivalence checks.
    replacements = snapshot.get("replacements") or {}
    if kind == "facts":
        live_fact = portable_value(snapshot.get("live_fact"), replacements)
        if not _json_strict_equal(candidate.get("fact"), live_fact):
            return {
                "ok": False,
                "label": label,
                "stage": "differential",
                "reason": "candidate fact differs from recorded live fact",
                "live_fact": live_fact,
                "candidate_fact": candidate.get("fact"),
            }
    else:
        live_pass1 = snapshot.get("live_pass1") or {}
        live_cmds = portable_value(live_pass1.get("commands"), replacements)
        live_reason = portable_value(live_pass1.get("reason"), replacements)
        commands_equal = _json_strict_equal(candidate.get("commands"), live_cmds)
        reasons_equal = _json_strict_equal(candidate.get("reason"), live_reason) or (
            not candidate.get("reason") and not live_reason
        )
        changed_reason = None
        try:
            from importlib import import_module

            mod_name, op_name = key.rsplit(".", 1)
            op_func = getattr(import_module(f"{base_import_path}.{mod_name}"), op_name)

            async def _run_collect():
                time_str = candidate.get("time")
                cm = freeze_time(time_str) if time_str else contextlib.nullcontext()
                with cm:
                    return await _offline_collect_changed(
                        op_func=op_func, candidate=candidate, family=family
                    )

            off_changed, _off_reason, _off_norm = asyncio.run(_run_collect())
            if off_changed is not bool(live_pass1.get("changed")):
                changed_reason = (
                    f"offline ctx.changed={off_changed} != live changed={live_pass1.get('changed')}"
                )
        except Exception as exc:  # noqa: BLE001 - report collect verification failure
            changed_reason = f"offline collect check raised {type(exc).__name__}: {exc}"
        if not (commands_equal and reasons_equal and changed_reason is None):
            return {
                "ok": False,
                "label": label,
                "stage": "differential",
                "reason": changed_reason or "candidate commands/reason differ from live pass 1",
                "live_pass1": live_pass1,
                "candidate_commands": candidate.get("commands"),
                "candidate_reason": candidate.get("reason"),
            }
    return {"ok": True, "label": label, "candidate": candidate}


def process_pending_candidates(
    snapshots: Iterable[Mapping[str, Any]],
    capture_dir: str | Path,
    *,
    secrets: Iterable[str] | None = None,
    base_import_path: str | None = None,
) -> dict[str, Any]:
    """Replay buffered snapshots and write verified/ or rejected/ spool artifacts.

    Must be called after the live asyncio.run() loop has closed (or from a worker
    thread via asyncio.to_thread with no running loop). Never writes to tests/.
    """
    _assert_running_outside_loop()
    spool = guard_capture_root(capture_dir)
    secrets_set = set(secrets or ())
    verified_dir = spool / "verified"
    rejected_dir = spool / "rejected"
    verified_entries: dict[str, Any] = {}
    rejected_files: list[str] = []
    refused: list[str] = []
    used_names: set[str] = set()

    for snapshot in snapshots:
        scenario_id = snapshot.get("scenario_id") or snapshot.get("key") or "scenario"
        host_name = snapshot.get("host_name") or "host"
        key = str(snapshot.get("key") or "module.attr")
        case_part = snapshot.get("case_slug") or snapshot.get("case_name") or "case"
        case_slug = re.sub(r"[^a-zA-Z0-9_-]", "-", str(case_part)).strip("-") or "case"
        stem_base = f"{re.sub(r'[^A-Za-z0-9._-]', '_', key)}__live_{case_slug[:48]}"
        stem = stem_base
        counter = 2
        while stem in used_names or (verified_dir / f"{stem}.yaml").exists():
            stem = f"{stem_base}_{counter}"
            counter += 1
        used_names.add(stem)

        try:
            assert_no_key_material(snapshot.get("candidate"), secrets_set)
        except CaptureRefusedError as exc:
            # Refuse to write candidate content at all; record only metadata.
            refused_dir = spool / "refused"
            refused_dir.mkdir(parents=True, exist_ok=True)
            marker = {
                "scenario_id": scenario_id,
                "host_name": host_name,
                "refused": True,
                "reason": str(exc),
            }
            (refused_dir / f"{stem}.refused.json").write_text(
                _redact_and_serialize_json(marker, secrets_set), encoding="utf-8"
            )
            refused.append(stem)
            continue

        rejection: dict[str, Any] | None = None
        outcome: dict[str, Any] = {}
        if snapshot.get("pre_reject"):
            rejection = dict(snapshot["pre_reject"])
            rejection.setdefault("stage", "pre_replay")
        else:
            outcome = replay_candidate_snapshot(snapshot, base_import_path=base_import_path)
            if not outcome["ok"]:
                rejection = {k: v for k, v in outcome.items() if k != "ok"}

        if rejection is not None:
            rejected_dir.mkdir(parents=True, exist_ok=True)
            diag = {
                "source": "live-harvest-rejection",
                "scenario_id": scenario_id,
                "host_name": host_name,
                "family": snapshot.get("family"),
                "kind": snapshot.get("kind"),
                "key": key,
                "case_name": snapshot.get("case_name"),
                "diagnostic": rejection,
                "candidate": snapshot.get("candidate"),
            }
            path = rejected_dir / f"{stem}.diagnostic.json"
            path.write_text(_redact_and_serialize_json(diag, secrets_set), encoding="utf-8")
            rejected_files.append(str(path))
            continue

        candidate = outcome["candidate"]
        yaml_text = _redact_and_serialize_yaml(candidate, secrets_set)
        verified_dir.mkdir(parents=True, exist_ok=True)
        (verified_dir / f"{stem}.yaml").write_text(yaml_text, encoding="utf-8")
        module_name, attr_name = key.rsplit(".", 1)
        section = "facts" if snapshot.get("kind") == "facts" else "operations"
        meta = {
            "verified": True,
            "candidate_file": f"{stem}.yaml",
            "suggested_target": f"tests/fixtures/modules/{module_name}/{attr_name}/{case_slug}.yaml",
            "manifest_section": section,
            "manifest_key": key,
            "manifest_snippet": {key: {"status": "enabled"}},
            "family": snapshot.get("family"),
            "scenario_id": scenario_id,
            "host_name": host_name,
            "provenance": candidate.get("capture") or {},
        }
        verified_entries[f"{stem}.yaml"] = meta

    spool.mkdir(parents=True, exist_ok=True)
    verified_dir.mkdir(parents=True, exist_ok=True)
    promotion_index = {
        "verified": True,
        "candidates": verified_entries,
        "count": len(verified_entries),
        "rejected_count": len(rejected_files),
        "refused_count": len(refused),
    }
    (verified_dir / "promotion.json").write_text(
        _redact_and_serialize_json(promotion_index, secrets_set), encoding="utf-8"
    )
    report = {
        "capture_dir": str(spool),
        "verified_dir": str(verified_dir),
        "rejected_dir": str(rejected_dir),
        "verified": sorted(verified_entries.keys()),
        "verified_count": len(verified_entries),
        "rejected": rejected_files,
        "rejected_count": len(rejected_files),
        "refused": refused,
        "refused_count": len(refused),
    }
    (spool / "harvest-report.json").write_text(
        _redact_and_serialize_json(report, secrets_set), encoding="utf-8"
    )
    return report


def write_diagnostic_bundle(
    *,
    session: Any,
    host: Host,
    scenario_id: str,
    tier: str,
    phase: str | None,
    error_type: str,
    error_message: str,
    traceback_tail: str | None,
    scenario: Mapping[str, Any],
    pass1: Mapping[str, Any] | None = None,
    pass2: Mapping[str, Any] | None = None,
    fact_result: Any = None,
    secondary_error: str | None = None,
    message: str | None = None,
) -> str | None:
    """Write a redacted failure capture bundle into failures/ and return its path.

    Returns None (writing nothing that could leak key material) when inventory
    private key material appears in the payload.
    """
    secrets_set = set(getattr(session, "secrets", ()) or ())
    records = copy.deepcopy(getattr(host, "diagnostic_records", []) or [])
    preflight = None
    pf = getattr(session, "preflight_results", {}).get(host.name)
    if pf is not None and hasattr(pf, "to_dict"):
        preflight = pf.to_dict()
    bundle = {
        "source": "live-diagnostic",
        "version": 1,
        "captured_at": session.now_fn().isoformat(),
        "run_id": session.run_id,
        "scenario_id": scenario_id,
        "host_name": host.name,
        "family": host.family,
        "tier": tier,
        "status": "failed",
        "phase": phase,
        "error_type": error_type,
        "error_message": error_message,
        "traceback_tail": traceback_tail,
        "secondary_error": secondary_error,
        "message": message,
        "pass1": pass1,
        "pass2": pass2,
        "fact_result": fact_result,
        "scenario": dict(scenario),
        "shell_records": records,
        "transfers": copy.deepcopy(getattr(host, "transfers", []) or []),
        "preflight": preflight,
        "host": {
            "address": getattr(host, "address", None),
            "family": host.family,
            "privilege": copy.deepcopy(getattr(host, "privilege", {}) or {}),
        },
    }
    try:
        text = _redact_and_serialize_json(bundle, secrets_set)
    except CaptureRefusedError as exc:
        session.close_errors.append(f"diagnostic bundle refused: {exc}")
        return None
    root = guard_capture_root(session.capture_root)
    failures_dir = root / "failures"
    failures_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{_safe_filename_part(scenario_id, 90)}__{_safe_filename_part(host.name, 40)}.json"
    path = failures_dir / filename
    path.write_text(text, encoding="utf-8")
    return str(path)


def _base_import_for(symbol: Any) -> str:
    parts = str(getattr(symbol, "__module__", "") or "").split(".")
    if "modules" in parts:
        idx = parts.index("modules")
        return ".".join(parts[: idx + 1])
    return "reemote.modules"


def buffer_harvest_snapshot(
    *,
    session: Any,
    host: Host,
    kind: str,
    symbol: Any,
    scenario: Mapping[str, Any],
    scenario_id: str,
    case_name: str,
    summaries: Mapping[str, Any],
) -> None:
    """Append one in-memory candidate snapshot on a passed scenario (no I/O)."""
    from .session import _slugify

    if kind == "facts":
        key = util.fact_name_for(symbol)
    else:
        mod = str(getattr(symbol, "__module__", "") or "")
        if mod.startswith("reemote.modules."):
            namespace = mod.removeprefix("reemote.modules.").split(".")[0]
        elif "." in mod:
            namespace = mod.rsplit(".", 1)[0].rsplit(".", 1)[-1]
        else:
            namespace = mod
        key = f"{namespace}.{symbol.__name__}"
    case_slug = _slugify(case_name)
    ctx_vars = session.ctx_vars(case_name)
    pf = getattr(session, "preflight_results", {}).get(host.name)
    os_release_id = getattr(pf, "distro_id", "") if pf is not None else ""
    replacements = build_portable_replacements(
        run_dir=session.run_dir, run_id=session.run_id, case_slug=case_slug
    )
    prov: dict[str, Any] = {
        "source": "live",
        "manifest_key": key,
        "host_family": host.family,
        "os_release_id": os_release_id,
        "captured_at": session.now_fn().isoformat(),
        "scenario_id": scenario_id,
        "case_slug": case_slug,
    }
    snap: dict[str, Any] = {
        "kind": kind,
        "key": key,
        "base_import_path": _base_import_for(symbol),
        "scenario_id": scenario_id,
        "case_name": case_name,
        "case_slug": case_slug,
        "family": host.family,
        "host_name": host.name,
        "pre_reject": None,
        "replacements": dict(replacements),
    }
    if kind == "facts":
        records = list(summaries.get("_capture_fact") or [])
        norm_actual = util.json_roundtrip(summaries.get("fact_result"))
        candidate, reason = build_fact_candidate(
            fact_cls=symbol,
            scenario=scenario,
            actual=norm_actual,
            records=records,
            replacements=replacements,
            provenance={**prov, "fact_key": key},
            ctx_vars=ctx_vars,
        )
        snap["candidate"] = candidate or {}
        snap["live_fact"] = norm_actual
        snap["pre_reject"] = reason
    else:
        capture_info = summaries.get("_capture_p1")
        if capture_info is None:
            if scenario.get("expect_exception") is not None:
                snap["candidate"] = {}
                snap["pre_reject"] = {"reason": "expect_exception_not_harvestable"}
                session.pending_candidates.append(snap)
            return
        p1, cache, records, pass1_started_at = capture_info
        prov["pass1_started_at"] = pass1_started_at
        candidate, reason = build_operation_candidate(
            scenario=scenario,
            ctx_vars=ctx_vars,
            p1=p1,
            cache=cache,
            records=records,
            replacements=replacements,
            provenance={**prov, "op_key": key},
        )
        snap["candidate"] = candidate or {}
        snap["live_pass1"] = {
            "changed": p1.changed,
            "reason": p1.reason,
            "commands": json.loads(json.dumps(p1.normalized, default=util.json_default)),
        }
        snap["elevated"] = bool(
            scenario.get("sudo") or scenario.get("su") or scenario.get("doas")
        )
        snap["pre_reject"] = reason
    session.pending_candidates.append(snap)


def promote_candidate(
    candidate_path: str | Path,
    *,
    key: str | None = None,
    repo_root: str | Path = ".",
    target_name: str | None = None,
    strip_capture: bool = True,
    enable_manifest: bool = True,
    overwrite: bool = False,
) -> Path:
    """Promote a reviewed verified candidate into an offline fixture tree.

    Copies the YAML (optionally stripping the provenance ``capture:`` block)
    into ``<repo_root>/tests/fixtures/modules/<module>/<attr>/`` and marks the
    existing ``<module>.<attr>`` entry ``enabled`` in the offline manifest.
    Callers must subsequently run the offline pytest/ruff gates themselves.
    """
    candidate_path = Path(candidate_path)
    data = yaml.safe_load(candidate_path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise TypeError(f"candidate {candidate_path} must contain a YAML mapping")
    data = dict(data)
    stem = candidate_path.stem
    inferred_key = stem.split("__live_", 1)[0] if "__live_" in stem else None
    if key is None and inferred_key and "." in inferred_key:
        key = inferred_key
    if key is None and isinstance(data.get("capture"), Mapping):
        key = data["capture"].get("manifest_key")
    if not key or key.count(".") < 1 or "/" in key or "\\" in key or ".." in key:
        raise ValueError(f"cannot determine safe '<module>.<attr>' key for {candidate_path}")
    module_name, attr_name = key.rsplit(".", 1)
    for part in (module_name, attr_name):
        if not part or part in (".", "..") or not re.fullmatch(r"[A-Za-z0-9_]+", part):
            raise ValueError(f"unsafe module/attribute component {part!r} in key {key!r}")

    if target_name is None:
        if "__live_" in stem:
            target_name = stem.split("__live_", 1)[1]
        else:
            target_name = stem
    safe_target = re.sub(r"[^A-Za-z0-9_-]+", "_", target_name).strip("_") or "live_case"
    if strip_capture:
        data.pop("capture", None)

    root = Path(repo_root)
    manifest_path = root / "tests" / "fixtures" / "manifest.json"
    manifest = None
    section = "facts"
    if enable_manifest:
        if not manifest_path.is_file():
            raise FileNotFoundError(f"offline manifest not found at {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        section = "facts" if key in (manifest.get("facts") or {}) else "operations"
        if key not in (manifest.get(section) or {}):
            raise ValueError(
                f"{key!r} is not an existing entry in {manifest_path}; "
                "add its manifest classification explicitly before enabling"
            )

    target_dir = root / "tests" / "fixtures" / "modules" / module_name / attr_name
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / f"{safe_target}.yaml"
    if target_path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing offline fixture {target_path}")
    target_path.write_text(yaml.safe_dump(data, sort_keys=False, width=120), encoding="utf-8")

    if manifest is not None:
        entry = manifest[section][key]
        entry = dict(entry) if isinstance(entry, Mapping) else {}
        entry["status"] = "enabled"
        entry.pop("reason", None)
        manifest[section][key] = entry
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return target_path
