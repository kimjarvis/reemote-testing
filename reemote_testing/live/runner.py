"""Approach 2 direct op/fact execution, expectations, and orchestration."""

from __future__ import annotations

import asyncio
import inspect
import io
import time
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC
from types import MappingProxyType
from typing import Any

from reemote.actions import _env_prefix
from reemote.commands import TransferCommand
from reemote.core import FactCache, OpContext
from reemote.drivers import send_command
from reemote.hosts import Host

from reemote_testing import util
from reemote_testing.facts import _process_call_signature, _split_args

from .schema import (
    SchemaError,
    expand_vars,
    resolve_named_fact,
    resolve_operation,
    validate_fact_scenario,
    validate_operation_scenario,
)
from .session import LiveConfigError, LiveSession, redact


class ExpectedExceptionNotRaised(AssertionError):
    """Raised when a scenario expected an exception that never occurred."""


@dataclass
class PassResult:
    """Result of one single operation pass (collect + conditional apply)."""

    changed: bool
    reason: str | None
    commands: tuple[Any, ...]
    normalized: list[Any]
    sent_count: int
    ctx: Any
    env: Any = None
    sudo: bool = False
    su: bool = False
    doas: bool = False
    fact_cache: Any = None
    warnings: list[str] = field(default_factory=list)
    transfers: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        """JSON-safe summary for ScenarioReport (never raw privileged wrappers)."""
        out: dict[str, Any] = {
            "changed": self.changed,
            "reason": self.reason,
            "commands": self.normalized,
            "sent_count": self.sent_count,
        }
        if self.warnings:
            out["warnings"] = list(self.warnings)
        return out


@dataclass(frozen=True)
class ScenarioReport:
    """Frozen per-(scenario, host) execution record."""

    scenario_id: str
    host_name: str
    family: str
    tier: str
    status: str
    phase: str | None
    started_at: str
    duration_seconds: float
    pass1: dict[str, Any] | None = None
    pass2: dict[str, Any] | None = None
    error_type: str | None = None
    error_message: str | None = None
    traceback_tail: str | None = None
    capture_path: str | None = None
    message: str | None = None
    secondary_error: str | None = None
    warnings: tuple[str, ...] = ()
    executed: bool = True
    fact_result: Any = None

    def to_dict(self, secrets_set=None) -> dict[str, Any]:
        data = {
            "scenario_id": self.scenario_id,
            "host_name": self.host_name,
            "family": self.family,
            "tier": self.tier,
            "status": self.status,
            "phase": self.phase,
            "started_at": self.started_at,
            "duration_seconds": self.duration_seconds,
            "pass1": self.pass1,
            "pass2": self.pass2,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "traceback_tail": self.traceback_tail,
            "capture_path": self.capture_path,
            "message": self.message,
            "secondary_error": self.secondary_error,
            "warnings": list(self.warnings),
            "executed": self.executed,
            "fact_result": self.fact_result,
        }
        normalized = util.json_roundtrip(data)
        return redact(normalized, secrets_set)


@dataclass
class ScenarioBatch:
    """Aggregate result of running one scenario case across matching hosts."""

    scenario_id: str
    status: str
    reports: list[ScenarioReport]
    reason: str | None = None

    @property
    def ok(self) -> bool:
        return self.status != "failed"


@dataclass
class SuiteReport:
    """Aggregate report for one LiveSession.run_all execution."""

    run_id: str
    reports: list[ScenarioReport]
    counters: dict[str, int]
    quarantine: dict[str, dict[str, str]] = field(default_factory=dict)
    close_errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.counters.get("failed_pairs", 0) == 0 and not self.quarantine

    def to_dict(self, secrets_set=None) -> dict[str, Any]:
        data = {
            "run_id": self.run_id,
            "counters": self.counters,
            "quarantine": self.quarantine,
            "close_errors": self.close_errors,
            "reports": [report.to_dict() for report in self.reports],
        }
        return redact(util.json_roundtrip(data), secrets_set)


def make_terminal_report(
    *,
    session: LiveSession,
    host: Host,
    scenario_id: str,
    tier: str,
    status: str,
    phase: str | None = None,
    message: str | None = None,
    executed: bool = False,
) -> ScenarioReport:
    """Build a report for a pair that did not execute scenario passes."""
    now_iso = session.now_fn().astimezone(UTC).isoformat()
    return ScenarioReport(
        scenario_id=scenario_id,
        host_name=host.name,
        family=host.family,
        tier=tier,
        status=status,
        phase=phase,
        started_at=now_iso,
        duration_seconds=0.0,
        message=message,
        executed=executed,
    )


def _iter_streams(*values: Any):
    """Yield IOBase streams nested in args/kwargs containers."""
    stack = list(values)
    while stack:
        value = stack.pop()
        if isinstance(value, io.IOBase):
            yield value
        elif isinstance(value, Mapping):
            stack.extend(value.values())
        elif isinstance(value, (list, tuple, set, frozenset)):
            stack.extend(value)


def _json_equal(left: Any, right: Any) -> bool:
    """JSON equality where booleans never equal ints (True != 1)."""
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[k], right[k]) for k in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return left == right


def matches_contains(actual: Any, expected: Any) -> bool:
    """Recursive partial match: subset on dicts, membership on lists."""
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            key in actual and matches_contains(actual[key], value)
            for key, value in expected.items()
        )
    if isinstance(expected, list):
        return isinstance(actual, list) and all(
            any(matches_contains(item, wanted) for item in actual) for wanted in expected
        )
    return _json_equal(actual, expected)


async def run_fact_once(
    host: Host,
    fact_cls: type,
    test_data: dict[str, Any],
    *,
    timeout: float = 30.0,
    ctx_vars: Mapping[str, str] | None = None,
) -> Any:
    """Execute one live fact call directly via fact_cls.process on the host."""
    expanded = expand_vars(test_data, ctx_vars or {})
    pos, kw = _split_args(expanded)
    _process_call_signature(fact_cls).bind_partial(*pos, **kw)
    pos = util.parse_value(pos)
    kw = util.parse_value(kw)
    return await asyncio.wait_for(fact_cls.process(host, *pos, **kw), timeout=timeout)


async def run_op_once(
    host: Host,
    op_func: Callable,
    scenario: dict[str, Any],
    *,
    timeout: float,
    ctx_vars: Mapping[str, str] | None = None,
    fact_cache_factory: Callable = FactCache,
    _phase_box: list[str] | None = None,
) -> PassResult:
    """Drain op_func once and send yielded commands iff ctx.changed is True.

    Mirrors drivers._apply_host_step's execution contract without op() hashing,
    drivers.run host closing, or shared FactCache memoization across passes.
    """
    sudo = bool(scenario.get("sudo", False))
    su = bool(scenario.get("su", False))
    doas = bool(scenario.get("doas", False))
    env = scenario.get("env")
    ctx_map = ctx_vars or MappingProxyType({})

    raw_kwargs = expand_vars(scenario.get("kwargs") or {}, ctx_map)
    raw_args = expand_vars(list(scenario.get("args") or []), ctx_map)
    bad = {"_sudo", "_su", "_doas", "_env"} & set(raw_kwargs)
    if bad:
        raise SchemaError(f"{sorted(bad)} belong at scenario top level, not kwargs")
    if "allowed_dropped_kwargs" in scenario or "allowed_dropped_kwargs" in raw_kwargs:
        raise SchemaError("allowed_dropped_kwargs is not supported in live scenarios")

    parsed_kwargs = util.parse_value(raw_kwargs)
    op_args = util.parse_value(raw_args)
    named_params = {
        name
        for name, p in inspect.signature(op_func).parameters.items()
        if name != "ctx"
        and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    }
    unknown = set(parsed_kwargs) - named_params
    if unknown:
        raise TypeError(
            f"Unknown live scenario kwarg(s) {sorted(unknown)} for "
            f"{op_func.__module__}.{op_func.__name__}"
        )
    op_args, op_kwargs = util.coerce_operation_arguments(op_func, op_args, parsed_kwargs)

    cache = fact_cache_factory(host, phase="apply")
    ctx = OpContext(
        host=host, facts=cache, planning=False, sudo=sudo, su=su, doas=doas
    )
    try:

        async def _collect_and_send():
            if _phase_box is not None:
                _phase_box.append("collect")
            commands = [cmd async for cmd in op_func(ctx, *op_args, **op_kwargs)]
            if not commands and ctx.changed:
                raise AssertionError(
                    f"{op_func.__name__} yielded no commands but set changed=True "
                    f"(reason={ctx.reason!r})"
                )
            normalized = util.parse_commands(
                commands, ctx=ctx, env=env, elevated=bool(sudo or su or doas)
            )
            warnings: list[str] = []
            if not ctx.changed and commands:
                warnings.append("commands_without_change")
            transfers = [
                {"type": type(cmd).__name__, "dest": str(getattr(cmd, "dest", ""))}
                for cmd in commands
                if isinstance(cmd, TransferCommand)
            ]
            sent = []
            if ctx.changed:
                if _phase_box is not None:
                    _phase_box.append("apply")
                for cmd in commands:
                    await send_command(
                        host, cmd, sudo=sudo, su=su, doas=doas, env=env
                    )
                    sent.append(cmd)
            return commands, normalized, sent, warnings, transfers

        commands, normalized, sent, warnings, transfers = await asyncio.wait_for(
            _collect_and_send(), timeout=timeout
        )
        return PassResult(
            changed=ctx.changed,
            reason=ctx.reason,
            commands=tuple(commands),
            normalized=normalized,
            sent_count=len(sent),
            ctx=ctx,
            env=env,
            sudo=sudo,
            su=su,
            doas=doas,
            fact_cache=cache,
            warnings=warnings,
            transfers=transfers,
        )
    finally:
        for obj in _iter_streams(op_args, op_kwargs):
            try:
                obj.close()
            except (OSError, ValueError):
                pass


async def _run_shell_step(
    host: Host,
    cmd: str,
    *,
    sudo: bool,
    su: bool,
    doas: bool,
    check: bool,
    timeout: float,
    env: Any = None,
) -> Any:
    full_cmd = f"{_env_prefix(env)}{cmd}"
    if sudo or su or doas:
        if check:
            coro = host.run_shell_privileged(full_cmd, sudo=sudo, su=su, doas=doas)
        else:
            coro = host.run_shell_privileged_result(
                full_cmd, sudo=sudo, su=su, doas=doas
            )
    else:
        coro = host.run_shell(full_cmd, check=check)
    return await asyncio.wait_for(coro, timeout=timeout)


async def _run_one_step(
    host: Host,
    step: dict[str, Any],
    *,
    ctx_vars: Mapping[str, str],
    default_timeout: float,
) -> Any:
    expanded = expand_vars(step, ctx_vars)
    if "op" in expanded:
        op_func = resolve_operation(expanded["op"])
        return await run_op_once(
            host,
            op_func,
            expanded,
            timeout=float(expanded.get("timeout", default_timeout)),
            ctx_vars=ctx_vars,
        )
    return await _run_shell_step(
        host,
        expanded["shell"],
        sudo=bool(expanded.get("sudo", False)),
        su=bool(expanded.get("su", False)),
        doas=bool(expanded.get("doas", False)),
        check=bool(expanded.get("check", True)),
        timeout=float(expanded.get("timeout", default_timeout)),
        env=expanded.get("env"),
    )


async def check_oracles(
    host: Host,
    oracles: list[dict[str, Any]],
    *,
    scenario: Mapping[str, Any],
    ctx_vars: Mapping[str, str],
    timeout: float,
) -> None:
    """Run independent shell oracles and verify exit_status and stdout_contains."""
    env = scenario.get("env")
    for oracle in oracles:
        expanded = expand_vars(oracle, ctx_vars)
        sudo = bool(expanded.get("sudo", scenario.get("sudo", False)))
        su = bool(expanded.get("su", scenario.get("su", False)))
        doas = bool(expanded.get("doas", scenario.get("doas", False)))
        full_cmd = f"{_env_prefix(env)}{expanded['cmd']}"
        if sudo or su or doas:
            coro = host.run_shell_privileged_result(
                full_cmd, sudo=sudo, su=su, doas=doas
            )
        elif hasattr(host, "run_shell_result"):
            coro = host.run_shell_result(full_cmd)
        else:
            coro = host._run_shell(full_cmd)
        result = await asyncio.wait_for(coro, timeout=timeout)
        exit_status = getattr(result, "exit_status", 0)
        stdout = getattr(result, "stdout", "") or ""
        stderr = getattr(result, "stderr", "") or ""
        expected_exit = expanded.get("exit_status", 0)
        if exit_status != expected_exit:
            raise AssertionError(
                f"oracle shell {expanded['cmd']!r} exited {exit_status} "
                f"(expected {expected_exit}); stderr={stderr!r} stdout={stdout!r}"
            )
        needle = expanded.get("stdout_contains")
        if needle is not None and needle not in stdout:
            raise AssertionError(
                f"oracle shell {expanded['cmd']!r} stdout {stdout!r} "
                f"does not contain {needle!r}"
            )


async def check_fact_postchecks(
    host: Host,
    checks: list[dict[str, Any]],
    *,
    ctx_vars: Mapping[str, str],
    timeout: float,
) -> None:
    """Run expect.facts entries via direct fact_cls.process (no FactCache)."""
    for check in checks:
        fact_cls = resolve_named_fact(check["fact"])
        arg_holder = {"arg": expand_vars(check.get("arg", []), ctx_vars)} if "arg" in check else {}
        pos, kw = _split_args(arg_holder)
        _process_call_signature(fact_cls).bind_partial(*pos, **kw)
        pos = util.parse_value(pos)
        kw = util.parse_value(kw)
        actual = await asyncio.wait_for(fact_cls.process(host, *pos, **kw), timeout=timeout)
        norm_actual = util.json_roundtrip(actual)
        if "equals" in check:
            want = util.json_roundtrip(expand_vars(check["equals"], ctx_vars))
            if not _json_equal(norm_actual, want):
                raise AssertionError(
                    f"postcheck fact {check['fact']} returned {norm_actual!r}, expected equals {want!r}"
                )
        else:
            want_partial = util.json_roundtrip(expand_vars(check["contains"], ctx_vars))
            if not matches_contains(norm_actual, want_partial):
                raise AssertionError(
                    f"postcheck fact {check['fact']} returned {norm_actual!r}, "
                    f"expected contains {want_partial!r}"
                )


def _scenario_privileges(scenario: Mapping[str, Any]) -> set[str]:
    privs: set[str] = set()
    for key in ("sudo", "su", "doas"):
        if scenario.get(key):
            privs.add(key)
    for step in list(scenario.get("setup") or ()) + list(scenario.get("teardown") or ()):
        for key in ("sudo", "su", "doas"):
            if isinstance(step, Mapping) and step.get(key):
                privs.add(key)
    for container in (scenario.get("expect") or {},):
        for oracle in container.get("shell") or ():
            for key in ("sudo", "su", "doas"):
                if oracle.get(key):
                    privs.add(key)
    return privs


def _format_timeout(exc: TimeoutError, scenario: Mapping[str, Any]) -> str:
    detail = str(exc).strip()
    suffix = f": {detail}" if detail else ""
    return f"scenario step timed out (limit {scenario.get('timeout')}s){suffix}"


async def _execute_with_lifecycle(
    *,
    host: Host,
    scenario: dict[str, Any],
    session: LiveSession,
    scenario_id: str,
    case_name: str,
    body: Callable,
    kind: str,
    symbol: Any,
) -> ScenarioReport:
    """Shared preflight/setup/body/teardown/quarantine orchestration."""
    started_at = session.now_fn().astimezone(UTC).isoformat()
    t0 = time.monotonic()
    tier = scenario["tier"]
    families = scenario["families"]

    if host.name in session.quarantine:
        preflight_broken = host.name in session.preflight_failed
        return make_terminal_report(
            session=session,
            host=host,
            scenario_id=scenario_id,
            tier=tier,
            status="blocked" if preflight_broken else "quarantined",
            phase="preflight" if preflight_broken else None,
            message=session.quarantine[host.name]["reason"],
            executed=False,
        )
    if host.family not in families:
        return make_terminal_report(
            session=session,
            host=host,
            scenario_id=scenario_id,
            tier=tier,
            status="not_applicable",
            message=f"host family {host.family} not in scenario families {families}",
            executed=False,
        )
    if tier == "system-wide" and not session.allow_system_wide:
        raise LiveConfigError(
            f"scenario {scenario_id} has tier 'system-wide'; pass --allow-system-wide "
            "or narrow --module/-k"
        )

    ctx_vars = session.ctx_vars(case_name)
    phase_box = ["preflight"]
    summaries: dict[str, Any] = {"pass1": None, "pass2": None, "fact_result": None}
    primary_exc: Exception | None = None
    primary_phase: str | None = None
    traceback_tail: str | None = None
    teardown_errors: list[tuple[str, Exception]] = []

    try:
        privileges = sorted(_scenario_privileges(scenario))
        pf = await session.preflight(
            host,
            privileges=privileges,
            requires_egress=bool(scenario.get("requires_egress", False)),
        )
        if not pf.ok:
            raise RuntimeError(pf.error or f"preflight failed on {host.name}")

        phase_box[0] = "setup"
        await session.ensure_run_dir(host)
        for step in scenario.get("setup", []):
            await _run_one_step(host, step, ctx_vars=ctx_vars, default_timeout=60.0)

        await body(phase_box, ctx_vars, summaries)
    except Exception as exc:  # noqa: BLE001 - recorded into ScenarioReport, never swallowed
        primary_exc = exc
        primary_phase = phase_box[0]
        traceback_tail = "".join(
            traceback.format_exception(type(exc), exc, exc.__traceback__)
        )[-4000:]
        if isinstance(exc, TimeoutError):
            await session.quarantine_host(
                host, f"scenario timeout during {primary_phase} on {host.name}"
            )
    finally:
        if hasattr(host, "recording_active"):
            host.recording_active = False
        for step in scenario.get("teardown", []):
            try:
                await _run_one_step(host, step, ctx_vars=ctx_vars, default_timeout=30.0)
            except Exception as teardown_exc:  # noqa: BLE001 - finish remaining teardown steps
                teardown_errors.append((str(step), teardown_exc))
                await session.quarantine_host(
                    host, f"teardown failed on {host.name}: {teardown_exc}"
                )

    duration = time.monotonic() - t0
    capture_active = bool(
        getattr(session, "capture_enabled", False)
        or getattr(session, "harvest_enabled", False)
    )
    if primary_exc is None and not teardown_errors:
        if capture_active:
            from .capture import buffer_harvest_snapshot
            try:
                buffer_harvest_snapshot(
                    session=session,
                    host=host,
                    kind=kind,
                    symbol=symbol,
                    scenario=scenario,
                    scenario_id=scenario_id,
                    case_name=case_name,
                    summaries=summaries,
                )
            except Exception as cap_exc:  # noqa: BLE001 - never break a passing run
                session.capture_errors.append(session.redact(f"snapshot error: {cap_exc}"))
        return ScenarioReport(
            scenario_id=scenario_id,
            host_name=host.name,
            family=host.family,
            tier=tier,
            status="passed",
            phase=None,
            started_at=started_at,
            duration_seconds=duration,
            pass1=summaries["pass1"],
            pass2=summaries["pass2"],
            fact_result=summaries["fact_result"],
            warnings=tuple((summaries["pass1"] or {}).get("warnings", ())),
            executed=True,
        )

    if primary_exc is not None:
        err = primary_exc
        phase = primary_phase
        error_type = type(err).__name__
        error_message = (
            _format_timeout(err, scenario) if isinstance(err, TimeoutError) else str(err)
        )
        tb_tail = traceback_tail
        secondary = None
        if teardown_errors:
            secondary = session.redact(
                "; ".join(f"{s}: {type(e).__name__}: {e}" for s, e in teardown_errors)
            )
    else:
        step_desc, err = teardown_errors[0]
        phase = "teardown"
        error_type = type(err).__name__
        error_message = f"teardown failed ({step_desc}): {err}"
        tb_tail = "".join(
            traceback.format_exception(type(err), err, err.__traceback__)
        )[-4000:]
        secondary = (
            "; ".join(f"{s}: {type(e).__name__}: {e}" for s, e in teardown_errors[1:])
            or None
        )

    capture_path: str | None = None
    if session.capture_enabled:
        from .capture import write_diagnostic_bundle
        try:
            capture_path = write_diagnostic_bundle(
                session=session,
                host=host,
                scenario_id=scenario_id,
                tier=tier,
                phase=phase,
                error_type=error_type,
                error_message=session.redact(error_message),
                traceback_tail=session.redact(tb_tail),
                scenario=scenario,
                pass1=summaries["pass1"],
                pass2=summaries["pass2"],
                fact_result=summaries["fact_result"],
                secondary_error=session.redact(secondary) if secondary else None,
            )
        except Exception as cap_exc:  # noqa: BLE001 - preserve primary failure report
            session.capture_errors.append(session.redact(f"bundle error: {cap_exc}"))

    return ScenarioReport(
        scenario_id=scenario_id,
        host_name=host.name,
        family=host.family,
        tier=tier,
        status="failed",
        capture_path=capture_path,
        phase=phase,
        started_at=started_at,
        duration_seconds=duration,
        pass1=summaries["pass1"],
        pass2=summaries["pass2"],
        error_type=session.redact(error_type),
        error_message=session.redact(error_message),
        traceback_tail=session.redact(tb_tail),
        secondary_error=session.redact(secondary) if secondary else None,
        fact_result=(
                session.redact(summaries["fact_result"])
                if summaries["fact_result"] is not None
                else None
            ),
        warnings=tuple((summaries["pass1"] or {}).get("warnings", ())),
        executed=primary_phase != "preflight",
    )


async def run_operation_scenario(
    host: Host,
    op_func: Callable,
    scenario: dict[str, Any],
    session: LiveSession,
    *,
    scenario_id: str | None = None,
    case_name: str = "case",
    fact_cache_factory: Callable = FactCache,
) -> ScenarioReport:
    """Run setup, pass 1, postcheck, pass 2 idempotence, and teardown for an op."""
    sid = scenario_id or f"operations:{op_func.__module__}.{op_func.__name__}/{case_name}"
    validated = validate_operation_scenario(
        scenario,
        op_func=op_func,
        label=sid,
        default_timeout=session.timeout_default or 60.0,
    )

    capture_active = bool(
        getattr(session, "capture_enabled", False)
        or getattr(session, "harvest_enabled", False)
    )

    async def _body(phase_box: list[str], ctx_vars: Mapping[str, str], summaries: dict[str, Any]):
        timeout = validated["timeout"]
        expect = validated.get("expect") or {}
        exp_exc = validated.get("expect_exception")
        phase_box[0] = "pass1"
        if exp_exc is not None:
            names = exp_exc["names"]
            want_phase = exp_exc.get("phase", "any")
            phase_track: list[str] = []
            try:
                await run_op_once(
                    host,
                    op_func,
                    validated,
                    timeout=timeout,
                    ctx_vars=ctx_vars,
                    fact_cache_factory=fact_cache_factory,
                    _phase_box=phase_track,
                )
            except Exception as exc:
                if isinstance(exc, TimeoutError):
                    raise
                actual_phase = phase_track[-1] if phase_track else "collect"
                cls_names = {
                    type(exc).__name__,
                    f"{type(exc).__module__}.{type(exc).__qualname__}",
                }
                name_ok = any(name in cls_names for name in names)
                msg_want = exp_exc.get("message_contains")
                msg_ok = msg_want is None or msg_want in str(exc)
                phase_ok = want_phase == "any" or actual_phase == want_phase
                if not (name_ok and msg_ok and phase_ok):
                    raise
                summaries["pass1"] = {
                    "expected_exception": {
                        "name": type(exc).__name__,
                        "phase": actual_phase,
                    }
                }
                return
            raise ExpectedExceptionNotRaised(
                f"expected exception {names} (phase={exp_exc.get('phase', 'any')}) was not raised"
            )

        pass1_cache_factory = fact_cache_factory
        if capture_active and fact_cache_factory is FactCache:
            from .capture import RecordingFactCache
            pass1_cache_factory = RecordingFactCache
        pass1_started_at = session.now_fn().astimezone(UTC).isoformat()
        if capture_active:
            from .capture import recording_window
            if hasattr(host, "clear_records"):
                host.clear_records()
            with recording_window(host, True):
                p1 = await run_op_once(
                    host,
                    op_func,
                    validated,
                    timeout=timeout,
                    ctx_vars=ctx_vars,
                    fact_cache_factory=pass1_cache_factory,
                )
            summaries["_capture_p1"] = (
                p1,
                p1.fact_cache,
                list(getattr(host, "records", ())),
                pass1_started_at,
            )
        else:
            p1 = await run_op_once(
                host,
                op_func,
                validated,
                timeout=timeout,
                ctx_vars=ctx_vars,
                fact_cache_factory=pass1_cache_factory,
            )
        p1_summary = p1.summary()
        summaries["pass1"] = p1_summary
        want_changed = expect.get("changed", True)
        if p1.changed is not want_changed:
            raise AssertionError(
                f"pass 1 ctx.changed={p1.changed}, expected {want_changed} "
                f"(reason={p1.reason!r})"
            )
        if "reason" in expect and p1.reason != expect["reason"]:
            raise AssertionError(
                f"pass 1 ctx.reason={p1.reason!r}, expected {expect['reason']!r}"
            )
        expect_no_commands = validated.get("expect_no_commands", False)
        if expect.get("changed") is False:
            if p1.sent_count != 0:
                raise AssertionError("pass 1 changed=False but commands were sent")
            if expect_no_commands and (p1.commands or p1.normalized):
                raise AssertionError(
                    f"pass 1 yielded commands despite expect_no_commands: {p1.normalized!r}"
                )

        phase_box[0] = "postcheck"
        if expect.get("facts"):
            await check_fact_postchecks(
                host, expect["facts"], ctx_vars=ctx_vars, timeout=timeout
            )
        if expect.get("shell"):
            await check_oracles(
                host, expect["shell"], scenario=validated, ctx_vars=ctx_vars, timeout=timeout
            )

        p2_summary = None
        if validated.get("idempotence", True):
            phase_box[0] = "pass2"
            p2 = await run_op_once(
                host,
                op_func,
                validated,
                timeout=timeout,
                ctx_vars=ctx_vars,
                fact_cache_factory=fact_cache_factory,
            )
            p2_summary = p2.summary()
            summaries["pass2"] = p2_summary
            if p2.changed is not False:
                raise AssertionError(
                    f"pass 2 is not idempotent: ctx.changed={p2.changed} (reason={p2.reason!r})"
                )
            if p2.sent_count != 0:
                raise AssertionError("pass 2 sent commands on a no-change pass")
            if expect_no_commands and (p2.commands or p2.normalized):
                raise AssertionError(
                    f"pass 2 yielded commands despite expect_no_commands: {p2.normalized!r}"
                )
        return

    return await _execute_with_lifecycle(
        host=host,
        scenario=validated,
        session=session,
        scenario_id=sid,
        case_name=case_name,
        body=_body,
        kind="operations",
        symbol=op_func,
    )


async def run_fact_scenario(
    host: Host,
    fact_cls: type,
    scenario: dict[str, Any],
    session: LiveSession,
    *,
    scenario_id: str | None = None,
    case_name: str = "case",
) -> ScenarioReport:
    """Run setup, live fact, independent assertions/oracles, and teardown."""
    sid = scenario_id or f"facts:{fact_cls.__module__}.{fact_cls.__name__}/{case_name}"
    validated = validate_fact_scenario(
        scenario,
        fact_cls=fact_cls,
        label=sid,
        default_timeout=session.timeout_default or 30.0,
    )

    async def _body(phase_box: list[str], ctx_vars: Mapping[str, str], summaries: dict[str, Any]):
        phase_box[0] = "pass1"
        capture_active = bool(
            getattr(session, "capture_enabled", False)
            or getattr(session, "harvest_enabled", False)
        )
        if capture_active:
            from .capture import recording_window
            if hasattr(host, "clear_records"):
                host.clear_records()
            with recording_window(host, True):
                actual = await run_fact_once(
                    host, fact_cls, validated, timeout=validated["timeout"], ctx_vars=ctx_vars
                )
            summaries["_capture_fact"] = list(getattr(host, "records", ()))
        else:
            actual = await run_fact_once(
                host, fact_cls, validated, timeout=validated["timeout"], ctx_vars=ctx_vars
            )
        norm_actual = util.json_roundtrip(actual)
        expect = validated["expect"]
        if "fact" in expect:
            want = util.json_roundtrip(expand_vars(expect["fact"], ctx_vars))
            if not _json_equal(norm_actual, want):
                raise AssertionError(
                    f"fact result {norm_actual!r} != expected fact {want!r}"
                )
        if "contains" in expect:
            want_partial = util.json_roundtrip(expand_vars(expect["contains"], ctx_vars))
            if not matches_contains(norm_actual, want_partial):
                raise AssertionError(
                    f"fact result {norm_actual!r} does not contain expected {want_partial!r}"
                )
        phase_box[0] = "postcheck"
        if expect.get("shell"):
            await check_oracles(
                host, expect["shell"], scenario=validated, ctx_vars=ctx_vars, timeout=validated["timeout"]
            )
        summaries["fact_result"] = norm_actual

    return await _execute_with_lifecycle(
        host=host,
        scenario=validated,
        session=session,
        scenario_id=sid,
        case_name=case_name,
        body=_body,
        kind="facts",
        symbol=fact_cls,
    )


async def run_suite(
    session: LiveSession,
    cases,
    *,
    timeout_override: float | None = None,
) -> SuiteReport:
    """Convenience wrapper running a sequence of ScenarioCase via LiveSession."""
    return await session.run_all(cases, timeout_override=timeout_override)
