"""Live scenario schema, denylist tiers, and symbol helpers (Phase 1)."""

from __future__ import annotations

import inspect
import re
from collections.abc import Mapping
from importlib import import_module
from types import MappingProxyType
from typing import Any

from reemote_testing.facts import _process_call_signature, _split_args

FAMILIES = ("Ubuntu", "RedHat", "Alpine")
TIERS = ("isolated", "system-wide")
EXPECT_EXCEPTION_PHASES = ("collect", "apply", "any")
RESULT_PHASES = (
    "preflight",
    "setup",
    "pass1",
    "postcheck",
    "pass2",
    "teardown",
)

COMMON_KEYS = frozenset(
    {
        "description",
        "tier",
        "families",
        "requires_egress",
        "sudo",
        "su",
        "doas",
        "env",
        "setup",
        "teardown",
        "timeout",
        "seeded_from",
        "notes",
    }
)
FACT_KEYS = COMMON_KEYS | {"arg", "expect"}
OP_KEYS = COMMON_KEYS | {
    "args",
    "kwargs",
    "expect",
    "idempotence",
    "expect_no_commands",
    "expect_exception",
}
OP_EXPECT_KEYS = frozenset({"changed", "reason", "facts", "shell"})
FACT_EXPECT_KEYS = frozenset(
    {"fact", "contains", "shell", "allow_none", "allow_false"}
)
OP_FACT_CHECK_KEYS = frozenset({"fact", "arg", "equals", "contains"})
STEP_OP_KEYS = frozenset(
    {"op", "args", "kwargs", "sudo", "su", "doas", "env", "timeout"}
)
STEP_SHELL_KEYS = frozenset(
    {"shell", "sudo", "su", "doas", "timeout", "check", "env"}
)
ORACLE_KEYS = frozenset(
    {"cmd", "sudo", "su", "doas", "exit_status", "stdout_contains"}
)
EXCEPTION_KEYS = frozenset({"name", "names", "phase", "message_contains"})
FORBIDDEN_KWARG_KEYS = frozenset(
    {"_sudo", "_su", "_doas", "_env", "allowed_dropped_kwargs"}
)
MANIFEST_DEFAULT_KEYS = frozenset({"tier", "families", "timeout"})

# Operations that mutate global package, service, account, or firewall state.
# Isolated scenarios may never reference these in their own op or steps.
SYSTEM_WIDE_OPERATIONS: set[str] = {
    "apt.packages",
    "apt.repo",
    "apt.sources_file",
    "apt.key",
    "apt.ppa",
    "dnf.packages",
    "dnf.repo",
    "dnf.key",
    "apk.packages",
    "apk.repository",
    "systemd.service",
    "systemd.unit",
    "server.user",
    "server.group",
    "server.reboot",
    "firewalld.rule",
    "iptables.rule",
    "ufw.rule",
}

# Destructive patterns refused in every raw shell step and oracle command.
DENY_SHELL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (label, re.compile(pattern, re.IGNORECASE))
    for label, pattern in (
        ("mkfs", r"\bmkfs(?:\.[a-z0-9]+)?\b"),
        ("fdisk", r"\bfdisk\b"),
        ("parted", r"\bparted\b"),
        ("dd to /dev/", r"\bdd\b[^;&|]*\bof=/dev/"),
        ("reboot", r"\breboot\b"),
        ("shutdown", r"\bshutdown\b"),
        ("poweroff", r"\bpoweroff\b"),
        ("iptables -F", r"\biptables\s+(?:-[A-Za-z]+\s+)*-F\b"),
        ("nft flush ruleset", r"\bnft\s+flush\s+ruleset\b"),
        (
            "systemctl disable ssh",
            r"\bsystemctl\s+disable\s+(?:ssh|sshd)(?:\.service)?\b",
        ),
        ("chmod 000 /", r"\bchmod\s+(?:-[A-Za-z]+\s+)*0*000\s+/(?=\s*(?:$|[;&|]))"),
        ("rm -rf /", r"\brm\s+-[a-zA-Z]*[rf][a-zA-Z]*\s+(?:--\s+)?/(?=\s*(?:$|[;&|]))"),
    )
)

# Global package/service mutations forbidden in isolated-tier shell steps.
ISOLATED_DENY_SHELL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (label, re.compile(pattern, re.IGNORECASE))
    for label, pattern in (
        ("package manager mutation", r"\bapt(?:-get)?\s+(?:install|remove|purge|upgrade)\b"),
        ("dnf mutation", r"\bdnf\s+(?:install|remove|upgrade|update)\b"),
        ("yum mutation", r"\byum\s+(?:install|remove|update)\b"),
        ("apk mutation", r"\bapk\s+(?:add|del)\b"),
        ("systemctl service change", r"\bsystemctl\s+(?:restart|enable|disable|stop|start)\b"),
    )
)


class SchemaError(ValueError):
    """Raised when a live scenario or manifest fails schema validation."""


def expand_vars(value: Any, ctx_vars: Mapping[str, str] | None = None) -> Any:
    """Substitute ${RUN_ID}/${RUN_DIR}/${CASE_SLUG} recursively via str.replace."""
    mapping = ctx_vars or {}
    if isinstance(value, str):
        out = value
        for key, replacement in mapping.items():
            out = out.replace(key, replacement)
        return out
    if isinstance(value, dict):
        return {key: expand_vars(item, mapping) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_vars(item, mapping) for item in value]
    if isinstance(value, tuple):
        return tuple(expand_vars(item, mapping) for item in value)
    return value


def check_shell_allowed(command: str, tier: str, label: str) -> None:
    """Enforce destructive and isolated-tier shell pattern denylists."""
    for pattern_label, pattern in DENY_SHELL_PATTERNS:
        if pattern.search(command):
            raise SchemaError(f"{label}: denied shell pattern ({pattern_label})")
    if tier == "isolated":
        for pattern_label, pattern in ISOLATED_DENY_SHELL_PATTERNS:
            if pattern.search(command):
                raise SchemaError(
                    f"{label}: isolated scenario uses system-wide shell command "
                    f"({pattern_label}); set tier: system-wide to permit it"
                )


def _check_bool(data: Mapping[str, Any], key: str, label: str) -> None:
    if key in data and not isinstance(data[key], bool):
        raise SchemaError(f"{label}: {key!r} must be a bool, got {type(data[key]).__name__}")


def _check_timeout(value: Any, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise SchemaError(f"{label}: timeout must be a positive number, got {value!r}")


def _check_env(value: Any, label: str) -> None:
    if value is None:
        return
    if not isinstance(value, Mapping) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in value.items()
    ):
        raise SchemaError(f"{label}: env must be a mapping of str keys to str values")


def _check_families(value: Any, label: str) -> list[str]:
    if (
        not isinstance(value, list)
        or not value
        or any(fam not in FAMILIES for fam in value)
        or len(set(value)) != len(value)
    ):
        raise SchemaError(
            f"{label}: families must be a non-empty list subset of {list(FAMILIES)} "
            f"without duplicates, got {value!r}"
        )
    return [fam for fam in FAMILIES if fam in value]


def check_kwargs_names(kwargs: Any, label: str, op_func: Any = None) -> None:
    """Reject pyinfra global keys and unknown named parameters in kwargs."""
    if not isinstance(kwargs, Mapping):
        raise SchemaError(f"{label}: kwargs must be a mapping")
    bad = FORBIDDEN_KWARG_KEYS & set(kwargs)
    if bad:
        raise SchemaError(
            f"{label}: kwargs contains forbidden pyinfra/global key(s) {sorted(bad)}; "
            "use scenario top-level sudo/su/doas/env (allowed_dropped_kwargs is not supported)"
        )
    if op_func is not None:
        named = {
            name
            for name, param in inspect.signature(op_func).parameters.items()
            if name != "ctx"
            and param.kind
            not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        }
        unknown = set(kwargs) - named
        if unknown:
            raise SchemaError(
                f"{label}: unknown kwarg(s) {sorted(unknown)} for "
                f"{getattr(op_func, '__module__', '?')}.{getattr(op_func, '__name__', '?')}"
            )


def _import_module_symbol(ref: str) -> Any:
    """Import `<module>.<attr>` under reemote.modules (last-dot split)."""
    clean = ref.removeprefix("reemote.modules.")
    if "." not in clean:
        raise SchemaError(f"symbol reference {ref!r} must be '<module>.<attr>'")
    module_name, attr_name = clean.rsplit(".", 1)
    try:
        module = import_module(f"reemote.modules.{module_name}")
    except ImportError as exc:
        raise SchemaError(f"cannot import module for {ref!r}: {exc}") from exc
    try:
        return getattr(module, attr_name)
    except AttributeError as exc:
        raise SchemaError(f"module {module_name!r} has no symbol {attr_name!r}") from exc


def resolve_fact(key: str, target: str | None = None) -> type:
    """Resolve a fact class for `<module>.<attr>` and optional target override."""
    module_name, attr = key.rsplit(".", 1)
    fact_cls = _import_module_symbol(f"{module_name}.{target or attr}")
    if not isinstance(fact_cls, type) or not hasattr(fact_cls, "process"):
        raise SchemaError(f"{key}: resolved object {fact_cls!r} is not a fact class")
    return fact_cls


def resolve_operation(key: str, target: str | None = None):
    """Resolve an async-generator operation for `<module>.<attr>`."""
    module_name, attr = key.rsplit(".", 1)
    op_func = _import_module_symbol(f"{module_name}.{target or attr}")
    if not inspect.isasyncgenfunction(op_func):
        raise SchemaError(f"{key}: resolved object {op_func!r} is not an async generator operation")
    return op_func


def resolve_named_fact(dotted: str) -> type:
    """Resolve a fact class named 'files.File' or 'reemote.modules.files.File'."""
    clean = dotted.removeprefix("reemote.modules.")
    fact_cls = _import_module_symbol(clean)
    if not isinstance(fact_cls, type) or not hasattr(fact_cls, "process"):
        raise SchemaError(f"fact {dotted!r} does not resolve to a fact class")
    return fact_cls


def _resolve_symbol_obj(symbol: Any, kind: str, key: str | None, target: str | None) -> Any:
    if symbol is not None:
        if isinstance(symbol, str):
            obj = _import_module_symbol(symbol)
        else:
            obj = symbol
        return obj
    if key is None:
        return None
    if kind == "facts":
        return resolve_fact(key, target)
    return resolve_operation(key, target)


def _normalize_common(
    data: Mapping[str, Any],
    label: str,
    defaults: Mapping[str, Any] | None,
    default_timeout: float,
) -> dict[str, Any]:
    merged: dict[str, Any] = dict(defaults or {})
    merged.update(data)
    out: dict[str, Any] = dict(merged)

    tier = out.get("tier", "isolated")
    if tier not in TIERS:
        raise SchemaError(f"{label}: tier must be 'isolated' or 'system-wide', got {tier!r}")
    out["tier"] = tier

    families = _check_families(out.get("families", list(FAMILIES)), label)
    out["families"] = families

    for key in ("requires_egress", "sudo", "su", "doas"):
        _check_bool(out, key, label)
        out[key] = bool(out.get(key, False))

    _check_env(out.get("env"), label)
    timeout = out.get("timeout", default_timeout)
    _check_timeout(timeout, label)
    out["timeout"] = timeout

    for key in ("description", "seeded_from", "notes"):
        if key in out and not isinstance(out[key], str):
            raise SchemaError(f"{label}: {key!r} must be a string")
    return out


def _validate_steps(steps: Any, label: str, tier: str) -> list[dict[str, Any]]:
    if not isinstance(steps, list):
        raise SchemaError(f"{label}: must be a list")
    normalized_steps: list[dict[str, Any]] = []
    for index, step in enumerate(steps):
        step_label = f"{label}[{index}]"
        if not isinstance(step, Mapping):
            raise SchemaError(f"{step_label}: step must be a mapping")
        has_op = "op" in step
        has_shell = "shell" in step
        if has_op == has_shell:
            raise SchemaError(f"{step_label}: step must contain exactly one of 'op' or 'shell'")
        out = dict(step)
        if has_op:
            unknown = set(out) - STEP_OP_KEYS
            if unknown:
                raise SchemaError(f"{step_label}: unknown op step key(s) {sorted(unknown)}")
            op_name = out["op"]
            if not isinstance(op_name, str) or "." not in op_name:
                raise SchemaError(f"{step_label}: 'op' must be '<module>.<op_name>'")
            if tier == "isolated" and op_name in SYSTEM_WIDE_OPERATIONS:
                raise SchemaError(
                    f"{step_label}: op {op_name!r} is system-wide and forbidden in an isolated scenario"
                )
            op_func = resolve_operation(op_name)
            if "args" in out and not isinstance(out["args"], list):
                raise SchemaError(f"{step_label}: args must be a list")
            out.setdefault("args", [])
            check_kwargs_names(out.get("kwargs", {}), step_label, op_func)
            out.setdefault("kwargs", {})
            for key in ("sudo", "su", "doas"):
                _check_bool(out, key, step_label)
                out[key] = bool(out.get(key, False))
            _check_env(out.get("env"), step_label)
            if "timeout" in out:
                _check_timeout(out["timeout"], step_label)
        else:
            unknown = set(out) - STEP_SHELL_KEYS
            if unknown:
                raise SchemaError(f"{step_label}: unknown shell step key(s) {sorted(unknown)}")
            shell = out["shell"]
            if not isinstance(shell, str) or not shell.strip():
                raise SchemaError(f"{step_label}: shell must be a non-empty string")
            check_shell_allowed(shell, tier, step_label)
            for key in ("sudo", "su", "doas"):
                _check_bool(out, key, step_label)
                out[key] = bool(out.get(key, False))
            _check_env(out.get("env"), step_label)
            _check_bool(out, "check", step_label)
            out["check"] = out.get("check", True)
            if "timeout" in out:
                _check_timeout(out["timeout"], step_label)
        normalized_steps.append(out)
    return normalized_steps


def _validate_oracles(value: Any, label: str, tier: str) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise SchemaError(f"{label}: shell oracle list must be a non-empty list")
    out_oracles: list[dict[str, Any]] = []
    for index, oracle in enumerate(value):
        olabel = f"{label}[{index}]"
        if not isinstance(oracle, Mapping):
            raise SchemaError(f"{olabel}: oracle must be a mapping")
        unknown = set(oracle) - ORACLE_KEYS
        if unknown:
            raise SchemaError(f"{olabel}: unknown oracle key(s) {sorted(unknown)}")
        cmd = oracle.get("cmd")
        if not isinstance(cmd, str) or not cmd.strip():
            raise SchemaError(f"{olabel}: cmd must be a non-empty string")
        check_shell_allowed(cmd, tier, olabel)
        exit_status = oracle.get("exit_status", 0)
        if isinstance(exit_status, bool) or not isinstance(exit_status, int):
            raise SchemaError(f"{olabel}: exit_status must be an int")
        if "stdout_contains" in oracle and not isinstance(oracle["stdout_contains"], str):
            raise SchemaError(f"{olabel}: stdout_contains must be a string")
        normalized = dict(oracle)
        normalized["exit_status"] = exit_status
        for key in ("sudo", "su", "doas"):
            _check_bool(oracle, key, olabel)
        out_oracles.append(normalized)
    return out_oracles


def _validate_lifecycle_steps(out: dict[str, Any], label: str) -> None:
    tier = out["tier"]
    out["setup"] = _validate_steps(out.get("setup", []), f"{label}.setup", tier)
    out["teardown"] = _validate_steps(out.get("teardown", []), f"{label}.teardown", tier)


def validate_fact_scenario(
    data: Mapping[str, Any],
    *,
    fact_cls: Any = None,
    label: str = "fact scenario",
    defaults: Mapping[str, Any] | None = None,
    default_timeout: float = 30.0,
    require_assertions: bool = True,
) -> dict[str, Any]:
    """Validate and normalize one live fact scenario mapping."""
    if not isinstance(data, Mapping):
        raise SchemaError(f"{label}: scenario must be a mapping, got {type(data).__name__}")
    unknown = set(data) - FACT_KEYS
    if unknown:
        raise SchemaError(f"{label}: unknown fact scenario key(s) {sorted(unknown)}")
    out = _normalize_common(data, label, defaults, default_timeout)
    _validate_lifecycle_steps(out, label)

    if "arg" in out:
        pos, kw = _split_args(out)
        try:
            if fact_cls is not None:
                _process_call_signature(fact_cls).bind_partial(*pos, **kw)
        except TypeError as exc:
            raise SchemaError(f"{label}: invalid fact arg for process(): {exc}") from exc

    if "expect" not in out:
        if require_assertions:
            raise SchemaError(f"{label}: fact scenario requires 'expect'")
        return out

    expect = out["expect"]
    if not isinstance(expect, Mapping):
        raise SchemaError(f"{label}: expect must be a mapping")
    bad_expect = set(expect) - FACT_EXPECT_KEYS
    if bad_expect:
        raise SchemaError(f"{label}: unknown expect key(s) {sorted(bad_expect)}")
    if "fact" in expect and "contains" in expect:
        raise SchemaError(f"{label}: expect 'fact' and 'contains' are mutually exclusive")
    for key in ("allow_none", "allow_false"):
        _check_bool(expect, key, f"{label}.expect")
    normalized_expect = dict(expect)
    has_shell = bool(expect.get("shell"))
    if "shell" in expect:
        normalized_expect["shell"] = _validate_oracles(
            expect["shell"], f"{label}.expect.shell", out["tier"]
        )
    substantive = "contains" in expect or has_shell
    if require_assertions and not ("fact" in expect or substantive):
        raise SchemaError(
            f"{label}: enabled fact scenario expect must include fact, contains, or shell"
        )
    if (
        "fact" in expect
        and expect["fact"] is None
        and not substantive
        and not expect.get("allow_none", False)
    ):
        raise SchemaError(
            f"{label}: expect.fact is null; set expect.allow_none: true to assert None explicitly"
        )
    if (
        "fact" in expect
        and expect["fact"] is False
        and not substantive
        and not expect.get("allow_false", False)
    ):
        raise SchemaError(
            f"{label}: expect.fact is false; set expect.allow_false: true to assert False explicitly"
        )
    out["expect"] = normalized_expect
    return out


def _validate_op_expect(value: Any, label: str, tier: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise SchemaError(f"{label}: expect must be a mapping")
    unknown = set(value) - OP_EXPECT_KEYS
    if unknown:
        raise SchemaError(f"{label}: unknown op expect key(s) {sorted(unknown)}")
    if not any(key in value for key in OP_EXPECT_KEYS):
        raise SchemaError(
            f"{label}: expect must include at least one of changed, reason, facts, shell"
        )
    normalized = dict(value)
    _check_bool(normalized, "changed", label)
    if "reason" in normalized and not isinstance(normalized["reason"], str):
        raise SchemaError(f"{label}: expect.reason must be a string")
    if "shell" in normalized:
        normalized["shell"] = _validate_oracles(normalized["shell"], f"{label}.shell", tier)
    if "facts" in normalized:
        checks = normalized["facts"]
        if not isinstance(checks, list) or not checks:
            raise SchemaError(f"{label}: expect.facts must be a non-empty list")
        checked_facts = []
        for index, check in enumerate(checks):
            flabel = f"{label}.facts[{index}]"
            if not isinstance(check, Mapping):
                raise SchemaError(f"{flabel}: entry must be a mapping")
            funknown = set(check) - OP_FACT_CHECK_KEYS
            if funknown:
                raise SchemaError(f"{flabel}: unknown key(s) {sorted(funknown)}")
            fname = check.get("fact")
            if not isinstance(fname, str) or not fname.strip():
                raise SchemaError(f"{flabel}: fact must be a non-empty '<module>.<Attr>' string")
            has_eq = "equals" in check
            has_contains = "contains" in check
            if has_eq == has_contains:
                raise SchemaError(
                    f"{flabel}: must specify exactly one of 'equals' or 'contains'"
                )
            resolve_named_fact(fname)  # validate fact path now, offline
            checked_facts.append(dict(check))
        normalized["facts"] = checked_facts
    return normalized


def _validate_expect_exception(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise SchemaError(f"{label}: expect_exception must be a mapping")
    unknown = set(value) - EXCEPTION_KEYS
    if unknown:
        raise SchemaError(f"{label}: unknown expect_exception key(s) {sorted(unknown)}")
    names: list[str] = []
    if "name" in value:
        if not isinstance(value["name"], str) or not value["name"]:
            raise SchemaError(f"{label}: expect_exception.name must be a non-empty string")
        names.append(value["name"])
    if "names" in value:
        raw_names = value["names"]
        if not isinstance(raw_names, list) or not raw_names or any(
            not isinstance(n, str) or not n for n in raw_names
        ):
            raise SchemaError(f"{label}: expect_exception.names must be a non-empty list of strings")
        names.extend(raw_names)
    if not names:
        raise SchemaError(f"{label}: expect_exception requires 'name' or 'names'")
    phase = value.get("phase", "any")
    if phase not in EXPECT_EXCEPTION_PHASES:
        raise SchemaError(
            f"{label}: expect_exception.phase must be one of {list(EXPECT_EXCEPTION_PHASES)}"
        )
    if "message_contains" in value and not isinstance(value["message_contains"], str):
        raise SchemaError(f"{label}: expect_exception.message_contains must be a string")
    normalized = dict(value)
    normalized["names"] = list(dict.fromkeys(names))
    normalized["phase"] = phase
    return normalized


def validate_operation_scenario(
    data: Mapping[str, Any],
    *,
    op_func: Any = None,
    symbol_name: str | None = None,
    label: str = "operation scenario",
    defaults: Mapping[str, Any] | None = None,
    default_timeout: float = 60.0,
    require_assertions: bool = True,
) -> dict[str, Any]:
    """Validate and normalize one live operation scenario mapping."""
    if not isinstance(data, Mapping):
        raise SchemaError(f"{label}: scenario must be a mapping, got {type(data).__name__}")
    unknown = set(data) - OP_KEYS
    if unknown:
        raise SchemaError(f"{label}: unknown operation scenario key(s) {sorted(unknown)}")
    out = _normalize_common(data, label, defaults, default_timeout)
    _validate_lifecycle_steps(out, label)

    if "args" in out and not isinstance(out["args"], list):
        raise SchemaError(f"{label}: args must be a list")
    out.setdefault("args", [])
    check_kwargs_names(out.get("kwargs", {}), label, op_func)
    out.setdefault("kwargs", {})
    for key in ("idempotence", "expect_no_commands"):
        _check_bool(out, key, label)
    out.setdefault("expect_no_commands", False)
    if out.get("idempotence") is False and not str(out.get("notes") or "").strip():
        raise SchemaError(
            f"{label}: idempotence: false requires a non-empty notes field explaining why"
        )

    tier = out["tier"]
    resolved_symbol_name = symbol_name
    if resolved_symbol_name is None and op_func is not None:
        module = getattr(op_func, "__module__", "")
        name = getattr(op_func, "__name__", "")
        parts = module.removeprefix("reemote.modules.").split(".")
        short_module = parts[0] if parts and parts[0] != module else ""
        resolved_symbol_name = f"{short_module}.{name}" if short_module else None
    if tier == "isolated" and resolved_symbol_name in SYSTEM_WIDE_OPERATIONS:
        raise SchemaError(
            f"{label}: {resolved_symbol_name} is system-wide and cannot run as tier: isolated"
        )

    has_expect = "expect" in out
    has_exc = "expect_exception" in out
    if has_expect and has_exc:
        raise SchemaError(f"{label}: 'expect' and 'expect_exception' are mutually exclusive")
    if require_assertions and not (has_expect or has_exc):
        raise SchemaError(f"{label}: operation scenario requires 'expect' or 'expect_exception'")
    if has_exc:
        if "idempotence" in data:
            raise SchemaError(
                f"{label}: expect_exception is mutually exclusive with 'idempotence'"
            )
        out["expect_exception"] = _validate_expect_exception(out["expect_exception"], label)
    elif has_expect:
        out["expect"] = _validate_op_expect(out["expect"], label, tier)
    return out


def validate_scenario(
    data: Mapping[str, Any],
    kind: str,
    *,
    key: str | None = None,
    target: str | None = None,
    symbol: Any = None,
    label: str = "scenario",
    defaults: Mapping[str, Any] | None = None,
    default_timeout: float | None = None,
    require_assertions: bool = True,
) -> dict[str, Any]:
    """Validate a scenario for kind 'facts' or 'operations' and return a fresh dict."""
    if kind not in ("facts", "operations"):
        raise SchemaError(f"{label}: kind must be 'facts' or 'operations', got {kind!r}")
    resolved = _resolve_symbol_obj(symbol, kind, key, target)
    if kind == "facts":
        if resolved is not None and not hasattr(resolved, "process"):
            raise SchemaError(f"{label}: symbol {resolved!r} is not a fact class")
        return validate_fact_scenario(
            data,
            fact_cls=resolved,
            label=label,
            defaults=defaults,
            default_timeout=default_timeout if default_timeout is not None else 30.0,
            require_assertions=require_assertions,
        )
    op_symbol_name: str | None = None
    if key:
        module_part, attr_part = key.rsplit(".", 1)
        target_part = target or attr_part
        clean_target = target_part.removeprefix("reemote.modules.")
        op_symbol_name = clean_target if "." in clean_target else f"{module_part}.{clean_target}"
    return validate_operation_scenario(
        data,
        op_func=resolved,
        symbol_name=op_symbol_name,
        label=label,
        defaults=defaults,
        default_timeout=default_timeout if default_timeout is not None else 60.0,
        require_assertions=require_assertions,
    )


EMPTY_CTX_VARS: Mapping[str, str] = MappingProxyType({})
