"""Inventory loading, SSH-only target selection, preflight, and LiveSession."""

from __future__ import annotations

import asyncio
import base64
import fnmatch
import json
import re
import secrets as secrets_stdlib
import shlex
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

from reemote.hosts import Host, InventoryError

from .manifest import ScenarioCase, validated_case_data
from .schema import FAMILIES

DEFAULT_EGRESS_PROBE = (
    "curl -fsS -o /dev/null --max-time 10 https://pypi.org "
    "|| wget -q -T 10 -O /dev/null https://pypi.org"
)
REDACTED = "***REDACTED***"
PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.DOTALL,
)
RUN_DIR_PREFIX = "/tmp/reemote-live-"
SUPPORTED_FAMILIES = frozenset(FAMILIES)

REDFAMILY_IDS = {
    "rhel",
    "redhat",
    "fedora",
    "centos",
    "rocky",
    "almalinux",
    "ol",
    "oraclelinux",
    "amzn",
    "openeuler",
    "euleros",
    "anolis",
    "scientific",
}


@dataclass
class LiveCounters:
    """Cumulative live pair counters shared across sessions (pytest adapter)."""

    selected_hosts: set[str] = field(default_factory=set)
    executed_pairs: int = 0
    passed_pairs: int = 0
    failed_pairs: int = 0
    not_applicable_pairs: int = 0
    skipped_pairs: int = 0

    def reset(self) -> None:
        self.selected_hosts.clear()
        self.executed_pairs = 0
        self.passed_pairs = 0
        self.failed_pairs = 0
        self.not_applicable_pairs = 0
        self.skipped_pairs = 0

    def record_batch(self, batch: Any, hosts: Iterable[str] = ()) -> None:
        self.selected_hosts.update(hosts)
        reports = list(getattr(batch, "reports", ()) or ())
        if not reports:
            if batch.status == "not_applicable":
                self.not_applicable_pairs += 1
            elif batch.status == "skipped":
                self.skipped_pairs += 1
            return
        for report in reports:
            if report.status == "passed":
                self.passed_pairs += 1
            elif report.status in ("failed", "quarantined", "blocked"):
                self.failed_pairs += 1
            elif report.status == "not_applicable":
                self.not_applicable_pairs += 1
            elif report.status == "skipped":
                self.skipped_pairs += 1
            if getattr(report, "executed", True):
                self.executed_pairs += 1

    def to_dict(self) -> dict[str, int]:
        return {
            "selected_hosts": len(self.selected_hosts),
            "executed_pairs": self.executed_pairs,
            "passed_pairs": self.passed_pairs,
            "failed_pairs": self.failed_pairs,
            "not_applicable_pairs": self.not_applicable_pairs,
            "skipped_pairs": self.skipped_pairs,
        }


LIVE_COUNTERS = LiveCounters()


class LiveConfigError(ValueError):
    """Configuration error in inventory or run arming (CLI exit code 2)."""


class PreflightFailureError(RuntimeError):
    """Raised internally when a host preflight check fails."""


def redact(obj: Any, secrets_set: Iterable[str] | None = None) -> Any:
    """Recursively redact inventory passwords/passphrases and private key blocks."""
    secret_list = sorted(
        {s for s in (secrets_set or ()) if isinstance(s, str) and len(s) >= 4},
        key=len,
        reverse=True,
    )

    def _redact_str(text: str) -> str:
        text = PRIVATE_KEY_RE.sub("***REDACTED PRIVATE KEY***", text)
        for secret in secret_list:
            text = text.replace(secret, REDACTED)
            encoded = base64.b64encode(secret.encode("utf-8")).decode("ascii")
            if encoded != secret:
                text = text.replace(encoded, REDACTED)
        return text

    if isinstance(obj, str):
        return _redact_str(obj)
    if isinstance(obj, Mapping):
        return {
            (redact(key, secret_list) if isinstance(key, str) else key): redact(value, secret_list)
            for key, value in obj.items()
        }
    if isinstance(obj, list):
        return [redact(item, secret_list) for item in obj]
    if isinstance(obj, tuple):
        return tuple(redact(item, secret_list) for item in obj)
    return obj


def collect_secrets(entries: Sequence[Mapping[str, Any]]) -> set[str]:
    """Collect password/passphrase strings from inventory connection/privilege."""
    secrets: set[str] = set()
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        for section_name in ("connection", "privilege"):
            section = entry.get(section_name)
            if not isinstance(section, Mapping):
                continue
            for key, value in section.items():
                if not isinstance(value, str) or not value:
                    continue
                lowered = str(key).lower()
                if (
                    "password" in lowered
                    or "passphrase" in lowered
                    or key in ("sudo_password", "su_password", "password")
                ) or "PRIVATE KEY" in value:
                    secrets.add(value)
    return secrets


def _normalize_inventory_root(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, dict) and "hosts" in data:
        hosts = data["hosts"]
        if isinstance(hosts, list):
            entries = hosts
        elif isinstance(hosts, dict):
            entries = []
            for name, value in hosts.items():
                if not isinstance(value, Mapping):
                    raise LiveConfigError(f"inventory host {name!r} entry must be an object")
                merged = dict(value)
                merged.setdefault("host", name)
                entries.append(merged)
        else:
            raise LiveConfigError("inventory 'hosts' field must be a list or object")
    elif isinstance(data, list):
        entries = data
    else:
        raise LiveConfigError(
            "inventory must be a JSON list of host entries or an object with a 'hosts' field"
        )
    return validate_inventory_entries(entries)


def validate_inventory_entries(entries: Any) -> list[dict[str, Any]]:
    """Validate SSH-only inventory entries before any Host is constructed."""
    if not isinstance(entries, list):
        raise LiveConfigError("inventory must be a list of host entries")
    seen_names: set[str] = set()
    validated: list[dict[str, Any]] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise LiveConfigError(f"inventory entry {index} must be an object")
        name = entry.get("host")
        label = repr(name) if isinstance(name, str) and name else f"at index {index}"
        if not isinstance(name, str) or not name:
            raise LiveConfigError(f"inventory entry {index} is missing a non-empty 'host' name")
        if name in seen_names:
            raise LiveConfigError(f"duplicate inventory host name {name!r}")
        seen_names.add(name)
        family = entry.get("family")
        if family not in SUPPORTED_FAMILIES:
            raise LiveConfigError(
                f"inventory host {label} has unsupported family {family!r}; "
                f"expected one of {sorted(SUPPORTED_FAMILIES)}"
            )
        connection = entry.get("connection")
        if not isinstance(connection, dict):
            raise LiveConfigError(f"inventory host {label} must carry a 'connection' mapping")
        connector = connection.get("connector", "ssh")
        if connector != "ssh":
            raise LiveConfigError(
                f"inventory host {label} has connector {connector!r}: live fixtures run on real "
                "SSH hosts from a supplied inventory, not containers/custom connectors"
            )
        try:
            Host.from_inventory(entry)
        except (InventoryError, ValueError, TypeError) as exc:
            raise LiveConfigError(f"invalid inventory entry for host {label}: {exc}") from exc
        validated.append(dict(entry))
    return validated


def load_inventory(source: str | Path | Sequence[Mapping[str, Any]] | Mapping[str, Any]) -> list[dict[str, Any]]:
    """Load a reemote inventory from a JSON file path or decoded data."""
    if isinstance(source, (str, Path)):
        if isinstance(source, str) and source.lstrip().startswith(("[", "{")):
            text = source
        else:
            path = Path(source)
            try:
                text = path.read_text(encoding="utf-8")
            except OSError as exc:
                raise LiveConfigError(f"cannot read inventory file {path}: {exc}") from exc
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LiveConfigError(f"invalid JSON inventory: {exc}") from exc
        return _normalize_inventory_root(data)
    return _normalize_inventory_root(source)


def parse_os_release(text: str) -> dict[str, str]:
    """Parse ID and ID_LIKE fields from /etc/os-release text."""
    fields: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        match = re.match(r"^(?:export\s+)?(ID|ID_LIKE)=(.*)$", line)
        if match:
            value = match.group(2).strip().strip('"').strip("'")
            fields[match.group(1)] = value
    return fields


def detect_os_family(text: str) -> str | None:
    """Map /etc/os-release text to a reemote family name or None."""
    fields = parse_os_release(text)
    distro_id = fields.get("ID", "").lower()
    id_like = set(fields.get("ID_LIKE", "").lower().split())
    ids = ({distro_id} if distro_id else set()) | id_like
    ids.discard("")
    if "alpine" in ids:
        return "Alpine"
    if distro_id in ("ubuntu", "debian"):
        return "Ubuntu"
    if ids & REDFAMILY_IDS:
        return "RedHat"
    if ids & {"debian", "ubuntu"}:
        return "Ubuntu"
    return None


class PreflightResult:
    """Result of preflight checks for one host (cached on LiveSession)."""

    def __init__(
        self,
        host_name: str,
        ok: bool,
        *,
        reason: str | None = None,
        error: str | None = None,
        privileges_checked: frozenset[str] = frozenset(),
        egress_checked: bool = False,
        duration_seconds: float = 0.0,
        distro_id: str = "",
    ):
        self.host_name = host_name
        self.ok = ok
        self.reason = reason
        self.error = error
        self.privileges_checked = frozenset(privileges_checked)
        self.egress_checked = egress_checked
        self.duration_seconds = duration_seconds
        self.distro_id = distro_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "host_name": self.host_name,
            "ok": self.ok,
            "reason": self.reason,
            "error": self.error,
            "privileges_checked": sorted(self.privileges_checked),
            "egress_checked": self.egress_checked,
            "duration_seconds": self.duration_seconds,
            "distro_id": self.distro_id,
        }


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")
    return (slug or "case")[:48]


class LiveSession:
    """Persistent-host session for live scenario runs inside one event loop."""

    def __init__(
        self,
        inventory: str | Path | Sequence[Mapping[str, Any]] | Mapping[str, Any] | None = None,
        *,
        inventory_path: str | Path | None = None,
        entries: Sequence[Mapping[str, Any]] | None = None,
        host_factory: Callable[[dict[str, Any]], Host] | None = None,
        allow_system_wide: bool = False,
        timeout_default: float | None = None,
        run_id: str | None = None,
        capture_dir: str | Path | None = None,
        capture_enabled: bool = False,
        harvest_enabled: bool = False,
        now_fn: Callable[[], datetime] | None = None,
        families: Sequence[str] | None = None,
        host_filters: Sequence[str] | None = None,
        tags: Sequence[str] | None = None,
        preflight_upfront: bool = False,
        preflight_timeout: float = 20.0,
        egress_probe_command: str = DEFAULT_EGRESS_PROBE,
    ):
        if inventory is not None and inventory_path is not None:
            raise LiveConfigError("pass either inventory or inventory_path, not both")
        if entries is not None:
            raw_entries = list(entries)
        elif inventory_path is not None:
            raw_entries = load_inventory(inventory_path)
        elif inventory is not None:
            raw_entries = load_inventory(inventory)
        else:
            raise LiveConfigError("LiveSession requires an inventory path or entries")

        validated = validate_inventory_entries(raw_entries)
        if families is not None and any(fam not in SUPPORTED_FAMILIES for fam in families):
            raise LiveConfigError(f"invalid --family filter(s): {list(families)!r}")

        self.raw_entries = validated
        self.entries = validated
        self.secrets = collect_secrets(validated)
        self.allow_system_wide = bool(allow_system_wide)
        self.timeout_default = timeout_default
        self.capture_dir = Path(capture_dir) if capture_dir is not None else None
        self.capture_enabled = bool(capture_enabled)
        self.harvest_enabled = bool(harvest_enabled)
        if self.capture_dir is not None:
            from .capture import guard_capture_root
            guard_capture_root(self.capture_dir)
        self.pending_candidates: list[dict[str, Any]] = []
        self.capture_errors: list[str] = []
        self.now_fn = now_fn or (lambda: datetime.now(UTC))
        self.preflight_timeout = preflight_timeout
        self.preflight_upfront = preflight_upfront
        self.egress_probe_command = egress_probe_command

        self.run_id = run_id or (
            f"lf-{self.now_fn().astimezone(UTC).strftime('%Y%m%dT%H%M%SZ')}-"
            f"{secrets_stdlib.token_hex(3)}"
        )
        if not re.fullmatch(r"[A-Za-z0-9-]+", self.run_id or ""):
            raise LiveConfigError(f"run_id must use safe charset [A-Za-z0-9-], got {run_id!r}")

        if host_factory is not None:
            factory = host_factory
        else:
            from .capture import RecordingHost
            factory = RecordingHost.from_inventory
        self.hosts: list[Host] = [factory(entry) for entry in validated]
        self.host_map: dict[str, Host] = {host.name: host for host in self.hosts}
        self.selected_hosts: list[Host] = [
            host for host in self.hosts if self._host_selected(host, families, host_filters, tags)
        ]

        self.quarantine: dict[str, dict[str, str]] = {}
        self.preflight_results: dict[str, PreflightResult] = {}
        self.preflight_failed: set[str] = set()
        self.touched_hosts: set[str] = set()
        self.reports: list[Any] = []
        self.close_errors: list[str] = []
        self._scenarios_selected = 0

    @staticmethod
    def _host_selected(host: Host, families, host_filters, tags) -> bool:
        if families is not None and host.family not in families:
            return False
        if host_filters and not any(
            fnmatch.fnmatchcase(host.name, pattern) for pattern in host_filters
        ):
            return False
        return not (tags and not (set(getattr(host, "tags", None) or ()) & set(tags)))

    @property
    def run_dir(self) -> str:
        return f"{RUN_DIR_PREFIX}{self.run_id}"

    @property
    def capture_root(self) -> Path:
        """Spool directory for verified/rejected candidates and failure bundles."""
        if self.capture_dir is not None:
            return self.capture_dir
        return Path(".cache/live-captures") / self.run_id

    def ctx_vars(self, case_name: str = "case") -> dict[str, str]:
        """Return placeholder substitution map for a scenario case."""
        return {
            "${RUN_ID}": self.run_id,
            "${RUN_DIR}": self.run_dir,
            "${CASE_SLUG}": _slugify(case_name),
        }

    def redact(self, obj: Any) -> Any:
        """Redact session inventory secrets from text or JSON structures."""
        return redact(obj, self.secrets)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        # Best-effort removal of ${RUN_DIR} on hosts where it was created.
        assert self.run_id and self.run_dir == f"{RUN_DIR_PREFIX}{self.run_id}"
        if self.run_dir.startswith(RUN_DIR_PREFIX):
            cleanup_cmd = f"rm -rf -- {shlex.quote(self.run_dir)}"
            for name in sorted(self.touched_hosts):
                host = self.host_map.get(name)
                if host is None:
                    continue
                try:
                    await asyncio.wait_for(host.run_shell(cleanup_cmd, check=False), timeout=15.0)
                except Exception as close_exc:  # noqa: BLE001 - recorded best-effort cleanup
                    self.close_errors.append(
                        self.redact(f"run_dir cleanup failed on {name}: {close_exc}")
                    )
        # Close every host before the owning asyncio.run loop exits.
        for host in self.hosts:
            try:
                await asyncio.wait_for(host.aclose(), timeout=15.0)
            except Exception as close_exc:  # noqa: BLE001 - never leak one host's close error
                self.close_errors.append(
                    self.redact(f"host aclose failed on {host.name}: {close_exc}")
                )

    async def quarantine_host(self, host: Host, reason: str) -> None:
        """Record host quarantine and close its transport connection."""
        if host.name not in self.quarantine:
            self.quarantine[host.name] = {
                "reason": self.redact(str(reason)),
                "at": self.now_fn().astimezone(UTC).isoformat(),
            }
        try:
            await asyncio.wait_for(host.aclose(), timeout=10.0)
        except Exception as close_exc:  # noqa: BLE001 - recorded in close_errors
            self.close_errors.append(
                self.redact(f"quarantine aclose failed on {host.name}: {close_exc}")
            )

    async def preflight(
        self,
        host: Host,
        *,
        privileges: Sequence[str] = (),
        requires_egress: bool = False,
    ) -> PreflightResult:
        """Run cached connectivity/family/privilege/egress preflight on a host."""
        t0 = time.monotonic()
        if host.name in self.quarantine:
            cached_fail = self.preflight_results.get(host.name)
            if cached_fail is not None and not cached_fail.ok:
                return cached_fail
            reason_text = self.quarantine[host.name]["reason"]
            result = PreflightResult(
                host.name,
                False,
                reason="quarantined",
                error=self.redact(f"host is quarantined: {reason_text}"),
            )
            self.preflight_results[host.name] = result
            self.preflight_failed.add(host.name)
            return result

        prev = self.preflight_results.get(host.name)
        if prev is not None and not prev.ok:
            return prev

        checked_privs = set(prev.privileges_checked) if prev else set()
        egress_checked = prev.egress_checked if prev else False
        want_privs = sorted(set(privileges) - checked_privs)
        want_egress = requires_egress and not egress_checked
        if prev is not None and prev.ok and not want_privs and not want_egress:
            return prev

        async def _fail(reason: str, message: str, distro_id: str = "") -> PreflightResult:
            msg = self.redact(message)
            result = PreflightResult(
                host.name,
                False,
                reason=reason,
                error=msg,
                privileges_checked=frozenset(checked_privs),
                egress_checked=egress_checked,
                duration_seconds=time.monotonic() - t0,
                distro_id=distro_id,
            )
            self.preflight_results[host.name] = result
            self.preflight_failed.add(host.name)
            await self.quarantine_host(host, msg)
            return result

        step_reason = "connectivity"
        try:
            if prev is None:
                await asyncio.wait_for(
                    host.run_shell("true", check=True), timeout=self.preflight_timeout
                )
                step_reason = "family"
                os_text = await asyncio.wait_for(
                    host.run_shell("cat /etc/os-release", check=True),
                    timeout=self.preflight_timeout,
                )
                fields = parse_os_release(os_text)
                detected = detect_os_family(os_text)
                distro_desc = f"ID={fields.get('ID')!r} ID_LIKE={fields.get('ID_LIKE')!r}"
                if detected != host.family:
                    return await _fail(
                        "family",
                        f"preflight family mismatch on {host.name}: inventory family "
                        f"{host.family!r} vs detected {detected!r} ({distro_desc})",
                        distro_id=fields.get("ID", ""),
                    )

            step_reason = "privilege"
            for method in want_privs:
                if method not in ("sudo", "su", "doas"):
                    raise LiveConfigError(f"unknown privilege method {method!r}")
                if method in ("sudo", "doas"):
                    await asyncio.wait_for(
                        host.run_shell(f"command -v {method}", check=True),
                        timeout=self.preflight_timeout,
                    )
                await asyncio.wait_for(
                    host.run_shell_privileged("true", **{method: True}),
                    timeout=self.preflight_timeout,
                )
                checked_privs.add(method)

            if want_egress:
                step_reason = "egress"
                await asyncio.wait_for(
                    host.run_shell(self.egress_probe_command, check=True),
                    timeout=self.preflight_timeout,
                )
                egress_checked = True
        except LiveConfigError:
            raise
        except Exception as exc:  # noqa: BLE001 - classified into preflight failure reason
            reason_kind = step_reason
            return await _fail(
                reason_kind,
                f"preflight {reason_kind} check failed on {host.name} "
                f"({getattr(host, 'address', '') or host.name}): {type(exc).__name__}: {exc}",
            )

        result = PreflightResult(
            host.name,
            True,
            privileges_checked=frozenset(checked_privs),
            egress_checked=egress_checked,
            duration_seconds=time.monotonic() - t0,
        )
        self.preflight_results[host.name] = result
        return result

    async def ensure_run_dir(self, host: Host) -> None:
        """Create ${RUN_DIR} with mode 0700 on a target host and track it."""
        assert self.run_dir.startswith(RUN_DIR_PREFIX)
        self.touched_hosts.add(host.name)
        cmd = f"mkdir -p -- {shlex.quote(self.run_dir)} && chmod 700 -- {shlex.quote(self.run_dir)}"
        await asyncio.wait_for(host.run_shell(cmd, check=True), timeout=self.preflight_timeout)

    def summary_counters(self, scenarios_selected: int | None = None) -> dict[str, int]:
        """Compute non-vacuous execution counters from accumulated reports."""
        return {
            "selected_hosts": len(self.selected_hosts),
            "scenarios_selected": (
                scenarios_selected if scenarios_selected is not None else self._scenarios_selected
            ),
            "executed_pairs": sum(1 for r in self.reports if getattr(r, "executed", True)),
            "passed_pairs": sum(1 for r in self.reports if r.status == "passed"),
            "failed_pairs": sum(
                1 for r in self.reports if r.status in ("failed", "quarantined", "blocked")
            ),
            "not_applicable_pairs": sum(1 for r in self.reports if r.status == "not_applicable"),
            "disabled_skips": sum(1 for r in self.reports if r.status == "skipped"),
            "quarantined_hosts": len(self.quarantine),
        }

    async def run_all(self, cases, *, timeout_override: float | None = None):
        """Run selected ScenarioCase objects strictly serially on selected hosts."""
        from .runner import SuiteReport, run_fact_scenario, run_operation_scenario

        self.reports = []
        self._scenarios_selected = sum(1 for case in cases if case.status == "enabled")

        prepared: list[tuple[ScenarioCase, Any, dict[str, Any] | None]] = []
        system_wide_ids: list[str] = []
        for case in cases:
            if case.status == "disabled":
                prepared.append((case, None, None))
                continue
            symbol, data = validated_case_data(case, timeout_override=timeout_override)
            if data["tier"] == "system-wide" and not self.allow_system_wide:
                system_wide_ids.append(case.scenario_id)
            prepared.append((case, symbol, data))
        if system_wide_ids:
            raise LiveConfigError(
                "system-wide live scenarios selected without --allow-system-wide: "
                f"{sorted(system_wide_ids)}. Pass --allow-system-wide or narrow --module/-k."
            )

        if self.preflight_upfront and self.selected_hosts:
            all_privs = sorted(
                {
                    key
                    for _, _, data in prepared
                    if data is not None
                    for key in ("sudo", "su", "doas")
                    if data.get(key)
                }
            )
            any_egress = any(data is not None and data.get("requires_egress") for _, _, data in prepared)
            for host in self.selected_hosts:
                await self.preflight(host, privileges=all_privs, requires_egress=any_egress)

        for host in self.selected_hosts:
            for case, symbol, data in prepared:
                if case.status == "disabled":
                    from .runner import make_terminal_report

                    self.reports.append(
                        make_terminal_report(
                            session=self,
                            host=host,
                            scenario_id=case.scenario_id,
                            tier=str(
                                (case.data.get("tier") if isinstance(case.data, Mapping) else None)
                                or case.defaults.get("tier", "isolated")
                            ),
                            status="skipped",
                            message=case.reason or "disabled in live manifest",
                        )
                    )
                    continue
                if data is None or symbol is None:
                    continue
                if case.kind == "facts":
                    report = await run_fact_scenario(
                        host,
                        symbol,
                        data,
                        self,
                        scenario_id=case.scenario_id,
                        case_name=case.case_name,
                    )
                else:
                    report = await run_operation_scenario(
                        host,
                        symbol,
                        data,
                        self,
                        scenario_id=case.scenario_id,
                        case_name=case.case_name,
                    )
                self.reports.append(report)

        return SuiteReport(
            run_id=self.run_id,
            reports=list(self.reports),
            counters=self.summary_counters(),
            quarantine=dict(self.quarantine),
            close_errors=list(self.close_errors),
        )

    async def run_one(
        self,
        kind: str,
        key: str,
        test_name: str,
        test_data: Any,
        *,
        status: str = "enabled",
        reason: str | None = None,
        target: str | None = None,
        defaults: Mapping[str, Any] | None = None,
        timeout_override: float | None = None,
    ):
        """Run one scenario case on all selected hosts matching its families."""
        from .runner import ScenarioBatch, run_fact_scenario, run_operation_scenario

        case = ScenarioCase(
            kind=kind,
            key=key,
            case_name=test_name,
            data=test_data,
            status=status,
            reason=reason,
            target=target,
            defaults=dict(defaults or {}),
        )
        scenario_id = case.scenario_id
        if status == "disabled":
            batch = ScenarioBatch(
                scenario_id=scenario_id,
                status="skipped",
                reports=[],
                reason=reason or "disabled in live manifest",
            )
            LIVE_COUNTERS.record_batch(batch, hosts=(h.name for h in self.selected_hosts))
            return batch
        symbol, data = validated_case_data(case, timeout_override=timeout_override)
        if data["tier"] == "system-wide" and not self.allow_system_wide:
            raise LiveConfigError(
                f"system-wide live scenario {scenario_id} requires --allow-system-wide "
                "or --live-allow-system-wide"
            )
        matching_hosts = [h for h in self.selected_hosts if h.family in data["families"]]
        if not matching_hosts:
            reason_text = (
                f"no selected hosts of families {data['families']} match {scenario_id}"
                if self.selected_hosts
                else "no selected hosts in inventory for live session"
            )
            self._scenarios_selected += 1
            batch = ScenarioBatch(
                scenario_id=scenario_id,
                status="not_applicable",
                reports=[],
                reason=reason_text,
            )
            LIVE_COUNTERS.record_batch(batch, hosts=(h.name for h in self.selected_hosts))
            return batch

        reports = []
        for host in matching_hosts:
            if kind == "facts":
                report = await run_fact_scenario(
                    host, symbol, data, self, scenario_id=scenario_id, case_name=test_name
                )
            else:
                report = await run_operation_scenario(
                    host, symbol, data, self, scenario_id=scenario_id, case_name=test_name
                )
            reports.append(report)
        self.reports.extend(reports)
        overall = (
            "failed"
            if any(r.status in ("failed", "quarantined", "blocked") for r in reports)
            else "passed"
        )
        batch = ScenarioBatch(
            scenario_id=scenario_id, status=overall, reports=reports, reason=None
        )
        LIVE_COUNTERS.record_batch(batch, hosts=(h.name for h in self.selected_hosts))
        return batch
