"""Live manifest validation, disk completeness, and scenario discovery."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .schema import (
    FAMILIES,
    MANIFEST_DEFAULT_KEYS,
    TIERS,
    SchemaError,
    resolve_fact,
    resolve_operation,
    validate_scenario,
)

MANIFEST_VERSION = 1
MANIFEST_SECTIONS = ("facts", "operations")
SCENARIO_SUFFIXES = {".yaml", ".yml", ".json"}
ENTRY_KEYS = frozenset({"status", "reason", "target", "tier", "families", "timeout"})
ENTRY_STATUSES = ("enabled", "disabled")


@dataclass(frozen=True)
class ScenarioCase:
    """One discovered live scenario file within its manifest entry."""

    kind: str
    key: str
    case_name: str
    data: Any
    status: str
    reason: str | None = None
    target: str | None = None
    defaults: Mapping[str, Any] = field(default_factory=dict)
    path: str | None = None

    @property
    def scenario_id(self) -> str:
        return f"{self.kind}:{self.key}/{self.case_name}"


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Read and structurally validate a live manifest JSON file."""
    manifest_path = Path(path)
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SchemaError(f"cannot load live manifest {manifest_path}: {exc}") from exc
    return validate_manifest_structure(raw)


def validate_manifest_structure(manifest: Any) -> dict[str, Any]:
    """Validate manifest JSON structure without touching scenario YAML."""
    if not isinstance(manifest, dict):
        raise SchemaError("live manifest root must be a JSON object")
    unknown_top = set(manifest) - {"version", *MANIFEST_SECTIONS}
    if unknown_top:
        raise SchemaError(f"manifest unknown top-level key(s) {sorted(unknown_top)}")
    if manifest.get("version") != MANIFEST_VERSION:
        raise SchemaError(f"manifest version must be {MANIFEST_VERSION}")

    normalized: dict[str, Any] = {"version": MANIFEST_VERSION}
    for section in MANIFEST_SECTIONS:
        entries = manifest.get(section, {})
        if not isinstance(entries, dict):
            raise SchemaError(f"manifest section {section!r} must be an object")
        norm_entries: dict[str, dict[str, Any]] = {}
        for key, entry in entries.items():
            label = f"manifest.{section}.{key}"
            if not isinstance(key, str) or "." not in key:
                raise SchemaError(f"{label}: key must be '<module>.<attr>'")
            module_part, attr_part = key.rsplit(".", 1)
            if not module_part or not attr_part:
                raise SchemaError(f"{label}: key must be '<module>.<attr>'")
            if not isinstance(entry, dict):
                raise SchemaError(f"{label}: entry must be an object")
            unknown = set(entry) - ENTRY_KEYS
            if unknown:
                raise SchemaError(f"{label}: unknown entry key(s) {sorted(unknown)}")
            status = entry.get("status")
            if status not in ENTRY_STATUSES:
                raise SchemaError(
                    f"{label}: status must be 'enabled' or 'disabled' (no alias live)"
                )
            reason = entry.get("reason")
            if status == "disabled" and (not isinstance(reason, str) or not reason.strip()):
                raise SchemaError(f"{label}: disabled entry requires a non-empty reason")
            if reason is not None and not isinstance(reason, str):
                raise SchemaError(f"{label}: reason must be a string")
            if "target" in entry and (
                not isinstance(entry["target"], str) or not entry["target"].strip()
            ):
                raise SchemaError(f"{label}: target must be a non-empty string")
            if "tier" in entry and entry["tier"] not in TIERS:
                raise SchemaError(f"{label}: tier must be 'isolated' or 'system-wide'")
            if "families" in entry:
                fams = entry["families"]
                if (
                    not isinstance(fams, list)
                    or not fams
                    or any(f not in FAMILIES for f in fams)
                    or len(set(fams)) != len(fams)
                ):
                    raise SchemaError(f"{label}: invalid families subset {fams!r}")
            if "timeout" in entry:
                timeout = entry["timeout"]
                if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
                    raise SchemaError(f"{label}: timeout must be a positive number")
            norm_entries[key] = dict(entry)
        normalized[section] = norm_entries
    return normalized


def _leaf_files(leaf_dir: Path) -> list[Path]:
    """Return sorted scenario files in a leaf dir, rejecting duplicate stems."""
    files = sorted(
        (p for p in leaf_dir.iterdir() if p.is_file() and p.suffix in SCENARIO_SUFFIXES),
        key=lambda p: p.name,
    )
    seen: dict[str, Path] = {}
    for path in files:
        if path.stem in seen:
            raise ValueError(
                f"Duplicate fixture stem {path.stem!r} in {leaf_dir}: "
                f"{seen[path.stem].name} and {path.name}"
            )
        seen[path.stem] = path
    return files


def _discover_disk_keys(data_root: Path) -> tuple[dict[str, Path], list[str]]:
    """Map '<module>.<attr>' leaf dirs on disk and collect layout errors."""
    errors: list[str] = []
    disk_keys: dict[str, Path] = {}
    if not data_root.is_dir():
        return {}, [f"live data root directory not found: {data_root}"]
    for module_dir in sorted(data_root.iterdir(), key=lambda p: p.name):
        if not module_dir.is_dir() or module_dir.name.startswith(".") or module_dir.name == "__pycache__":
            continue
        if (module_dir / "__init__.py").exists():
            errors.append(f"module data dir must not contain __init__.py: {module_dir}")
        for child in sorted(module_dir.iterdir(), key=lambda p: p.name):
            if child.is_file():
                errors.append(f"stray file directly inside module dir: {child}")
            elif child.is_dir() and not child.name.startswith(".") and child.name != "__pycache__":
                key = f"{module_dir.name}.{child.name}"
                if (child / "__init__.py").exists():
                    errors.append(f"leaf data dir must not contain __init__.py: {child}")
                try:
                    _leaf_files(child)
                except ValueError as exc:
                    errors.append(str(exc))
                disk_keys[key] = child
    return disk_keys, errors


def _try_resolve_entry(key: str, entry: Mapping[str, Any]) -> Any | None:
    target = entry.get("target")
    try:
        return resolve_fact(key, target)
    except (SchemaError, ImportError):
        try:
            return resolve_operation(key, target)
        except (SchemaError, ImportError):
            return None


def collect_manifest_errors(manifest: Any, data_root: str | Path) -> list[str]:
    """Aggregate manifest structure and disk-to-manifest completeness errors.

    Pure filesystem and local import checks: never loads scenario YAML or opens
    network connections. Suitable for import-time loader gating.
    """
    errors: list[str] = []
    try:
        norm = validate_manifest_structure(manifest)
    except SchemaError as exc:
        return [str(exc)]

    data_root = Path(data_root)
    disk_keys, disk_errors = _discover_disk_keys(data_root)
    errors.extend(disk_errors)

    facts = norm["facts"]
    operations = norm["operations"]
    overlap = set(facts) & set(operations)
    if overlap:
        errors.append(f"keys listed in both facts and operations sections: {sorted(overlap)}")

    manifest_keys = set(facts) | set(operations)
    for section_name, entries in (("facts", facts), ("operations", operations)):
        for key, entry in entries.items():
            label = f"manifest.{section_name}.{key}"
            status = entry["status"]
            module_name, attr_name = key.rsplit(".", 1)
            symbol = _try_resolve_entry(key, entry)
            if symbol is None:
                if status == "enabled":
                    errors.append(
                        f"{label}: enabled target {module_name}.{entry.get('target') or attr_name} "
                        "cannot be imported from reemote.modules"
                    )
            else:
                actual_section = "facts" if hasattr(symbol, "process") else "operations"
                if actual_section != section_name:
                    errors.append(
                        f"{label}: symbol is a {'fact' if actual_section == 'facts' else 'non-fact'}, "
                        f"but entry is listed under {section_name!r}"
                    )
                elif status == "enabled" and actual_section == "operations":
                    import inspect

                    if not inspect.isasyncgenfunction(symbol):
                        errors.append(f"{label}: enabled operation is not an async generator function")

            leaf_dir = data_root / module_name / attr_name
            if not leaf_dir.is_dir():
                if status == "enabled":
                    # Enabled entries must have their leaf directory on disk.
                    # Disabled entries may reserve a key without one yet.
                    errors.append(f"{label}: manifest entry has no leaf directory {leaf_dir}")
            else:
                try:
                    _leaf_files(leaf_dir)
                except ValueError as exc:
                    if str(exc) not in errors:
                        errors.append(str(exc))

    unclassified = sorted(set(disk_keys) - manifest_keys)
    if unclassified:
        errors.append(f"on-disk live leaf directories missing from manifest: {unclassified}")
    return errors


def check_manifest(
    manifest_or_path: Mapping[str, Any] | str | Path,
    data_root: str | Path,
) -> dict[str, Any]:
    """Validate manifest structure and disk completeness (no YAML, no network)."""
    manifest = (
        load_manifest(manifest_or_path)
        if isinstance(manifest_or_path, (str, Path))
        else validate_manifest_structure(dict(manifest_or_path))
    )
    errors = collect_manifest_errors(manifest, data_root)
    if errors:
        raise ValueError("live manifest completeness check failed:\n  " + "\n  ".join(errors))
    return manifest


def entry_defaults(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Extract per-entry defaults (tier/families/timeout) for scenario merging."""
    return {k: entry[k] for k in MANIFEST_DEFAULT_KEYS if k in entry}


def _read_case_file(path: Path) -> Any:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise SchemaError(f"cannot read live scenario {path}: {exc}") from exc


def load_scenario_cases(
    manifest: Mapping[str, Any],
    data_root: str | Path,
    *,
    kind: str | None = None,
    modules: list[str] | tuple[str, ...] | None = None,
    keyword: str | None = None,
    include_disabled: bool = True,
) -> list[ScenarioCase]:
    """Load scenario files from manifest entries in deterministic order.

    Scenario files are returned for both enabled and (optionally) disabled
    entries; callers validate schemas via validate_case / validated_case_data.
    """
    norm = validate_manifest_structure(dict(manifest))
    data_root = Path(data_root)
    cases: list[ScenarioCase] = []
    for section in MANIFEST_SECTIONS:
        if kind is not None and section != kind:
            continue
        for key, entry in norm[section].items():
            module_name, attr_name = key.rsplit(".", 1)
            if modules and module_name not in modules and key.split(".", 1)[0] not in modules:
                continue
            status = entry["status"]
            if status == "disabled" and not include_disabled:
                continue
            leaf_dir = data_root / module_name / attr_name
            if not leaf_dir.is_dir():
                continue
            for path in _leaf_files(leaf_dir):
                case = ScenarioCase(
                    kind=section,
                    key=key,
                    case_name=path.stem,
                    data=_read_case_file(path),
                    status=status,
                    reason=entry.get("reason"),
                    target=entry.get("target"),
                    defaults=entry_defaults(entry),
                    path=str(path),
                )
                if keyword and keyword not in case.scenario_id:
                    continue
                cases.append(case)
    return cases


def validated_case_data(
    case: ScenarioCase,
    *,
    timeout_override: float | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Merge manifest defaults, validate scenario schema, and return (symbol, data).

    Returns (fact_cls, validated_dict) for facts and (op_func, validated_dict)
    for operations. Raises SchemaError on any validation failure.
    """
    label = f"{case.scenario_id}" + (f" ({case.path})" if case.path else "")
    if not isinstance(case.data, Mapping):
        raise SchemaError(f"{label}: scenario root must be a mapping, got {type(case.data).__name__}")
    require_assertions = case.status == "enabled"
    if case.kind == "facts":
        fact_cls = resolve_fact(case.key, case.target)
        data = validate_scenario(
            case.data,
            "facts",
            symbol=fact_cls,
            label=label,
            defaults=case.defaults,
            default_timeout=timeout_override,
            require_assertions=require_assertions,
        )
        return fact_cls, data
    op_func = resolve_operation(case.key, case.target)
    data = validate_scenario(
        case.data,
        "operations",
        key=case.key,
        target=case.target,
        symbol=op_func,
        label=label,
        defaults=case.defaults,
        default_timeout=timeout_override,
        require_assertions=require_assertions,
    )
    return op_func, data


def validate_tree(
    data_root: str | Path,
    manifest_path: str | Path | None = None,
) -> list[str]:
    """Offline validation of live manifest completeness and every scenario file.

    Aggregates errors instead of stopping at the first. Never touches network.
    """
    data_root = Path(data_root)
    manifest_path = Path(manifest_path) if manifest_path is not None else data_root / "manifest.json"
    errors: list[str] = []
    try:
        manifest = load_manifest(manifest_path)
    except SchemaError as exc:
        return [str(exc)]
    errors.extend(collect_manifest_errors(manifest, data_root))
    try:
        cases = load_scenario_cases(manifest, data_root)
    except (SchemaError, ValueError, OSError) as exc:
        message = str(exc)
        if message not in errors:
            errors.append(message)
        return errors
    for case in cases:
        try:
            validated_case_data(case)
        except (SchemaError, ValueError, TypeError) as exc:
            errors.append(str(exc))
    return list(dict.fromkeys(errors))
