"""Offline tests for live manifest completeness and scenario discovery."""

from __future__ import annotations

import json

import pytest

from reemote_testing.live.manifest import (
    check_manifest,
    collect_manifest_errors,
    load_manifest,
    load_scenario_cases,
    validate_manifest_structure,
    validate_tree,
    validated_case_data,
)
from reemote_testing.live.schema import SchemaError


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _write_yaml(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _make_valid_tree(tmp_path):
    root = tmp_path / "live"
    manifest = {
        "version": 1,
        "facts": {"files.File": {"status": "enabled"}},
        "operations": {
            "files.put": {"status": "enabled", "tier": "isolated"},
            "apt.packages": {"status": "disabled", "reason": "system-wide tier requires review"},
        },
    }
    _write_json(root / "manifest.json", manifest)
    _write_yaml(
        root / "files/File/basic.yaml",
        'arg: "/tmp/reemote-live-x/f.txt"\nexpect:\n  contains: {size: 1}\n',
    )
    _write_yaml(
        root / "files/put/upload.yaml",
        'kwargs:\n  src: "io:hello"\n  dest: "/tmp/reemote-live-x/f.txt"\nexpect:\n  changed: true\n',
    )
    return root, manifest


def test_valid_tree_passes_and_discovery_merges_defaults(tmp_path):
    root, manifest = _make_valid_tree(tmp_path)
    assert validate_tree(root) == []
    check_manifest(manifest, root)
    check_manifest(load_manifest(root / "manifest.json"), root)

    cases = load_scenario_cases(manifest, root)
    assert [c.scenario_id for c in cases] == [
        "facts:files.File/basic",
        "operations:files.put/upload",
    ]
    only_ops = load_scenario_cases(manifest, root, kind="operations", modules=["files"])
    assert len(only_ops) == 1
    assert load_scenario_cases(manifest, root, keyword="upload") == only_ops
    assert load_scenario_cases(manifest, root, keyword="nomatch") == []
    assert load_scenario_cases(manifest, root, include_disabled=False) == cases


def test_defaults_from_entry_and_target_override(tmp_path):
    root, manifest = _make_valid_tree(tmp_path)
    manifest["operations"]["files.put"]["timeout"] = 42
    manifest["operations"]["files.put"]["families"] = ["Alpine"]
    _write_json(root / "manifest.json", manifest)
    cases = load_scenario_cases(manifest, root, kind="operations")
    _, data = validated_case_data(cases[0])
    assert data["timeout"] == 42
    assert data["families"] == ["Alpine"]

    # target override resolves an alternate attribute within the module.
    manifest["facts"]["files.File"] = {"status": "enabled", "target": "FileContents"}
    _write_yaml(
        root / "files/File/read.yaml",
        'arg: "/tmp/reemote-live-x/f.txt"\nexpect:\n  fact: "hi"\n',
    )
    fact_cases = load_scenario_cases(manifest, root, kind="facts")
    resolved = [validated_case_data(c)[0].__name__ for c in fact_cases]
    assert resolved == ["FileContents", "FileContents"] or all(n == "FileContents" for n in resolved)


def test_extra_disk_dir_and_missing_disk_dir_and_disabled_optional_dir(tmp_path):
    root, manifest = _make_valid_tree(tmp_path)
    (root / "files/ExtraUnlisted").mkdir(parents=True)
    _write_yaml(root / "files/ExtraUnlisted/x.yaml", "expect: {fact: 1}\n")
    errors = collect_manifest_errors(manifest, root)
    assert any("ExtraUnlisted" in e or "unclassified" in e.lower() or "manifest" in e.lower() for e in errors)
    assert validate_tree(root) != []

    # Remove an enabled entry's leaf dir -> error.
    (root / "files/put/upload.yaml").unlink()
    (root / "files/put").rmdir()
    errors = collect_manifest_errors(manifest, root)
    assert any("files.put" in e and "leaf directory" in e for e in errors)

    # Disabled entry without leaf dir is fine, and must have reason.
    ok_manifest = {
        "version": 1,
        "facts": {},
        "operations": {"files.file": {"status": "disabled", "reason": "not curated yet"}},
    }
    empty_root = tmp_path / "empty-live"
    empty_root.mkdir()
    assert collect_manifest_errors(ok_manifest, empty_root) == []


def test_duplicate_stem_unknown_status_and_disabled_without_reason(tmp_path):
    root, manifest = _make_valid_tree(tmp_path)
    _write_json(root / "files/File/basic.json", {"arg": "/tmp/a", "expect": {"fact": 1}})
    with pytest.raises(ValueError, match="Duplicate fixture stem"):
        check_manifest(manifest, root)
    assert any("Duplicate fixture stem" in e for e in validate_tree(root))

    for bad_status in ("alias", "pending-triage", "broken"):
        with pytest.raises(SchemaError):
            validate_manifest_structure(
                {"version": 1, "facts": {"files.File": {"status": bad_status}}, "operations": {}}
            )
    with pytest.raises(SchemaError, match="reason"):
        validate_manifest_structure(
            {"version": 1, "facts": {}, "operations": {"files.file": {"status": "disabled"}}}
        )
    with pytest.raises(SchemaError, match="version"):
        validate_manifest_structure({"version": 2, "facts": {}, "operations": {}})


def test_layout_rules_and_wrong_section_and_unimportable_target(tmp_path):
    root, manifest = _make_valid_tree(tmp_path)
    (root / "files/__init__.py").write_text("", encoding="utf-8")
    (root / "files/File/__init__.py").write_text("", encoding="utf-8")
    (root / "files/stray.txt").write_text("x", encoding="utf-8")
    errors = collect_manifest_errors(manifest, root)
    assert any("__init__.py" in e for e in errors)
    assert any("stray file" in e for e in errors)

    bad_manifest = {
        "version": 1,
        "facts": {"files.file": {"status": "enabled"}},
        "operations": {"files.File": {"status": "enabled"}},
    }
    (root / "files/file").mkdir(parents=True, exist_ok=True)
    errors = collect_manifest_errors(bad_manifest, root)
    assert any("listed under" in e for e in errors)
    assert any("both facts and operations" in e or "both" in e for e in collect_manifest_errors(
        {"version": 1, "facts": {"files.File": {"status": "enabled"}}, "operations": {"files.File": {"status": "enabled"}}},
        root,
    ))

    unimportable = {
        "version": 1,
        "facts": {"files.DoesNotExistXYZ": {"status": "enabled"}},
        "operations": {},
    }
    (root / "files/DoesNotExistXYZ").mkdir(parents=True, exist_ok=True)
    assert any("cannot be imported" in e for e in collect_manifest_errors(unimportable, root))


def test_disabled_files_still_validated_and_anti_vacuity_enforced_for_enabled(tmp_path):
    root, manifest = _make_valid_tree(tmp_path)
    # Vacuous enabled fact scenario fails validate_tree.
    _write_yaml(root / "files/File/vacuous.yaml", "expect: {}\n")
    errors = validate_tree(root)
    assert any("vacuous" in e and ("fact, contains, or shell" in e or "expect" in e) for e in errors)

    # Disabled entry files are still schema-checked by validate (unknown key fails),
    # even though require_assertions is relaxed.
    _write_yaml(
        root / "apt/packages/placeholder.yaml",
        "tier: bogus-tier\nexpect: {}\n",
    )
    (root / "apt/packages").mkdir(parents=True, exist_ok=True)
    errors = validate_tree(root)
    assert any("placeholder" in e and "tier" in e for e in errors)

    # Disabled vacuous scenario with valid schema passes require_assertions=False.
    (root / "apt/packages/placeholder.yaml").unlink()
    manifest["facts"]["files.File"]["status"] = "disabled"
    manifest["facts"]["files.File"]["reason"] = "under review"
    _write_json(root / "manifest.json", manifest)
    (root / "files/File/basic.yaml").unlink()
    (root / "files/File/vacuous.yaml").unlink()
    (root / "files/File/vacuous2.yaml").unlink(missing_ok=True)
    _write_yaml(root / "files/File/emptyexpect.yaml", "description: reserved\n")
    errors = validate_tree(root)
    assert errors == [], errors
