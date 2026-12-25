"""Offline tests for the seed importer (seeds.py) and `cli.py seeds`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from reemote_testing.live import classify_tier, import_seeds
from reemote_testing.live.cli import main
from reemote_testing.live.schema import (
    SYSTEM_WIDE_OPERATIONS,
    SchemaError,
    validate_scenario,
)


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _write_yaml(path: Path, data) -> None:
    _write(path, yaml.safe_dump(data, sort_keys=False))


def _synthetic_corpus(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "fixtures" / "modules"
    manifest = {
        "facts": {
            "files.File": {"status": "disabled", "reason": "pending-triage"},
            "files.FileContents": {"status": "disabled", "reason": "pending-triage"},
            "apk.ApkPackages": {"status": "alias", "target": "apk.ApkInstalledPackages"},
        },
        "operations": {
            "files.file": {"status": "enabled"},
            "files.put": {"status": "enabled"},
            "apk.packages": {
                "status": "enabled",
                "family": "Alpine",
                "allowed_dropped_kwargs": ["update", "upgrade"],
            },
            "apt.packages": {"status": "disabled", "reason": "pending-triage"},
            "files.directory": {"status": "enabled"},
        },
    }
    manifest_path = tmp_path / "fixtures" / "manifest.json"
    _write(manifest_path, json.dumps(manifest, indent=2))

    # Op case with pyinfra globals, dropped kwargs, canned stubs, local_files, noop_description.
    _write_yaml(
        root / "files/file/add_with_globals.yaml",
        {
            "args": ["testfile"],
            "kwargs": {
                "mode": "0644",
                "_sudo": True,
                "_su": True,
                "_doas": False,
                "_env": {"FOO": 123, "BAR": "baz"},
                "bogus_kwarg": "nope",
            },
            "facts": {"files.File": None},
            "commands": ["touch testfile"],
            "reason": "create",
            "noop_description": "already exists",
            "require_platform": ["Darwin", "Linux"],
            "local_files": {"src.txt": "hello"},
        },
    )
    # JSON with trailing comma (valid YAML flow mapping).
    _write(
        root / "files/put/upload.json",
        '{"args": [], "kwargs": {"src": "io:hi", "dest": "/tmp/x", }, '
        '"facts": {}, "commands": [], }\n',
    )
    # Case-level family and case-level allowed_dropped_kwargs.
    _write_yaml(
        root / "apk/packages/add_curl.yaml",
        {
            "kwargs": {"packages": ["curl"], "update": True, "upgrade": False},
            "family": "Alpine",
            "allowed_dropped_kwargs": ["extra_local"],
            "facts": {"apk.ApkInstalledPackages": []},
            "commands": ["apk add curl"],
        },
    )
    # extra_local lives in kwargs of a second case so allowed_dropped_kwargs removes it.
    _write_yaml(
        root / "apk/packages/drop_extra.yaml",
        {
            "kwargs": {"packages": ["curl"], "extra_local": 1, "update": True},
            "family": "Alpine",
            "allowed_dropped_kwargs": ["extra_local"],
        },
    )
    # Fact cases (disabled offline entries).
    _write_yaml(
        root / "files/File/present.json.yaml",
        {"arg": "/home/pyinfra/file.txt", "command": "stat ...", "output": "row", "fact": {"mode": 644}},
    )
    _write_yaml(
        root / "files/FileContents/map_arg.yaml",
        {"arg": {"path": "/etc/hostname"}, "fact": "ubuntu"},
    )
    # Alias case dir uses original alias attr name on disk.
    _write_yaml(
        root / "apk/ApkPackages/installed_list.yaml",
        {"command": "apk list --installed", "output": "foo-1.0-r0 x86_64 {foo} (MIT) [installed]", "fact": []},
    )
    # Directory op (not in isolated whitelist) -> system-wide.
    _write_yaml(
        root / "files/directory/create.yaml",
        {"args": ["/tmp/somedir"], "kwargs": {"mode": "0755"}, "family": "Debian"},
    )
    return root, manifest_path


def test_tier_classification_conservative_and_schema_consistent():
    assert classify_tier("facts", "apt.AptPackages") == "isolated"
    assert classify_tier("facts", "files.File") == "isolated"
    assert classify_tier("operations", "files.file") == "isolated"
    assert classify_tier("operations", "files.put") == "isolated"
    assert classify_tier("operations", "files.directory") == "system-wide"
    assert classify_tier("operations", "crontab.crontab") == "system-wide"
    assert classify_tier("operations", "unknown_module.whatever") == "system-wide"
    for sw_key in SYSTEM_WIDE_OPERATIONS:
        assert classify_tier("operations", sw_key) == "system-wide", sw_key
    with pytest.raises(ValueError):
        classify_tier("other", "files.file")


def test_import_seeds_transforms_and_staging_guarantees(tmp_path):
    root, manifest_path = _synthetic_corpus(tmp_path)
    before_outside = {
        p.relative_to(tmp_path): p.read_bytes()
        for p in tmp_path.rglob("*")
        if p.is_file()
    }
    out = tmp_path / "staging" / "seeds"
    report = import_seeds(
        root,
        manifest_path,
        out=out,
        include_disabled=True,
        limit=1,
    )

    # Writes only inside out.
    after_outside = {
        p.relative_to(tmp_path): p.read_bytes()
        for p in tmp_path.rglob("*")
        if p.is_file() and not p.is_relative_to(out)
    }
    assert after_outside == before_outside

    records = {(r["offline_key"], r["case_name"]): r for r in report["results"]}
    # Disabled entries skipped without include_disabled, present with it; limit=1 per leaf.
    assert ("files.File", "present.json") in records
    assert ("apk.packages", "add_curl") in records
    assert ("apk.packages", "drop_extra") not in records  # limit=1 per leaf, sorted by name
    assert ("files.put", "upload") in records

    # 1. Hoisting, allowed_dropped_kwargs, unknown kwargs dropped, offline fields dropped.
    rec = records[("files.file", "add_with_globals")]
    assert rec["hoisted_globals"] == ["sudo", "su", "doas", "env"]
    assert "bogus_kwarg" in rec["unknown_kwargs_dropped"]
    assert rec["local_files_flagged"] is True
    assert set(rec["dropped_fact_stubs"]) == {"files.File"}
    assert rec["schema_warnings"] == []

    staged_path = Path(rec["staged_file"])
    assert staged_path.is_relative_to(out)
    text = staged_path.read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    assert data["sudo"] is True and data["su"] is True and data["doas"] is False
    assert data["env"] == {"FOO": "123", "BAR": "baz"}
    assert data["kwargs"] == {"mode": "0644"}
    assert data["args"] == ["testfile"]
    assert "expect" not in data and "expect_exception" not in data
    for banned in ("facts", "commands", "output", "local_files", "noop_description", "require_platform"):
        assert banned not in data
    assert "seeded_from" in data and data["seeded_from"].endswith("add_with_globals.yaml")
    assert data["tier"] == "isolated"
    assert "# REVIEW:" in text and "# TODO(live)" in text and "local_files" in text

    # Every staged skeleton fails live anti-vacuity validation.
    for r in report["results"]:
        raw = yaml.safe_load(Path(r["staged_file"]).read_text(encoding="utf-8"))
        assert "expect" not in raw and "expect_exception" not in raw
        with pytest.raises(SchemaError):
            validate_scenario(
                raw,
                r["kind"],
                key=r["resolved_key"],
                label=f"staged {r['staged_case_name']}",
            )

    # 2. Entry-level allowed_dropped_kwargs removes update/upgrade from skeleton kwargs.
    apk_rec = records[("apk.packages", "add_curl")]
    apk_data = yaml.safe_load(Path(apk_rec["staged_file"]).read_text(encoding="utf-8"))
    assert apk_data["kwargs"] == {"packages": ["curl"]}
    assert apk_data["families"] == ["Alpine"]
    assert apk_data["tier"] == "system-wide"
    assert apk_rec["dropped_kwargs"] == ["update", "upgrade"]
    assert apk_rec["schema_warnings"] == []
    assert "allowed_dropped_kwargs" in Path(apk_rec["staged_file"]).read_text(encoding="utf-8")

    # 3. Fact arg verbatim (mapping form and scalar form), read-only facts isolated tier.
    fc_rec = records[("files.FileContents", "map_arg")]
    fc_data = yaml.safe_load(Path(fc_rec["staged_file"]).read_text(encoding="utf-8"))
    assert fc_data["arg"] == {"path": "/etc/hostname"}
    assert fc_data["tier"] == "isolated"
    assert fc_rec["schema_warnings"] == []

    # 4. Non-live family not mapped to families and flagged in notes.
    dir_rec = records[("files.directory", "create")]
    dir_data = yaml.safe_load(Path(dir_rec["staged_file"]).read_text(encoding="utf-8"))
    assert "families" not in dir_data
    assert dir_data["tier"] == "system-wide"
    assert "Debian" in dir_data["notes"]


def test_import_seeds_default_status_filter_and_alias_resolution(tmp_path):
    root, manifest_path = _synthetic_corpus(tmp_path)
    out = tmp_path / "staging-default"
    report = import_seeds(root, manifest_path, out=out)

    offline_keys = {r["offline_key"] for r in report["results"]}
    assert "files.File" not in offline_keys  # disabled not borrowed by default
    assert "apt.packages" not in offline_keys
    assert "files.file" in offline_keys

    alias_records = [r for r in report["results"] if r["offline_key"] == "apk.ApkPackages"]
    assert len(alias_records) == 1
    ar = alias_records[0]
    assert ar["resolved_key"] == "apk.ApkInstalledPackages"
    assert Path(ar["staged_file"]).is_relative_to(out / "apk" / "ApkInstalledPackages")
    assert ar["schema_warnings"] == []
    assert "alias" in Path(ar["staged_file"]).read_text(encoding="utf-8")


def test_import_seeds_filters_idempotence_and_bad_case_reporting(tmp_path):
    root, manifest_path = _synthetic_corpus(tmp_path)
    out = tmp_path / "staging-filters"
    _write(root / "files/file/broken_root.yaml", "- not\n- a\n- mapping\n")

    report = import_seeds(
        root,
        manifest_path,
        out=out,
        modules=["files"],
        attrs=["file"],
        kind="operations",
        limit=10,
        include_disabled=True,
    )
    assert report["entries_selected"] == 1
    assert report["cases_written"] == 1
    assert len(report["errors"]) == 1
    assert "broken_root.yaml" in report["errors"][0]

    # Idempotent re-run writes same staged paths without _2 stems accumulating.
    report2 = import_seeds(
        root,
        manifest_path,
        out=out,
        modules=["files"],
        attrs=["files.file"],
        kind="operations",
        include_disabled=True,
    )
    paths1 = sorted(Path(r["staged_file"]).name for r in report["results"])
    paths2 = sorted(Path(r["staged_file"]).name for r in report2["results"])
    assert paths1 == paths2

    # Module filter non-matching -> clean 0-case report.
    empty = import_seeds(root, manifest_path, out=out, modules=["nonexistent"])
    assert empty["cases_written"] == 0
    assert empty["results"] == []


def test_import_seeds_rejects_tree_staging_and_bad_arguments(tmp_path):
    root, manifest_path = _synthetic_corpus(tmp_path)
    with pytest.raises(ValueError, match="must not be inside"):
        import_seeds(root, manifest_path, out=root / "live-staging")
    with pytest.raises(ValueError, match="must not be inside"):
        import_seeds(root, manifest_path, out=tmp_path / "fixtures" / "live-seeds")
    with pytest.raises(ValueError, match="limit"):
        import_seeds(root, manifest_path, out=tmp_path / "s1", limit=0)
    with pytest.raises(ValueError, match="limit"):
        import_seeds(root, manifest_path, out=tmp_path / "s2", limit=True)
    with pytest.raises(ValueError, match="kind"):
        import_seeds(root, manifest_path, out=tmp_path / "s3", kind="bogus")
    with pytest.raises(ValueError, match="offline fixture directory"):
        import_seeds(tmp_path / "nope", manifest_path, out=tmp_path / "s4")
    with pytest.raises(ValueError, match="manifest file not found"):
        import_seeds(root, tmp_path / "missing.json", out=tmp_path / "s5")


def test_cli_seeds_success_summary_errors_and_exit_codes(tmp_path, capsys):
    root, manifest_path = _synthetic_corpus(tmp_path)
    out = tmp_path / "cli-out"
    rc = main(
        [
            "seeds",
            "--offline-dir",
            str(root),
            "--manifest",
            str(manifest_path),
            "--module",
            "apk",
            "--attr",
            "packages",
            "--limit",
            "1",
            "--out",
            str(out),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    assert "SEED " in captured.out
    assert "hoisted=" in captured.out and "dropped_kwargs=" in captured.out
    assert "allowed_dropped_kwargs" in captured.out and "REVIEW" in captured.out
    assert (out / "import-report.json").is_file()

    # Staging into fixture tree -> configuration error exit 2.
    rc_bad_out = main(
        [
            "seeds",
            "--offline-dir",
            str(root),
            "--manifest",
            str(manifest_path),
            "--out",
            str(tmp_path / "fixtures" / "live"),
        ]
    )
    assert rc_bad_out == 2
    assert "Configuration error" in capsys.readouterr().err

    # Invalid limit -> exit 2.
    assert main(["seeds", "--offline-dir", str(root), "--limit", "0", "--out", str(out)]) == 2
    assert "Configuration error" in capsys.readouterr().err

    # Unreadable/non-mapping case file -> exit 1 with per-file error report.
    _write(root / "apk/packages/bad_root.yaml", "42\n")
    rc_partial = main(
        [
            "seeds",
            "--offline-dir",
            str(root),
            "--manifest",
            str(manifest_path),
            "--module",
            "apk",
            "--attr",
            "packages",
            "--out",
            str(out),
        ]
    )
    captured_err = capsys.readouterr().err
    assert rc_partial == 1
    assert "SEED ERROR" in captured_err
