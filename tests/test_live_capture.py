"""Offline tests for Approach D live capture, differential replay, and promotion."""

from __future__ import annotations

import asyncio
import base64
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from reemote.hosts import Host

import reemote_testing.live.cli as cli_mod
from reemote_testing import util
from reemote_testing.facts import make_fact_tests
from reemote_testing.live import (
    CaptureRefusedError,
    LiveSession,
    RecordingFactCache,
    RecordingHost,
    guard_capture_root,
    process_pending_candidates,
    promote_candidate,
    recording_window,
    replay_candidate_snapshot,
)
from reemote_testing.live.capture import (
    assert_no_key_material,
    build_fact_candidate,
    build_operation_candidate,
    build_shell_results,
)
from reemote_testing.operations import make_operation_tests

STAT_TEMPLATE = (
    "user=root group=root mode=-rw-r--r-- atime=1700000000 mtime=1700000000 "
    "ctime=1700000000 size=5 {quoted}\n"
)
OS_RELEASE = 'NAME="Ubuntu"\nID=ubuntu\nID_LIKE=debian\n'
PASSWORD = "Sup3rSecretPw!"
PASSPHRASE = "KeyPass99#"
SUDO_PASSWORD = "SudoPass777#"
REEMOTE_ROOT = Path("/home/kim/reemote")
REEMOTE_TESTING_ROOT = Path("/home/kim/reemote-testing")


class FakeFileWorld:
    """Controller-side mutable file state served through Host._run_shell."""

    def __init__(self):
        self.exists = True
        self.fail_matching: list[str] = []
        self.fail_stderr = ""
        self.shells: list[str] = []

    def __call__(self, shell: str) -> SimpleNamespace:
        self.shells.append(shell)
        if shell == "cat /etc/os-release":
            return SimpleNamespace(exit_status=0, stdout=OS_RELEASE, stderr="")
        if shell.startswith("command -v "):
            return SimpleNamespace(
                exit_status=0, stdout=f"/usr/bin/{shell.split()[-1]}\n", stderr=""
            )
        if "stat -c" in shell:
            m = re.search(r"ls -ld (.+) \)$", shell)
            quoted = m.group(1) if m else "'/tmp/x'"
            out = STAT_TEMPLATE.format(quoted=quoted) if self.exists else ""
            return SimpleNamespace(exit_status=0, stdout=out, stderr="")
        if "#reemote-path-hidden" in shell:
            return SimpleNamespace(exit_status=0, stdout="", stderr="")
        if any(needle in shell for needle in self.fail_matching):
            return SimpleNamespace(exit_status=1, stdout="", stderr=self.fail_stderr)
        if re.search(r"(^|\s|/)touch(\s|$)", shell):
            self.exists = True
            return SimpleNamespace(exit_status=0, stdout="", stderr="")
        if re.search(r"(^|\s|/)rm(\s|$)", shell):
            self.exists = False
            return SimpleNamespace(exit_status=0, stdout="", stderr="")
        return SimpleNamespace(exit_status=0, stdout="", stderr="")


@pytest.fixture
def fake_world(monkeypatch) -> FakeFileWorld:
    world = FakeFileWorld()

    async def fake_transport(self, shell: str) -> SimpleNamespace:
        return world(shell)

    monkeypatch.setattr(Host, "_run_shell", fake_transport)
    return world


def _make_session(entries, capture_root: Path, **kwargs) -> LiveSession:
    kwargs.setdefault("capture_enabled", True)
    kwargs.setdefault("harvest_enabled", True)
    kwargs.setdefault("capture_dir", capture_root)
    return LiveSession(entries=entries, **kwargs)


def _fact_scenario(path: str = "${RUN_DIR}/probe.txt") -> dict[str, Any]:
    return {
        "tier": "isolated",
        "families": ["Ubuntu"],
        "arg": [path],
        "expect": {"contains": {"user": "root", "size": 5}},
    }


def _op_scenario(*, sudo: bool = False) -> dict[str, Any]:
    return {
        "tier": "isolated",
        "families": ["Ubuntu"],
        "sudo": sudo,
        "kwargs": {
            "path": "${RUN_DIR}/managed.txt",
            "mode": 644,
            "create_remote_dir": False,
        },
        "expect": {"changed": True},
    }


# ---------------------------------------------------------------------------
# RecordingHost and RecordingFactCache
# ---------------------------------------------------------------------------


def test_recording_host_captures_exact_shell_and_elevated_command(fake_world):
    async def run():
        host = RecordingHost(
            name="h1",
            family="Ubuntu",
            connection={"address": "127.0.0.1", "username": "tester"},
            privilege={"sudo_user": "root"},
        )
        assert host.recording_active is False
        await host.run_shell("echo outside")
        assert host.records == []
        assert host.diagnostic_records[-1]["shell"] == "echo outside"

        with recording_window(host, True):
            assert host.recording_active is True
            await host.run_shell("echo inside")
            await host.run_shell_privileged("whoami", sudo=True)
        assert host.recording_active is False

        shells = [r["shell"] for r in host.records]
        assert shells[0] == "echo inside"
        assert shells[1] != "whoami"
        assert "sudo" in shells[1] and "whoami" in shells[1]
        assert "echo outside" not in " ".join(shells)
        assert any("echo outside" in r["shell"] for r in host.diagnostic_records)
        assert not hasattr(host, "execute_command")
        assert not hasattr(host, "file_stats")
        assert "file_stats" not in RecordingHost.__dataclass_fields__

        with pytest.raises(RuntimeError), recording_window(host, True):
            raise RuntimeError("boom")
        assert host.recording_active is False

    asyncio.run(run())


def test_live_session_default_host_factory_is_recording_host(fake_world):
    entries = [{"host": "h1", "family": "Ubuntu", "connection": {"address": "127.0.0.1"}}]
    session = LiveSession(entries=entries, capture_dir=None)
    assert len(session.selected_hosts) == 1
    assert isinstance(session.selected_hosts[0], RecordingHost)
    assert session.capture_root.parts[-2:] == ("live-captures", session.run_id)


class _KeyedFact:
    @classmethod
    async def process(cls, host: Host, key: str = "a", extra: int = 1) -> dict[str, Any]:
        return {"key": key, "extra": extra}


class _BareFact:
    @classmethod
    async def process(cls, host: Host) -> str:
        return "bare-value"


def test_recording_fact_cache_keys_work_in_fixture_fact_cache(fake_world):
    async def run():
        host = RecordingHost(name="h1", family="Ubuntu", connection={"address": "127.0.0.1"})
        cache = RecordingFactCache(host)
        v1 = await cache.get(_KeyedFact, "alpha")
        v1_again = await cache.get(_KeyedFact, "alpha")
        v2 = await cache.get(_KeyedFact, key="beta", extra=2)
        await cache.get(_BareFact)
        assert v1 == v1_again and v1 != v2

        fixture_facts = cache.fixture_facts()
        for fact_cls, args, kw in (
            (_KeyedFact, ("alpha",), {}),
            (_KeyedFact, (), {"key": "beta", "extra": 2}),
            (_BareFact, (), {}),
        ):
            fcache = util.FixtureFactCache(host, facts=fixture_facts)
            expected = await cache.get(fact_cls, *args, **kw)
            got = await fcache.get(fact_cls, *args, **kw)
            assert got == expected
        fname = util.fact_name_for(_KeyedFact)
        assert fname in fixture_facts and isinstance(fixture_facts[fname], dict)
        ks = util.fact_kwargs_str(_KeyedFact, ("alpha",), {})
        assert util.fact_composite_key(fname, ks) in fixture_facts

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Candidate building and differential replay
# ---------------------------------------------------------------------------


def test_replay_conflict_rejects_repeated_shell_with_differing_outputs():
    records = [
        {"shell": "probe", "exit_status": 0, "stdout": "one", "stderr": ""},
        {"shell": "probe", "exit_status": 0, "stdout": "two", "stderr": ""},
    ]
    shell_results, conflicts = build_shell_results(records)
    assert shell_results == {"probe": {"exit_status": 0, "stdout": "one", "stderr": ""}}
    assert len(conflicts) == 1 and conflicts[0]["shell"] == "probe"

    cand, reason = build_operation_candidate(
        scenario={"kwargs": {}},
        ctx_vars={},
        p1=SimpleNamespace(normalized=[], reason="", transfers=[]),
        cache=None,
        records=records,
        replacements={},
        provenance={},
    )
    assert cand is None and reason["reason"] == "replay_conflict"

    class _DummyFact:
        @classmethod
        def command(cls, path: str) -> str:
            return "probe"

        @classmethod
        async def process(cls, host, path):
            return {}

    fcand, freason = build_fact_candidate(
        fact_cls=_DummyFact,
        scenario={"arg": ["/x"]},
        actual={},
        records=records,
        replacements={},
        provenance={},
    )
    assert fcand is None and freason["reason"] == "replay_conflict"


def _isolated_fixture_repo(tmp_path: Path, name: str) -> tuple[Path, Path]:
    repo_root = tmp_path / name
    dst_fixtures = repo_root / "tests" / "fixtures"
    dst_fixtures.mkdir(parents=True)
    fixtures_src = REEMOTE_ROOT / "tests" / "fixtures"
    shutil.copytree(
        fixtures_src / "modules",
        dst_fixtures / "modules",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copy2(fixtures_src / "manifest.json", dst_fixtures / "manifest.json")
    return repo_root, dst_fixtures


def test_fact_harvest_replay_tampering_and_promote(tmp_path, fake_world):
    fake_world.exists = True
    spool = tmp_path / "spool"
    entries = [{"host": "h1", "family": "Ubuntu", "connection": {"address": "127.0.0.1"}}]

    async def run_live():
        async with _make_session(entries, spool) as session:
            batch = await session.run_one("facts", "files.File", "present", _fact_scenario())
            assert batch.status == "passed", batch.reports[0].error_message
            assert isinstance(session.selected_hosts[0], RecordingHost)
            return list(session.pending_candidates)

    snapshots = asyncio.run(run_live())
    report = process_pending_candidates(snapshots, spool)
    assert report["verified_count"] == 1, report
    assert report["rejected_count"] == 0
    verified_files = list((spool / "verified").glob("*.yaml"))
    assert len(verified_files) == 1
    promotion = json.loads((spool / "verified" / "promotion.json").read_text())
    assert promotion["verified"] is True and promotion["count"] == 1
    cand_data = yaml.safe_load(verified_files[0].read_text())
    assert cand_data["capture"]["source"] == "live"
    assert cand_data["arg"][0].startswith("/tmp/reemote-fixture-live")

    # Tampered expected fact -> rejected/, never verified/.
    tampered = copy.deepcopy(snapshots[0])
    tampered["candidate"]["fact"]["size"] = 9999
    t_spool = tmp_path / "spool-tampered-fact"
    t_report = process_pending_candidates([tampered], t_spool)
    assert t_report["verified_count"] == 0 and t_report["rejected_count"] == 1
    assert list((t_spool / "rejected").glob("*.diagnostic.json"))
    assert not list((t_spool / "verified").glob("*.yaml"))
    t_promo = json.loads((t_spool / "verified" / "promotion.json").read_text())
    assert t_promo["verified"] is True and t_promo["count"] == 0

    # Tampered command string -> rejected by real offline factory command assertion.
    tampered_cmd = copy.deepcopy(snapshots[0])
    tampered_cmd["candidate"]["command"] = "false-command"
    c_report = process_pending_candidates([tampered_cmd], tmp_path / "spool-tampered-cmd")
    assert c_report["verified_count"] == 0 and c_report["rejected_count"] == 1

    # Differential-only mismatch: candidate valid YAML but live_fact disagrees.
    diff_bad = copy.deepcopy(snapshots[0])
    diff_bad["live_fact"] = {"different": True}
    d_report = process_pending_candidates([diff_bad], tmp_path / "spool-diff")
    assert d_report["verified_count"] == 0 and d_report["rejected_count"] == 1

    # promote_candidate into isolated tree -> passes real offline factory.
    repo_root, dst_fixtures = _isolated_fixture_repo(tmp_path, "fact-repo")
    promoted = promote_candidate(verified_files[0], key="files.File", repo_root=repo_root)
    assert promoted.is_file()
    pdata = yaml.safe_load(promoted.read_text())
    assert "capture" not in pdata
    manifest = json.loads((dst_fixtures / "manifest.json").read_text())
    assert manifest["facts"]["files.File"]["status"] == "enabled"

    tc_cls = make_fact_tests("reemote.modules", "files.File", promoted.parent, family="Ubuntu")
    matched = [m for m in dir(tc_cls) if m.startswith("test_") and promoted.stem in m]
    assert matched
    for method in matched:
        res = unittest.TestResult()
        tc_cls(method).run(res)
        assert res.wasSuccessful(), res.failures or res.errors

    # Refuse overwriting an existing promoted target unless overwrite=True.
    with pytest.raises(FileExistsError):
        promote_candidate(verified_files[0], key="files.File", repo_root=repo_root)


def test_operation_harvest_replay_tampering_and_promote(tmp_path, fake_world):
    fake_world.exists = False
    spool = tmp_path / "op-spool"
    entries = [{"host": "h1", "family": "Ubuntu", "connection": {"address": "127.0.0.1"}}]

    async def run_op():
        async with _make_session(entries, spool) as session:
            batch = await session.run_one(
                "operations", "files.file", "create", _op_scenario(sudo=True)
            )
            assert batch.status == "passed", batch.reports[0].error_message
            rep = batch.reports[0]
            assert rep.pass2["changed"] is False
            assert session.selected_hosts[0].recording_active is False
            assert session.pending_candidates, session.capture_errors
            return list(session.pending_candidates)

    snapshots = asyncio.run(run_op())
    cand = snapshots[0]["candidate"]
    assert cand["elevated"] is True
    assert cand["kwargs"].get("_sudo") is True
    assert "${RUN_DIR}" not in json.dumps(cand)

    report = process_pending_candidates(snapshots, spool)
    assert report["verified_count"] == 1 and report["rejected_count"] == 0, report
    verified_path = spool / "verified" / report["verified"][0]

    repo_root, _ = _isolated_fixture_repo(tmp_path, "op-repo")
    promoted = promote_candidate(verified_path, key="files.file", repo_root=repo_root)
    pdata = yaml.safe_load(promoted.read_text())
    assert "capture" not in pdata

    tc_cls = make_operation_tests(
        "reemote.modules",
        "files.file",
        promoted.parent,
        family="Ubuntu",
        elevated=True,
        time=pdata.get("time"),
    )
    matched = [m for m in dir(tc_cls) if m.startswith("test_") and promoted.stem in m]
    assert matched
    for method in matched:
        res = unittest.TestResult()
        tc_cls(method).run(res)
        assert res.wasSuccessful(), res.failures or res.errors

    # Tampered commands never reach verified/.
    bad = copy.deepcopy(snapshots)
    bad[0]["candidate"]["commands"] = ["echo totally-different"]
    bad_report = process_pending_candidates(bad, tmp_path / "op-bad-cmd")
    assert bad_report["verified_count"] == 0 and bad_report["rejected_count"] == 1
    assert not list((tmp_path / "op-bad-cmd" / "verified").glob("*.yaml"))

    # Differential live_pass1 mismatch rejected even if offline factory would pass.
    bad_live = copy.deepcopy(snapshots)
    bad_live[0]["live_pass1"]["reason"] = "mismatched live reason"
    live_report = process_pending_candidates(bad_live, tmp_path / "op-bad-live")
    assert live_report["verified_count"] == 0 and live_report["rejected_count"] == 1


def test_replay_refuses_running_event_loop_and_allows_worker_thread(tmp_path, fake_world):
    fake_world.exists = True
    entries = [{"host": "h1", "family": "Ubuntu", "connection": {"address": "127.0.0.1"}}]

    async def run_and_try_inline():
        async with _make_session(entries, tmp_path / "spool") as session:
            batch = await session.run_one("facts", "files.File", "loop", _fact_scenario())
            assert batch.status == "passed"
            snap = list(session.pending_candidates)
        with pytest.raises(RuntimeError, match="event loop"):
            replay_candidate_snapshot(snap[0])
        with pytest.raises(RuntimeError, match="event loop"):
            process_pending_candidates(snap, tmp_path / "spool2")
        return await asyncio.to_thread(
            process_pending_candidates, snap, tmp_path / "spool-thread"
        )

    out = asyncio.run(run_and_try_inline())
    assert out["verified_count"] == 1


# ---------------------------------------------------------------------------
# Secret redaction, private-key refusal, diagnostic bundles
# ---------------------------------------------------------------------------


def _secret_entries() -> list[dict[str, Any]]:
    return [
        {
            "host": "secret-host",
            "family": "Ubuntu",
            "connection": {
                "address": "127.0.0.1",
                "username": "tester",
                "password": PASSWORD,
                "passphrase": PASSPHRASE,
            },
            "privilege": {"sudo_password": SUDO_PASSWORD},
        }
    ]


def test_failed_scenario_writes_redacted_diagnostic_bundle(tmp_path, fake_world):
    fake_world.fail_matching = ["secret-probe-trigger"]
    fake_world.fail_stderr = (
        f"auth failed password={PASSWORD} pass={PASSPHRASE} sudo={SUDO_PASSWORD} "
        f"b64={base64.b64encode(PASSWORD.encode()).decode()}"
    )
    spool = tmp_path / "bundles"
    entries = _secret_entries()
    scenario = {
        "tier": "isolated",
        "families": ["Ubuntu"],
        "arg": ["${RUN_DIR}/probe.txt"],
        "expect": {"shell": [{"cmd": "secret-probe-trigger", "exit_status": 0}]},
    }

    async def run():
        async with _make_session(entries, spool) as session:
            batch = await session.run_one("facts", "files.File", "failsecret", scenario)
            rep = batch.reports[0]
            assert rep.status == "failed"
            assert rep.capture_path, (session.capture_errors, session.close_errors)
            return rep, list(session.selected_hosts[0].records)

    rep, active_records = asyncio.run(run())
    path = Path(rep.capture_path)
    assert path.is_file() and path.parent.name == "failures"
    text = path.read_text()
    for secret in (PASSWORD, PASSPHRASE, SUDO_PASSWORD):
        assert secret not in text
        assert base64.b64encode(secret.encode()).decode() not in text
    assert "***REDACTED***" in text
    assert PASSWORD not in (rep.error_message or "")
    assert PASSWORD not in (rep.traceback_tail or "")
    # Recording window closed on failure so postcheck/teardown shells are not in active window.
    assert all("secret-probe-trigger" not in r["shell"] for r in active_records)


def test_private_key_material_refuses_bundle_and_candidate(tmp_path, fake_world):
    pem = (
        "-----BEGIN OPENSSH PRIVATE KEY-----\n"
        "b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQAAAAAAAAABAAAAMwAAAAtzc2gtZWQyNTUxOQAA\n"
        "ACB1234567890abcdefghijklmnopqrstuvwxyzABCDEFG\n"
        "-----END OPENSSH PRIVATE KEY-----"
    )
    entries = _secret_entries()
    entries[0]["connection"]["private_key"] = pem
    spool = tmp_path / "pem-spool"
    fake_world.fail_matching = ["secret-probe-trigger"]
    fake_world.fail_stderr = f"key blob dump:\n{pem}"
    scenario = {
        "tier": "isolated",
        "families": ["Ubuntu"],
        "arg": ["${RUN_DIR}/probe.txt"],
        "expect": {"shell": [{"cmd": "secret-probe-trigger", "exit_status": 0}]},
    }

    async def run():
        async with _make_session(entries, spool) as session:
            batch = await session.run_one("facts", "files.File", "pemcase", scenario)
            rep = batch.reports[0]
            session.pending_candidates.append(
                {
                    "kind": "facts",
                    "key": "files.File",
                    "scenario_id": "pem-cand",
                    "case_name": "pemcase",
                    "case_slug": "pemcase",
                    "family": "Ubuntu",
                    "host_name": "secret-host",
                    "candidate": {"command": "cat key", "output": pem, "fact": None},
                    "live_fact": None,
                    "pre_reject": None,
                }
            )
            return rep, session.close_errors, list(session.secrets)

    rep, close_errors, secrets_list = asyncio.run(run())
    assert pem in secrets_list  # collect_secrets captures inline private keys
    assert rep.capture_path is None, "bundle with raw private key material must be refused"
    assert any("refused" in msg for msg in close_errors)

    cand_report = process_pending_candidates(
        [
            {
                "kind": "facts",
                "key": "files.File",
                "scenario_id": "pem-cand",
                "case_name": "pemcase",
                "case_slug": "pemcase",
                "family": "Ubuntu",
                "host_name": "secret-host",
                "candidate": {"command": "cat key", "output": pem, "fact": None},
                "live_fact": None,
                "pre_reject": None,
            }
        ],
        spool / "cand-spool",
        secrets=set(secrets_list),
    )
    assert cand_report["verified_count"] == 0 and cand_report["refused_count"] == 1
    assert not list((spool / "cand-spool" / "rejected").glob("*.json"))
    for f in spool.rglob("*.json"):
        assert "b3BlbnNzaC1rZXktdjEA" not in f.read_text()

    with pytest.raises(CaptureRefusedError):
        assert_no_key_material({"blob": pem}, set())


def test_guard_capture_root_refuses_tests_tree(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="tests"):
        guard_capture_root(tmp_path / "tests" / "fixtures" / "modules" / "capture")
    with pytest.raises(ValueError):
        guard_capture_root("tests/fixtures")
    ok = guard_capture_root(tmp_path / ".cache" / "live-captures")
    assert ok.is_absolute()


# ---------------------------------------------------------------------------
# CLI: harvest subcommand, filters, exit codes, promotion workflow
# ---------------------------------------------------------------------------


def _build_live_tree(root: Path, *, fail_case: bool = False) -> Path:
    (root / "files" / "File").mkdir(parents=True)
    expect = "{user: nobody, size: 999}" if fail_case else "{user: root, size: 5}"
    kind_word = "contains"
    (root / "files" / "File" / "present.yaml").write_text(
        "tier: isolated\n"
        "families: [Ubuntu]\n"
        "arg: ['${RUN_DIR}/probe.txt']\n"
        f"expect: {{{kind_word}: {expect}}}\n",
        encoding="utf-8",
    )
    (root / "manifest.json").write_text(
        json.dumps({"version": 1, "facts": {"files.File": {"status": "enabled"}}, "operations": {}}),
        encoding="utf-8",
    )
    return root


def _write_inventory(tmp_path: Path) -> Path:
    entries = [
        {"host": "h1", "family": "Ubuntu", "connection": {"address": "127.0.0.1", "username": "t"}}
    ]
    p = tmp_path / "inventory.json"
    p.write_text(json.dumps(entries), encoding="utf-8")
    return p


def test_cli_harvest_requires_inventory_and_exit_codes(tmp_path, fake_world, monkeypatch, capsys):
    with pytest.raises(SystemExit) as excinfo:
        cli_mod.main(["harvest"])
    assert excinfo.value.code == 2
    with pytest.raises(SystemExit) as exc2:
        cli_mod.main(["run"])
    assert exc2.value.code == 2

    root = _build_live_tree(tmp_path / "tree-ok")
    inv = _write_inventory(tmp_path)
    spool = tmp_path / "cli-harvest-spool"
    rc = cli_mod.main(
        [
            "harvest",
            "-i",
            str(inv),
            "--data-root",
            str(root),
            "--module",
            "files",
            "--attr",
            "File",
            "--capture-dir",
            str(spool),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "Harvest spool:" in out and "verified: 1" in out
    assert (spool / "verified" / "promotion.json").is_file()
    assert len(list((spool / "verified").glob("*.yaml"))) == 1

    assert (
        cli_mod.main(
            [
                "harvest",
                "-i",
                str(inv),
                "--data-root",
                str(root),
                "--attr",
                "FileContents",
                "--capture-dir",
                str(tmp_path / "noop-spool"),
            ]
        )
        == 0
    )
    noop_out = capsys.readouterr().out
    assert "scenarios_selected: 0" in noop_out
    assert (
        cli_mod.main(
            [
                "harvest",
                "-i",
                str(inv),
                "--data-root",
                str(root),
                "--attr",
                "FileContents",
                "--capture-dir",
                str(tmp_path / "noop-spool2"),
                "--require-executed",
            ]
        )
        == 1
    )

    bad_root = _build_live_tree(tmp_path / "tree-bad", fail_case=True)
    bad_spool = tmp_path / "fail-spool"
    assert (
        cli_mod.main(
            [
                "harvest",
                "-i",
                str(inv),
                "--data-root",
                str(bad_root),
                "--capture-dir",
                str(bad_spool),
            ]
        )
        == 1
    )
    assert list((bad_spool / "failures").glob("*.json"))

    monkeypatch.chdir(tmp_path)
    assert (
        cli_mod.main(
            [
                "harvest",
                "-i",
                str(inv),
                "--data-root",
                str(root),
                "--capture-dir",
                str(tmp_path / "tests" / "fixtures" / "cap"),
            ]
        )
        == 2
    )


def test_cli_harvest_promoted_candidate_passes_offline_pytest_loaders(tmp_path, fake_world):
    """Phase 4 exit criterion: verified harvested YAML promoted -> offline pytest green."""
    fake_world.exists = True
    root = _build_live_tree(tmp_path / "tree-for-promote")
    inv = _write_inventory(tmp_path)
    spool = tmp_path / "promote-harvest-spool"
    assert (
        cli_mod.main(
            [
                "harvest",
                "-i",
                str(inv),
                "--data-root",
                str(root),
                "--module",
                "files",
                "--attr",
                "File",
                "--capture-dir",
                str(spool),
            ]
        )
        == 0
    )
    cand_files = list((spool / "verified").glob("*.yaml"))
    assert len(cand_files) == 1

    repo_root = tmp_path / "reemote-copy"
    src_tests = REEMOTE_ROOT / "tests"
    dst_tests = repo_root / "tests"
    shutil.copytree(
        src_tests / "fixtures" / "modules",
        dst_tests / "fixtures" / "modules",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    for rel in ("__init__.py", "fixtures/__init__.py", "fixtures/manifest.json"):
        shutil.copy2(src_tests / rel, dst_tests / rel)
    shutil.copy2(
        src_tests / "fixtures" / "modules" / "test_facts.py",
        dst_tests / "fixtures" / "modules" / "test_facts.py",
    )

    promoted = promote_candidate(cand_files[0], key="files.File", repo_root=repo_root)
    assert promoted.is_file()
    full_env = dict(os.environ)
    full_env["PYTHONPATH"] = f"{REEMOTE_ROOT / 'src'}:{REEMOTE_TESTING_ROOT}"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(dst_tests / "fixtures" / "modules" / "test_facts.py"),
            "-q",
            "-k",
            "files_File and present",
            "-p",
            "no:cacheprovider",
        ],
        cwd=str(repo_root),
        env=full_env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert " passed" in proc.stdout
