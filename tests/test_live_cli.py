"""Offline tests for the reemote_testing.live CLI (validate and run)."""

from __future__ import annotations

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from reemote.hosts import Host

import reemote_testing.live.cli as cli_mod
from reemote_testing.live.cli import main
from reemote_testing.live.session import LiveSession
from tests._live_support import SpyHost, make_entry


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _write_yaml(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _build_tree(tmp_path: Path, *, op_expect: str = "changed: true") -> Path:
    root = tmp_path / "live"
    _write_json(
        root / "manifest.json",
        {
            "version": 1,
            "facts": {"files.File": {"status": "disabled", "reason": "not in cli smoke set"}},
            "operations": {"files.put": {"status": "enabled", "tier": "isolated"}},
        },
    )
    _write_yaml(
        root / "files/put/upload.yaml",
        f"kwargs:\n  src: \"io:cli hello\"\n  dest: \"${{RUN_DIR}}/hello.txt\"\n"
        f"expect:\n  {op_expect}\n",
    )
    return root


@pytest.fixture
def spy_session_cls(monkeypatch):
    """Patch cli.LiveSession so CLI runs use SpyHost objects (zero sockets)."""
    holders = []

    class SpyLiveSession(LiveSession):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("host_factory", lambda e: SpyHost.from_inventory(e))
            super().__init__(*args, **kwargs)
            holders.append(self)

    monkeypatch.setattr(cli_mod, "LiveSession", SpyLiveSession)
    return holders


def test_validate_exit_0_and_1_aggregates_errors_without_host_or_network(tmp_path, capsys, monkeypatch):
    root = _build_tree(tmp_path)
    (root / "files/File").mkdir(parents=True)
    bad_yaml = "tier: bogus-tier\nexpect:\n  fact: 1\n  contains: {a: 1}\n"
    _write_yaml(root / "files/File/one.yaml", bad_yaml)
    # Disabled leaf dirs on disk with files still validated by validate_tree.
    _write_yaml(root / "files/File/two.yaml", bad_yaml)

    def forbidden_from_inventory(cls, entry):
        raise AssertionError("validate must never construct Host objects")

    monkeypatch.setattr(Host, "from_inventory", classmethod(forbidden_from_inventory))
    rc_bad = main(["validate", "--data-root", str(root)])
    err = capsys.readouterr().err
    assert rc_bad == 1
    assert "Live validation failed" in err

    # Valid tree validates to 0.
    root2 = _build_tree(tmp_path / "okcase")
    assert main(["validate", "--data-root", str(root2)]) == 0


def test_module_entrypoint_validate_subprocess(tmp_path):
    root = _build_tree(tmp_path)
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, "-m", "reemote_testing.live", "validate", "--data-root", str(root)],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr

    (root / "files/put/broken.yaml").write_text("tier: destructive\n", encoding="utf-8")
    proc2 = subprocess.run(
        [sys.executable, "-m", "reemote_testing.live", "validate", "--data-root", str(root)],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc2.returncode == 1


def test_run_requires_inventory_argparse_exit_2():
    with pytest.raises(SystemExit) as exc_info:
        main(["run"])
    assert exc_info.value.code == 2


def test_run_config_errors_exit_2(tmp_path, capsys):
    root = _build_tree(tmp_path)
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{nope", encoding="utf-8")
    assert main(["run", "-i", str(bad_json), "--data-root", str(root)]) == 2

    docker_inv = tmp_path / "docker.json"
    _write_json(docker_inv, [make_entry("d1", connector="docker")])
    assert main(["run", "-i", str(docker_inv), "--data-root", str(root)]) == 2
    assert "connector" in capsys.readouterr().err

    bad_fam = tmp_path / "badfam.json"
    _write_json(bad_fam, [make_entry("s1", family="Plan9")])
    assert main(["run", "-i", str(bad_fam), "--data-root", str(root)]) == 2

    # Invalid family filter value rejected by argparse choices -> exit 2.
    inv_ok = tmp_path / "ok.json"
    _write_json(inv_ok, [])
    with pytest.raises(SystemExit) as exc_info:
        main(["run", "-i", str(inv_ok), "--data-root", str(root), "--family", "Plan9"])
    assert exc_info.value.code == 2

    # Missing manifest -> config error exit 2.
    assert main(["run", "-i", str(inv_ok), "--data-root", str(tmp_path / "no-tree")]) == 2
    assert "Configuration error" in capsys.readouterr().err


def test_run_system_wide_without_flag_exits_2_before_touching_hosts(tmp_path, spy_session_cls, capsys):
    root = tmp_path / "sw-live"
    _write_json(
        root / "manifest.json",
        {
            "version": 1,
            "facts": {},
            "operations": {"apt.packages": {"status": "enabled", "tier": "system-wide"}},
        },
    )
    _write_yaml(
        root / "apt/packages/install.yaml",
        'kwargs:\n  packages: ["curl"]\nexpect:\n  changed: true\n',
    )
    inv = tmp_path / "inv.json"
    _write_json(inv, [make_entry("u1", "Ubuntu")])
    rc = main(["run", "-i", str(inv), "--data-root", str(root)])
    err = capsys.readouterr().err
    assert rc == 2
    assert "apt.packages" in err and "--allow-system-wide" in err
    # Rejected during pre-validation before any LiveSession or Host was constructed.
    assert spy_session_cls == []


def test_run_empty_inventory_and_zero_matching_hosts_and_zero_scenarios(tmp_path, spy_session_cls, capsys):
    root = _build_tree(tmp_path)
    empty_inv = tmp_path / "empty.json"
    _write_json(empty_inv, [])
    report_json = tmp_path / "report.json"

    assert main(["run", "-i", str(empty_inv), "--data-root", str(root), "--report-json", str(report_json)]) == 0
    out = capsys.readouterr().out
    assert "0 hosts in inventory; 0 scenarios executed" in out
    data = json.loads(report_json.read_text(encoding="utf-8"))
    assert data["counters"]["executed_pairs"] == 0

    # --require-executed turns empty execution into exit 1.
    assert main(["run", "-i", str(empty_inv), "--data-root", str(root), "--require-executed"]) == 1

    nonempty_inv = tmp_path / "nonempty.json"
    _write_json(nonempty_inv, [make_entry("u1", "Ubuntu")])
    assert main(["run", "-i", str(nonempty_inv), "--data-root", str(root), "--host", "other-*"]) == 0
    assert "0 selected hosts matched filters; 0 scenarios executed" in capsys.readouterr().out

    assert main(["run", "-i", str(nonempty_inv), "--data-root", str(root), "-k", "no-such-case"]) == 0
    out_zero = capsys.readouterr().out
    assert "scenarios_selected: 0" in out_zero
    assert main(
        ["run", "-i", str(nonempty_inv), "--data-root", str(root), "-k", "no-such-case", "--require-executed"]
    ) == 1


def test_run_happy_path_reports_and_junit_and_failure_exit_1(tmp_path, spy_session_cls, capsys, monkeypatch):
    root = _build_tree(tmp_path)
    inv = tmp_path / "inv.json"
    pw = "CliPasswordSecret77"
    _write_json(inv, [make_entry("u1", "Ubuntu", password=pw), make_entry("u2", "Ubuntu")])
    report_json = tmp_path / "out" / "report.json"
    junit_xml = tmp_path / "out" / "junit.xml"

    rc = main(
        [
            "run",
            "-i",
            str(inv),
            "--data-root",
            str(root),
            "--report-json",
            str(report_json),
            "--junitxml",
            str(junit_xml),
        ]
    )
    assert rc == 0, capsys.readouterr().err
    out = capsys.readouterr().out
    assert "Live counters:" in out
    payload = json.loads(report_json.read_text(encoding="utf-8"))
    assert payload["counters"]["executed_pairs"] == 2
    assert payload["counters"]["passed_pairs"] == 2
    assert payload["counters"]["failed_pairs"] == 0
    assert payload["counters"]["quarantined_hosts"] == 0
    root_el = ET.parse(junit_xml).getroot()
    assert root_el.tag == "testsuite"
    assert len(root_el.findall("testcase")) == 2

    # Disabled manifest entry runs as skipped reports without failing exit 0.
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    manifest["operations"]["files.put"]["status"] = "disabled"
    manifest["operations"]["files.put"]["reason"] = "paused"
    _write_json(root / "manifest.json", manifest)
    assert main(["run", "-i", str(inv), "--data-root", str(root)]) == 0
    assert '"disabled_skips": 2' in capsys.readouterr().out

    # Failing scenario exits 1 and report/junit contain no secrets.
    _write_json(
        root / "manifest.json",
        {
            "version": 1,
            "facts": {},
            "operations": {"files.put": {"status": "enabled", "tier": "isolated"}},
        },
    )
    orig_run_shell = SpyHost.run_shell
    _write_yaml(
        root / "files/put/upload.yaml",
        "kwargs:\n  src: \"io:x\"\n  dest: \"${RUN_DIR}/hello.txt\"\n"
        f"expect:\n  shell:\n    - cmd: \"oracle-{pw}\"\n      exit_status: 9\n",
    )

    async def leaky_oracle_run_shell(self, shell, *, check=False):
        if shell.startswith("oracle-"):
            from types import SimpleNamespace

            from reemote.hosts import CommandError

            result = SimpleNamespace(exit_status=9, stdout="", stderr=f"secret stderr {pw}")
            if check:
                raise CommandError(self.name, shell, 9, result.stderr)
            return result.stdout
        return await orig_run_shell(self, shell, check=check)

    monkeypatch.setattr(SpyHost, "run_shell", leaky_oracle_run_shell)
    rc_fail = main(
        [
            "run",
            "-i",
            str(inv),
            "--data-root",
            str(root),
            "--report-json",
            str(report_json),
            "--junitxml",
            str(junit_xml),
        ]
    )
    assert rc_fail == 1
    report_text = report_json.read_text(encoding="utf-8")
    junit_text = junit_xml.read_text(encoding="utf-8")
    assert pw not in report_text and pw not in junit_text
    fail_data = json.loads(report_text)
    assert fail_data["counters"]["failed_pairs"] == 2
