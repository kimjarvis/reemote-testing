"""Offline tests for LiveSession inventory, preflight, quarantine, redaction."""

from __future__ import annotations

import asyncio
import base64
import json
import re

import pytest

from reemote_testing.live.manifest import ScenarioCase
from reemote_testing.live.runner import run_fact_scenario
from reemote_testing.live.schema import SchemaError
from reemote_testing.live.session import (
    LiveConfigError,
    LiveSession,
    collect_secrets,
    detect_os_family,
    load_inventory,
    redact,
    validate_inventory_entries,
)
from tests._live_support import OS_RELEASE, FakeConn, SpyHost, make_entry


def _spy_factory(created=None):
    def factory(entry):
        host = SpyHost.from_inventory(entry)
        host._conn = None
        if created is not None:
            created[entry["host"]] = host
        return host

    return factory


def test_inventory_validation_ssh_only_and_shapes(tmp_path):
    e1 = make_entry("web-1", "Ubuntu", tags=["web"])
    e2 = make_entry("db-1", "RedHat", connector="ssh")
    entries = validate_inventory_entries([e1, e2])
    assert [e["host"] for e in entries] == ["web-1", "db-1"]

    p = tmp_path / "inv.json"
    p.write_text(json.dumps([e1]), encoding="utf-8")
    assert load_inventory(p)[0]["host"] == "web-1"
    assert load_inventory(json.dumps({"hosts": [e1]}))[0]["host"] == "web-1"
    named = load_inventory({"hosts": {"alias-1": {"family": "Alpine", "connection": {"address": "10.0.0.2"}}}})
    assert named[0]["host"] == "alias-1"

    with pytest.raises(LiveConfigError, match="connector"):
        validate_inventory_entries([make_entry("c1", connector="docker")])
    with pytest.raises(LiveConfigError, match="connector"):
        validate_inventory_entries([make_entry("c2", connector="custom")])
    with pytest.raises(LiveConfigError, match="family"):
        validate_inventory_entries([make_entry("s1", family="Solaris")])
    with pytest.raises(LiveConfigError, match="host"):
        validate_inventory_entries([{"family": "Ubuntu", "connection": {}}])
    with pytest.raises(LiveConfigError, match="duplicate"):
        validate_inventory_entries([e1, e1])
    with pytest.raises(LiveConfigError, match="connection"):
        validate_inventory_entries([{"host": "x", "family": "Ubuntu"}])
    with pytest.raises(LiveConfigError):
        load_inventory(tmp_path / "missing.json")
    with pytest.raises(LiveConfigError, match="invalid JSON"):
        bad = tmp_path / "bad.json"
        bad.write_text("{not json", encoding="utf-8")
        load_inventory(bad)


def test_inventory_docker_connector_never_constructs_docker_host():
    # Default LiveSession materialization must not build DockerHost even if host_factory omitted.
    with pytest.raises(LiveConfigError, match="connector"):
        LiveSession(entries=[make_entry("d1", connector="docker")])


def test_selection_filters_and_run_id_and_ctx_vars():
    entries = [
        make_entry("u1", "Ubuntu", tags=["web"]),
        make_entry("u2", "Ubuntu", tags=["db"]),
        make_entry("r1", "RedHat", tags=["web"]),
    ]
    s = LiveSession(
        entries=entries,
        host_factory=_spy_factory(),
        families=["Ubuntu"],
        host_filters=["u*"],
        tags=["web"],
        run_id="lf-fixed-01",
    )
    assert [h.name for h in s.hosts] == ["u1", "u2", "r1"]
    assert [h.name for h in s.selected_hosts] == ["u1"]
    assert s.run_dir == "/tmp/reemote-live-lf-fixed-01"
    cv = s.ctx_vars("Create File!")
    assert cv == {
        "${RUN_ID}": "lf-fixed-01",
        "${RUN_DIR}": "/tmp/reemote-live-lf-fixed-01",
        "${CASE_SLUG}": "create-file",
    }

    auto = LiveSession(entries=[], run_id=None)
    assert auto.run_id.startswith("lf-")
    assert re.fullmatch(r"[A-Za-z0-9-]+", auto.run_id)
    with pytest.raises(LiveConfigError, match="run_id"):
        LiveSession(entries=[], run_id="bad id; rm -rf")
    with pytest.raises(LiveConfigError):
        LiveSession(entries=entries, families=["Solaris"])


def test_redaction_passwords_base64_and_private_keys():
    pw = "S3cr3t-Pass!"
    pem = "-----BEGIN OPENSSH PRIVATE KEY-----\nabc\n-----END OPENSSH PRIVATE KEY-----"
    entries = [
        make_entry("h1", password=pw, privilege_password="SudoSecret99"),
        make_entry("h2"),
    ]
    entries[1]["privilege"] = {"passphrase": "KeyPassPhrase7"}
    secrets = collect_secrets(entries)
    assert {pw, "SudoSecret99", "KeyPassPhrase7"} <= secrets

    b64 = base64.b64encode(pw.encode()).decode()
    text = f"failed password={pw} b64={b64} pem={pem}"
    out = redact(text, secrets)
    assert pw not in out and b64 not in out and "abc" not in out
    assert "***REDACTED***" in out

    payload = {"stderr": f"oops {pw}", "nested": [pem]}
    red = redact(payload, secrets)
    assert pw not in json.dumps(red)


def test_detect_os_family_mappings():
    assert detect_os_family(OS_RELEASE["Ubuntu"]) == "Ubuntu"
    assert detect_os_family(OS_RELEASE["RedHat"]) == "RedHat"
    assert detect_os_family(OS_RELEASE["Alpine"]) == "Alpine"
    assert detect_os_family("ID=debian\n") == "Ubuntu"
    assert detect_os_family("ID=fedora\n") == "RedHat"
    assert detect_os_family("ID=unknownos\n") is None


def test_preflight_family_mismatch_and_privilege_failure_quarantine():
    async def main():
        created = {}
        entries = [
            make_entry("wrongfam", "Ubuntu"),
            make_entry("badpriv", "Ubuntu"),
            make_entry("good", "Ubuntu"),
        ]
        session = LiveSession(
            entries=entries, host_factory=_spy_factory(created), run_id="lf-pf-1"
        )
        async with session:
            created["wrongfam"].responder = lambda sh: (
                {"exit_status": 0, "stdout": OS_RELEASE["RedHat"], "stderr": ""}
                if sh == "cat /etc/os-release"
                else None
            )
            pf1 = await session.preflight(created["wrongfam"])
            assert not pf1.ok and pf1.reason == "family"
            assert "Ubuntu" in pf1.error and "RedHat" in pf1.error
            assert "wrongfam" in session.quarantine
            assert created["wrongfam"]._conn is None

            def priv_responder(sh):
                if "sudo" in sh and sh != "command -v sudo":
                    return {"exit_status": 1, "stdout": "", "stderr": "sudo: permission denied"}
                return None

            created["badpriv"].responder = priv_responder
            pf2 = await session.preflight(created["badpriv"], privileges=["sudo"])
            assert not pf2.ok and pf2.reason == "privilege"
            assert "badpriv" in session.quarantine
            assert created["badpriv"].closed_count >= 1

            pf3 = await session.preflight(created["good"])
            assert pf3.ok
            pf3_again = await session.preflight(created["good"])
            assert pf3_again is pf3  # cached result

    asyncio.run(main())


def test_preflight_egress_failure_and_redacted_error_strings():
    async def main():
        pw = "EgressSecretPw1"
        entry = make_entry("h1", "Ubuntu", password=pw)
        created = {}
        session = LiveSession(entries=[entry], host_factory=_spy_factory(created), run_id="lf-eg-1")
        async with session:
            def responder(sh):
                if "pypi.org" in sh:
                    return {"exit_status": 1, "stdout": "", "stderr": f"proxy auth failed {pw}"}
                return None

            created["h1"].responder = responder
            pf = await session.preflight(created["h1"], requires_egress=True)
            assert not pf.ok and pf.reason == "egress"
            assert pw not in pf.error
            assert pw not in session.quarantine["h1"]["reason"]

            # Later scenario reports blocked (preflight failure) with redacted text and exit aggregate failure.
            report = await run_fact_scenario(
                created["h1"],
                _sample_fact_cls(),
                {"expect": {"fact": "x"}},
                session,
                scenario_id="facts:tests/x/t",
            )
            assert report.status == "blocked"
            assert report.phase == "preflight"
            assert pw not in json.dumps(report.to_dict(secrets_set=session.secrets))

    asyncio.run(main())


def _sample_fact_cls():
    class DummyFact:
        @classmethod
        async def process(cls, host):
            return "x"

    return DummyFact


def test_event_loop_safety_and_run_dir_cleanup_across_two_asyncio_runs():
    created = {}

    def factory(entry):
        h = SpyHost.from_inventory(entry)
        h._conn = None
        def before(sh, _h=h):
            if getattr(_h, "_conn", None) is None or _h._conn.is_closed():
                _h._conn = FakeConn()

        h.before_shell = before
        created.setdefault(entry["host"], []).append(h)
        return h

    entries = [make_entry("h1", "Ubuntu")]

    async def one_run(idx):
        async with LiveSession(
            entries=entries, host_factory=factory, run_id=f"lf-loop-{idx}"
        ) as session:
            await session.ensure_run_dir(session.hosts[0])
            assert session.hosts[0]._conn is not None

    asyncio.run(one_run(1))
    first_host = created["h1"][0]
    assert first_host._conn is None
    assert any(sh.startswith("rm -rf -- /tmp/reemote-live-lf-loop-1") for sh in first_host.ran_shells)

    asyncio.run(one_run(2))
    second_host = created["h1"][1]
    assert second_host is not first_host or second_host._conn is None
    assert all(h._conn is None for h in created["h1"])


def test_run_all_and_run_one_tiers_disabled_and_not_applicable():
    async def main():
        entries = [make_entry("h1", "Ubuntu")]
        async with LiveSession(
            entries=entries, host_factory=_spy_factory(), run_id="lf-or-1"
        ) as session:
            disabled = await session.run_one(
                "operations",
                "files.file",
                "off",
                {"kwargs": {"path": "${RUN_DIR}/x"}},
                status="disabled",
                reason="not reviewed",
            )
            assert disabled.status == "skipped"
            assert disabled.reason == "not reviewed"

            na = await session.run_one(
                "operations",
                "files.file",
                "alpine-only",
                {
                    "families": ["Alpine"],
                    "kwargs": {"path": "${RUN_DIR}/x"},
                    "expect": {"changed": True},
                },
            )
            assert na.status == "not_applicable"

            with pytest.raises(LiveConfigError, match="allow-system-wide"):
                await session.run_one(
                    "operations",
                    "apt.packages",
                    "sys",
                    {"tier": "system-wide", "kwargs": {"packages": ["curl"]}, "expect": {"changed": True}},
                )

            cases = [
                ScenarioCase(
                    kind="operations",
                    key="apt.packages",
                    case_name="sys",
                    data={"tier": "system-wide", "expect": {"changed": True}},
                    status="enabled",
                )
            ]
            with pytest.raises(LiveConfigError, match="apt.packages"):
                await session.run_all(cases)
            # Schema error in enabled scenario aborts before execution.
            bad_cases = [
                ScenarioCase(
                    kind="facts",
                    key="files.File",
                    case_name="bad",
                    data={"expect": {}},
                    status="enabled",
                )
            ]
            with pytest.raises(SchemaError):
                await session.run_all(bad_cases)
            assert session.summary_counters()["executed_pairs"] == 0

    asyncio.run(main())



def test_live_counters_accumulate_across_run_one():
    from reemote_testing.live import LIVE_COUNTERS
    from tests._live_support import SpyHost

    async def main():
        entries = [
            make_entry("u1", "Ubuntu"),
            make_entry("r1", "RedHat"),
        ]
        async with LiveSession(
            entries=entries,
            host_factory=lambda e: SpyHost.from_inventory(e),
        ) as session:
            ok_batch = await session.run_one(
                "facts", "files.File", "ok", {"expect": {"fact": "x"}}
            )
            assert ok_batch.status in ("failed", "passed")  # shell spy returns empty -> fact None
            na_batch = await session.run_one(
                "facts",
                "files.File",
                "na",
                {"families": ["Alpine"], "expect": {"contains": {"mode": 644}}},
            )
            assert na_batch.status == "not_applicable"
            sk_batch = await session.run_one(
                "facts",
                "files.File",
                "sk",
                {"expect": {}},
                status="disabled",
                reason="paused",
            )
            assert sk_batch.status == "skipped"

    asyncio.run(main())
    d = LIVE_COUNTERS.to_dict()
    assert d["selected_hosts"] == 2
    assert d["not_applicable_pairs"] == 1
    assert d["skipped_pairs"] == 1
    assert d["executed_pairs"] + d["passed_pairs"] >= d["not_applicable_pairs"]
    LIVE_COUNTERS.reset()
    assert LIVE_COUNTERS.to_dict() == {
        "selected_hosts": 0,
        "executed_pairs": 0,
        "passed_pairs": 0,
        "failed_pairs": 0,
        "not_applicable_pairs": 0,
        "skipped_pairs": 0,
    }
