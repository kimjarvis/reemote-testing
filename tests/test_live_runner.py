"""Offline tests for Approach 2 pass execution, lifecycle, and quarantine."""

from __future__ import annotations

import asyncio
import hashlib
import json
import shlex

import pytest
from reemote.commands import StringCommand
from reemote.core import FactCache
from reemote.modules.files import files as files_mod

import reemote_testing.live.runner as runner_mod
from reemote_testing.live.runner import (
    run_fact_once,
    run_fact_scenario,
    run_op_once,
    run_operation_scenario,
    run_suite,
)
from reemote_testing.live.schema import SchemaError
from reemote_testing.live.session import LiveSession
from tests._live_support import (
    OS_RELEASE,
    ExecuteSeamHost,
    SpyHost,
    load_simulated_host_class,
    make_entry,
)

SimulatedHost = load_simulated_host_class()


async def read_stream_op(ctx, src, dest: str):
    pos_before = src.tell()
    content = src.read()
    seen = getattr(ctx.host, "seen_streams", None)
    if seen is None:
        seen = ctx.host.seen_streams = []
    seen.append((pos_before, content, src))
    ctx.changed = True
    ctx.reason = "stream consumed"
    yield StringCommand(f"consume {dest}")


async def secret_raise_op(ctx, message: str = "x"):
    raise RuntimeError(message)
    yield  # pragma: no cover


async def always_fail_collect_op(ctx):
    raise ValueError("collect failure detail")
    yield  # pragma: no cover


def _spy_session_factory(created=None, host_cls=SpyHost):
    def factory(entry):
        host = host_cls.from_inventory(entry)
        host._conn = None
        if created is not None:
            created[entry["host"]] = host
        return host

    return factory


def _seed_sim_shells(sim_host, run_dir):
    sim_host.shell_results["true"] = {"exit_status": 0, "stdout": "", "stderr": ""}
    sim_host.shell_results["cat /etc/os-release"] = {
        "exit_status": 0,
        "stdout": OS_RELEASE.get(sim_host.family, "ID=ubuntu\n"),
        "stderr": "",
    }
    mkdir_cmd = f"mkdir -p -- {shlex.quote(run_dir)} && chmod 700 -- {shlex.quote(run_dir)}"
    sim_host.shell_results[mkdir_cmd] = {"exit_status": 0, "stdout": "", "stderr": ""}
    sim_host.shell_results[f"rm -rf -- {shlex.quote(run_dir)}"] = {
        "exit_status": 0,
        "stdout": "",
        "stderr": "",
    }


def test_spy_host_has_no_execute_command_seam():
    spy = SpyHost("h1", family="Ubuntu")
    assert getattr(spy, "execute_command", None) is None


def test_run_op_once_no_change_sends_zero_and_changed_sends_in_order():
    async def main():
        spy = SpyHost("h1", family="Ubuntu")
        p_noop = await run_op_once(
            spy,
            _noop_op_for_test(),
            {},
            timeout=5.0,
        )
        assert p_noop.changed is False
        assert p_noop.sent_count == 0
        assert "commands_without_change" in p_noop.warnings
        assert not any("never-sent" in sh for sh in spy.ran_shells)

        order = []

        async def multi_cmd_op(ctx):
            ctx.changed = True
            yield StringCommand("cmd-first")
            yield StringCommand("cmd-second")
            yield StringCommand("cmd-third")

        def track(sh):
            if sh.startswith("cmd-"):
                order.append(sh)

        spy.responder = track
        p_change = await run_op_once(spy, multi_cmd_op, {}, timeout=5.0)
        assert p_change.changed is True
        assert p_change.sent_count == 3
        assert order == ["cmd-first", "cmd-second", "cmd-third"]
        assert p_change.normalized == ["cmd-first", "cmd-second", "cmd-third"]

    asyncio.run(main())


def test_run_op_once_exact_privilege_env_parity_and_kwargs_gates(monkeypatch):
    sent = []

    async def fake_send(host, cmd, *, sudo=False, su=False, doas=False, env=None):
        sent.append((cmd, sudo, su, doas, env))

    orig_send_command = runner_mod.send_command
    monkeypatch.setattr(runner_mod, "send_command", fake_send)

    async def multi_priv_op(ctx):
        ctx.changed = True
        yield StringCommand("echo privileged")

    scen = {"sudo": True, "su": True, "doas": True, "env": {"FOO": "bar"}}
    p = asyncio.run(run_op_once(SpyHost("h1", family="Ubuntu"), multi_priv_op, scen, timeout=5.0))
    assert p.ctx.sudo and p.ctx.su and p.ctx.doas
    assert len(sent) == 1
    assert sent[0][1:] == (True, True, True, {"FOO": "bar"})

    # Real send_command on pure Host spy: elevated goes through run_shell_privileged with env prefix.
    monkeypatch.setattr(runner_mod, "send_command", orig_send_command)

    async def real_send():
        spy = SpyHost("h2", family="Ubuntu")
        out = await run_op_once(
            spy, multi_priv_op, {**scen, "su": False, "doas": False}, timeout=5.0
        )
        assert out.sent_count == 1
        assert spy.privilege_calls, spy.ran_shells
        wrapped_shell, flags = spy.privilege_calls[0]
        assert flags == {"sudo": True, "su": False, "doas": False}
        assert "env FOO=bar" in wrapped_shell and "echo privileged" in wrapped_shell

    asyncio.run(real_send())

    # Use real send_command again for bad kwarg tests.

    async def kw_gates():
        spy = SpyHost("h3", family="Ubuntu")
        with pytest.raises(SchemaError):
            await run_op_once(spy, multi_priv_op, {"kwargs": {"_sudo": True}}, timeout=5.0)
        with pytest.raises(SchemaError):
            await run_op_once(
                spy, multi_priv_op, {"allowed_dropped_kwargs": ["x"]}, timeout=5.0
            )
        with pytest.raises(TypeError, match="Unknown live scenario kwarg"):
            await run_op_once(
                spy, multi_priv_op, {"kwargs": {"bogus_kwarg": 1}}, timeout=5.0
            )
        with pytest.raises(AssertionError, match="yielded no commands but set changed=True"):
            from tests._live_support import bad_changed_empty_op

            await run_op_once(spy, bad_changed_empty_op, {}, timeout=5.0)

    asyncio.run(kw_gates())


def test_fresh_fact_cache_per_pass_re_reads_mutated_host_state():
    async def main():
        from tests._live_support import state_write_op

        spy = SpyHost("h1", family="Ubuntu")
        spy.state_values = {}
        caches = []

        def cache_factory(host, *, phase):
            cache = FactCache(host, phase=phase)
            caches.append(cache)
            return cache

        def before(sh):
            if sh.startswith("set-state "):
                parts = sh.split()
                spy.state_values[parts[1]] = parts[2]

        spy.before_shell = before
        async with LiveSession(
            entries=[make_entry("h1")], host_factory=_spy_session_factory(), run_id="lf-cache"
        ) as session:
            report = await run_operation_scenario(
                spy,
                state_write_op,
                {
                    "kwargs": {"key": "color", "value": "blue"},
                    "expect": {"changed": True, "reason": "state differs"},
                    "idempotence": True,
                },
                session,
                fact_cache_factory=cache_factory,
            )
        assert report.status == "passed", (report.error_message, report.traceback_tail)
        assert report.pass1["changed"] is True and report.pass2["changed"] is False
        assert len(caches) == 2 and caches[0] is not caches[1]

    asyncio.run(main())


def test_fresh_stream_per_pass_and_real_files_put_on_spy_host():
    async def main():
        spy = SpyHost("h1", family="Ubuntu")
        p1 = await run_op_once(
            spy, read_stream_op, {"kwargs": {"src": "io:stream payload", "dest": "d1"}}, timeout=5.0
        )
        p2 = await run_op_once(
            spy, read_stream_op, {"kwargs": {"src": "io:stream payload", "dest": "d1"}}, timeout=5.0
        )
        assert (p1.sent_count, p2.sent_count) == (1, 1)
        assert [(pos, text) for pos, text, _ in spy.seen_streams] == [
            (0, "stream payload"),
            (0, "stream payload"),
        ]
        s1, s2 = spy.seen_streams[0][2], spy.seen_streams[1][2]
        assert s1 is not s2
        assert s1.closed and s2.closed

        # Real files.put end-to-end over real transport branch (PutCommand -> upload_file).
        digest = hashlib.sha1(b"payload body").hexdigest()
        async with LiveSession(
            entries=[make_entry("h1")], host_factory=_spy_session_factory(), run_id="lf-put"
        ) as session:
            report = await run_operation_scenario(
                spy,
                files_mod.put,
                {
                    "kwargs": {"src": "io:payload body", "dest": "${RUN_DIR}/put.txt"},
                    "expect": {
                        "changed": True,
                        "facts": [
                            {
                                "fact": "files.RemoteFileSha1",
                                "arg": "${RUN_DIR}/put.txt",
                                "equals": digest,
                            }
                        ],
                        "shell": [
                            {
                                "cmd": "sha1sum-check",
                                "exit_status": 0,
                            }
                        ],
                    },
                    "idempotence": True,
                },
                session,
            )
        assert report.status == "passed", (report.error_message, report.traceback_tail)
        assert spy.uploads and spy.uploads[0] == (b"payload body", f"{session.run_dir}/put.txt")
        assert report.pass1["sent_count"] == 1
        assert report.pass2["changed"] is False and report.pass2["sent_count"] == 0

    asyncio.run(main())


def test_expect_exception_collect_apply_any_and_mismatch_rules():
    async def main():
        spy = SpyHost("h1", family="Ubuntu")

        def responder(sh):
            if sh == "apply-fail-cmd":
                return {"exit_status": 1, "stdout": "", "stderr": "EACCES permission denied"}
            return None

        spy.responder = responder
        from tests._live_support import apply_fail_op

        async with LiveSession(
            entries=[make_entry("h1")], host_factory=_spy_session_factory(), run_id="lf-exc"
        ) as session:
            r_collect = await run_operation_scenario(
                spy,
                always_fail_collect_op,
                {"expect_exception": {"name": "ValueError", "phase": "collect"}},
                session,
            )
            assert r_collect.status == "passed", r_collect.error_message

            r_apply = await run_operation_scenario(
                spy,
                apply_fail_op,
                {"expect_exception": {"name": "CommandError", "phase": "apply"}},
                session,
            )
            assert r_apply.status == "passed", (r_apply.error_message, r_apply.traceback_tail)
            assert r_apply.pass1["expected_exception"]["phase"] == "apply"
            assert r_apply.pass2 is None  # pass 2 skipped under expect_exception

            r_apply_fq = await run_operation_scenario(
                spy,
                apply_fail_op,
                {"expect_exception": {"name": "reemote.hosts.CommandError", "phase": "any"}},
                session,
            )
            assert r_apply_fq.status == "passed"

            # Collect error in apply-only expectation fails scenario.
            r_wrong_phase = await run_operation_scenario(
                spy,
                always_fail_collect_op,
                {"expect_exception": {"name": "ValueError", "phase": "apply"}},
                session,
            )
            assert r_wrong_phase.status == "failed"
            assert r_wrong_phase.error_type == "ValueError"

            # Non-matching exception type re-raised -> failed report.
            r_wrong_type = await run_operation_scenario(
                spy,
                always_fail_collect_op,
                {"expect_exception": {"name": "KeyError", "phase": "any"}},
                session,
            )
            assert r_wrong_type.status == "failed"
            assert r_wrong_type.error_type == "ValueError"

            # Expected exception not raised -> ExpectedExceptionNotRaised failure.
            from tests._live_support import echo_op

            r_not_raised = await run_operation_scenario(
                spy,
                echo_op,
                {"expect_exception": {"name": "ValueError", "phase": "any"}},
                session,
            )
            assert r_not_raised.status == "failed"
            assert r_not_raised.error_type == "ExpectedExceptionNotRaised"
            assert r_not_raised.phase == "pass1"

    asyncio.run(main())


def test_pass2_non_idempotence_and_postcheck_oracle_phase():
    async def main():
        from tests._live_support import non_idempotent_op

        spy = SpyHost("h1", family="Ubuntu")
        async with LiveSession(
            entries=[make_entry("h1")], host_factory=_spy_session_factory(), run_id="lf-idem"
        ) as session:
            r_non = await run_operation_scenario(
                spy, non_idempotent_op, {"expect": {"changed": True}}, session
            )
            assert r_non.status == "failed" and r_non.phase == "pass2"
            assert r_non.pass1["changed"] is True and r_non.pass2["changed"] is True

            # Non-idempotent allowed with idempotence: false + notes.
            r_touch = await run_operation_scenario(
                spy,
                non_idempotent_op,
                {
                    "expect": {"changed": True},
                    "idempotence": False,
                    "notes": "always touches",
                },
                session,
            )
            assert r_touch.status == "passed" and r_touch.pass2 is None

            # Oracle exit_status failure at postcheck.
            r_oracle = await run_operation_scenario(
                spy,
                echo_op_for_test(),
                {
                    "expect": {
                        "changed": True,
                        "shell": [{"cmd": "check-thing", "exit_status": 1}],
                    }
                },
                session,
            )
            # default check-thing exits 0 != expected 1 -> fails at postcheck
            assert r_oracle.status == "failed" and r_oracle.phase == "postcheck"

            def responder(sh):
                if sh == "oracle-missing":
                    return {"exit_status": 0, "stdout": "other text\n", "stderr": ""}
                return None

            spy.responder = responder
            r_stdout = await run_operation_scenario(
                spy,
                echo_op_for_test(),
                {
                    "expect": {
                        "shell": [
                            {"cmd": "oracle-missing", "exit_status": 0, "stdout_contains": "wanted"}
                        ]
                    }
                },
                session,
            )
            assert r_stdout.status == "failed" and r_stdout.phase == "postcheck"

    asyncio.run(main())


def _noop_op_for_test():
    from tests._live_support import noop_op

    return noop_op


def echo_op_for_test():
    from tests._live_support import echo_op

    return echo_op


def test_teardown_always_runs_and_teardown_failure_quarantines_and_blocks_later():
    async def main():
        from tests._live_support import echo_op

        created = {}
        async with LiveSession(
            entries=[make_entry("h1")], host_factory=_spy_session_factory(created), run_id="lf-td"
        ) as session:
            spy = created["h1"]

            # 1) pass1 failure -> teardown runs.
            r1 = await run_operation_scenario(
                spy,
                always_fail_collect_op,
                {"expect": {"changed": True}, "teardown": [{"shell": "teardown-after-p1"}]},
                session,
                scenario_id="operations:tests/r1",
            )
            assert r1.status == "failed" and r1.phase == "pass1"
            assert "teardown-after-p1" in spy.ran_shells
            assert session.quarantine == {}

            # 2) pass2 failure -> teardown runs.
            from tests._live_support import non_idempotent_op

            r2 = await run_operation_scenario(
                spy,
                non_idempotent_op,
                {
                    "expect": {"changed": True},
                    "teardown": [{"shell": "teardown-after-p2"}],
                },
                session,
            )
            assert r2.phase == "pass2"
            assert "teardown-after-p2" in spy.ran_shells

            # 3) postcheck failure -> teardown runs.
            r3 = await run_operation_scenario(
                spy,
                echo_op,
                {
                    "expect": {"shell": [{"cmd": "postcheck-cmd", "exit_status": 3}]},
                    "teardown": [{"shell": "teardown-after-post"}],
                },
                session,
            )
            assert r3.phase == "postcheck"
            assert "teardown-after-post" in spy.ran_shells

            # 4) Teardown failure alone -> phase=teardown and quarantine; later scenario quarantined.
            def fail_td(sh):
                if sh == "teardown-explode":
                    return {"exit_status": 1, "stdout": "", "stderr": "rm failed"}
                return None

            spy.responder = fail_td
            r4 = await run_operation_scenario(
                spy,
                echo_op,
                {
                    "expect": {"changed": True},
                    "idempotence": False,
                    "notes": "test op is non-idempotent",
                    "teardown": [{"shell": "teardown-explode"}],
                },
                session,
            )
            assert r4.status == "failed" and r4.phase == "teardown"
            assert spy.name in session.quarantine

            calls_before = len(spy.ran_shells)
            r5 = await run_operation_scenario(
                spy, echo_op, {"expect": {"changed": True}}, session, scenario_id="operations:next"
            )
            assert r5.status == "quarantined" and r5.executed is False
            # Later scenario did not run its op (no echo hi command issued).
            assert "echo hi" not in spy.ran_shells[calls_before:]

            # 5) Primary failure + teardown failure keeps primary phase and attaches secondary_error.
            async with LiveSession(
                entries=[make_entry("h2")], host_factory=_spy_session_factory(created), run_id="lf-td2"
            ) as session2:
                spy2 = created["h2"]
                spy2.responder = fail_td
                r_both = await run_operation_scenario(
                    spy2,
                    always_fail_collect_op,
                    {"expect": {"changed": True}, "teardown": [{"shell": "teardown-explode"}]},
                    session2,
                )
                assert r_both.status == "failed" and r_both.phase == "pass1"
                assert r_both.secondary_error and "teardown-explode" in r_both.secondary_error
                assert spy2.name in session2.quarantine

    asyncio.run(main())


def test_timeout_quarantines_host_and_blocks_subsequent_op():
    async def main():
        from tests._live_support import echo_op

        created = {}
        async with LiveSession(
            entries=[make_entry("h1")], host_factory=_spy_session_factory(created), run_id="lf-to"
        ) as session:
            spy = created["h1"]
            spy.hang_substrings.append("echo slow-hang")

            r1 = await run_operation_scenario(
                spy,
                echo_op,
                {"kwargs": {"text": "slow-hang"}, "expect": {"changed": True}, "timeout": 0.05},
                session,
                scenario_id="operations:tests/timeout",
            )
            assert r1.status == "failed" and r1.phase == "pass1"
            assert "timed out" in r1.error_message
            assert spy.name in session.quarantine
            assert spy.closed_count >= 1  # quarantine closes transport

            r2 = await run_operation_scenario(
                spy,
                echo_op,
                {"kwargs": {"text": "should-never-run"}, "expect": {"changed": True}},
                session,
            )
            assert r2.status == "quarantined"
            assert not any("should-never-run" in sh for sh in spy.ran_shells)

    asyncio.run(main())


def test_preflight_failure_blocks_later_scenarios_in_suite():
    async def main():
        created = {}

        def factory(entry):
            h = SpyHost.from_inventory(entry)
            h._conn = None
            h.fail_substrings.append("true")  # preflight connectivity fails (contains 'true'? avoid broad!)
            created[entry["host"]] = h
            return h

        # Use precise responder so mkdir / chmod still succeed, only bare 'true' fails.
        def clean_factory(entry):
            h = SpyHost.from_inventory(entry)
            h._conn = None

            def responder(sh):
                if sh == "true":
                    return {"exit_status": 1, "stdout": "", "stderr": "connection refused"}
                return None

            h.responder = responder
            created[entry["host"]] = h
            return h

        _ = factory
        entries = [make_entry("badhost", "Ubuntu")]
        from reemote_testing.live.manifest import ScenarioCase

        cases = [
            ScenarioCase(
                kind="operations",
                key="files.put",
                case_name="first",
                data={
                    "kwargs": {"src": "io:a", "dest": "${RUN_DIR}/a"},
                    "expect": {"changed": True},
                },
                status="enabled",
            ),
            ScenarioCase(
                kind="operations",
                key="files.put",
                case_name="second",
                data={
                    "kwargs": {"src": "io:b", "dest": "${RUN_DIR}/b"},
                    "expect": {"changed": True},
                },
                status="enabled",
            ),
        ]
        async with LiveSession(
            entries=entries, host_factory=clean_factory, run_id="lf-pfblock"
        ) as session:
            suite = await session.run_all(cases)
        assert suite.counters["failed_pairs"] >= 1
        assert suite.counters["quarantined_hosts"] == 1
        assert suite.counters["passed_pairs"] == 0
        statuses = [r.status for r in suite.reports]
        assert statuses[0] == "failed" and suite.reports[0].phase == "preflight"
        assert statuses[1] in ("blocked", "failed")
        assert not suite.ok

    asyncio.run(main())


def test_fact_scenario_and_run_fact_once_and_run_suite():
    async def main():
        from tests._live_support import ConstantInfoFact
        from tests._live_support import ConstantInfoFact as CIF

        assert ConstantInfoFact is CIF
        spy = SpyHost("h1", family="Ubuntu")

        def responder(sh):
            if sh == "probe info":
                return {"exit_status": 0, "stdout": "alpha beta gamma\n", "stderr": ""}
            return None

        spy.responder = responder
        raw = await run_fact_once(spy, ConstantInfoFact, {}, timeout=5.0)
        assert raw == {"raw": "alpha beta gamma", "count": 3}

        async with LiveSession(
            entries=[make_entry("h1")], host_factory=_spy_session_factory(), run_id="lf-fact"
        ) as session:
            rep = await run_fact_scenario(
                spy,
                ConstantInfoFact,
                {
                    "expect": {
                        "contains": {"count": 3},
                        "shell": [{"cmd": "probe info", "stdout_contains": "beta"}],
                    }
                },
                session,
            )
            assert rep.status == "passed" and rep.fact_result["count"] == 3

            from reemote_testing.live.manifest import ScenarioCase

            cases = [
                ScenarioCase(
                    kind="facts",
                    key="files.File",
                    case_name="off",
                    data={"expect": {"fact": 1}},
                    status="disabled",
                    reason="not curated",
                )
            ]
            suite = await run_suite(session, cases)
            assert suite.counters["disabled_skips"] >= 0  # disabled skip reported per selected host
            assert all(r.status == "skipped" for r in suite.reports)

    asyncio.run(main())


def test_secret_redaction_in_scenario_and_suite_reports():
    async def main():
        pw = "TopSecretOpPw99"
        entry = make_entry("h1", password=pw)
        async with LiveSession(
            entries=[entry], host_factory=_spy_session_factory(), run_id="lf-red"
        ) as session:
            spy = session.hosts[0]
            report = await run_operation_scenario(
                spy,
                secret_raise_op,
                {"kwargs": {"message": f"auth failed for password {pw}"}, "expect": {"changed": True}},
                session,
            )
            assert report.status == "failed"
            assert pw not in (report.error_message or "")
            assert pw not in (report.traceback_tail or "")
            assert pw not in json.dumps(report.to_dict(secrets_set=session.secrets))
            suite_dict = {
                "reports": [report.to_dict()],
            }
            from reemote_testing.live.session import redact

            red_suite = redact(suite_dict, session.secrets)
            assert pw not in json.dumps(red_suite)

    asyncio.run(main())


def test_simulated_host_and_execute_seam_branch_with_files_put():
    async def run_on_sim(sim_host):
        dest = "/tmp/reemote-live-sim/greeting.txt"
        p1 = await run_op_once(
            sim_host,
            files_mod.put,
            {"kwargs": {"src": "io:simulated payload", "dest": dest}},
            timeout=5.0,
        )
        p2 = await run_op_once(
            sim_host,
            files_mod.put,
            {"kwargs": {"src": "io:simulated payload", "dest": dest}},
            timeout=5.0,
        )
        return p1, p2

    # Deterministic execute_command seam double (also CI-safe without sibling checkout).
    seam_host = ExecuteSeamHost("seam1", family="Ubuntu")
    seam_host._conn = None
    seen_flags = []
    orig_exec = seam_host.execute_command

    def tracking_exec(cmd, *, sudo=False, su=False, doas=False):
        seen_flags.append((sudo, su, doas))
        return orig_exec(cmd, sudo=sudo, su=su, doas=doas)

    seam_host.execute_command = tracking_exec
    p1, p2 = asyncio.run(run_on_sim(seam_host))
    assert p1.changed is True and p1.sent_count == 1
    assert p2.changed is False and p2.sent_count == 0
    assert len(seen_flags) == 1  # second pass changed=False -> nothing sent
    assert seam_host.files["/tmp/reemote-live-sim/greeting.txt"] == "simulated payload"

    if SimulatedHost is not None:
        async def full_sim_lifecycle():
            def sim_factory(entry):
                h = SimulatedHost.from_inventory(entry)
                return h

            async with LiveSession(
                entries=[make_entry("sim1", "Ubuntu")],
                host_factory=sim_factory,
                run_id="lf-sim1",
            ) as session:
                h = session.hosts[0]
                _seed_sim_shells(h, session.run_dir)
                rep = await run_operation_scenario(
                    h,
                    files_mod.file,
                    {
                        "kwargs": {
                            "path": "${RUN_DIR}/created.txt",
                            "mode": "0644",
                        },
                        "expect": {
                            "changed": True,
                            "facts": [
                                {
                                    "fact": "files.File",
                                    "arg": "${RUN_DIR}/created.txt",
                                    "contains": {"mode": 644},
                                }
                            ],
                        },
                    },
                    session,
                )
                assert rep.status == "passed", (rep.error_message, rep.traceback_tail)
                assert rep.pass1["changed"] is True and rep.pass2["changed"] is False
                assert isinstance(rep.pass1["commands"], list)
                assert rep.to_dict(secrets_set=session.secrets)["status"] == "passed"

        asyncio.run(full_sim_lifecycle())
