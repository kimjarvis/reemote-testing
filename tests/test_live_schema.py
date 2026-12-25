"""Offline tests for live scenario schema, anti-vacuity, and safety gates."""

from __future__ import annotations

import pytest
from reemote.modules.files.files import file as files_file

from reemote_testing.live.schema import (
    FAMILIES,
    SchemaError,
    check_shell_allowed,
    expand_vars,
    validate_fact_scenario,
    validate_operation_scenario,
    validate_scenario,
)


def test_expand_vars_recursive_plain_replace():
    ctx = {
        "${RUN_ID}": "lf-test-1",
        "${RUN_DIR}": "/tmp/reemote-live-lf-test-1",
        "${CASE_SLUG}": "my-case",
    }
    source = {
        "path": "${RUN_DIR}/${CASE_SLUG}/${RUN_ID}.txt",
        "list": ["${RUN_ID}", ("${RUN_DIR}", 3)],
        "untouched": "$RUN_ID `whoami`",
        "number": 5,
    }
    out = expand_vars(source, ctx)
    assert out["path"] == "/tmp/reemote-live-lf-test-1/my-case/lf-test-1.txt"
    assert out["list"][0] == "lf-test-1"
    assert out["list"][1] == ("/tmp/reemote-live-lf-test-1", 3)
    assert out["untouched"] == "$RUN_ID `whoami`"
    assert out["number"] == 5
    assert source["path"] == "${RUN_DIR}/${CASE_SLUG}/${RUN_ID}.txt"


def test_defaults_and_tier_rejects_destructive():
    out = validate_operation_scenario({"expect": {"changed": True}})
    assert out["tier"] == "isolated"
    assert out["families"] == list(FAMILIES)
    assert out["timeout"] == 60.0
    assert out["args"] == []
    assert out["kwargs"] == {}

    with pytest.raises(SchemaError, match="tier"):
        validate_operation_scenario({"tier": "destructive", "expect": {"changed": True}})
    with pytest.raises(SchemaError, match="unknown operation scenario key"):
        validate_operation_scenario({"expect": {"changed": True}, "bogus_key": 1})
    with pytest.raises(SchemaError, match="families"):
        validate_operation_scenario({"families": ["Debian"], "expect": {"changed": True}})


@pytest.mark.parametrize(
    "cmd",
    [
        "mkfs.ext4 /dev/sdb1",
        "fdisk /dev/sda",
        "parted /dev/sda",
        "dd if=/dev/zero of=/dev/sda",
        "reboot",
        "shutdown -h now",
        "poweroff",
        "iptables -F",
        "nft flush ruleset",
        "systemctl disable ssh",
        "chmod 000 /",
        "rm -rf /",
    ],
)
def test_deny_shell_patterns(cmd):
    with pytest.raises(SchemaError):
        check_shell_allowed(cmd, "isolated", "test")
    with pytest.raises(SchemaError):
        check_shell_allowed(cmd, "system-wide", "test")


def test_safe_tmp_shell_and_rm_root_lookahead():
    check_shell_allowed("rm -rf -- /tmp/reemote-live-abc", "isolated", "test")
    check_shell_allowed("echo ok > /tmp/reemote-live-abc/out", "isolated", "test")
    # Denylist applies in setup, teardown, and oracle shell.
    with pytest.raises(SchemaError):
        validate_operation_scenario(
            {"setup": [{"shell": "mkfs.xfs /dev/sda"}], "expect": {"changed": True}}
        )
    with pytest.raises(SchemaError):
        validate_operation_scenario(
            {"teardown": [{"shell": "reboot"}], "expect": {"changed": True}}
        )
    with pytest.raises(SchemaError):
        validate_fact_scenario(
            {"expect": {"fact": "x", "shell": [{"cmd": "iptables -F"}]}}
        )


def test_isolated_rejects_system_wide_operation_and_steps():
    with pytest.raises(SchemaError, match="system-wide"):
        validate_scenario(
            {"tier": "isolated", "expect": {"changed": True}},
            "operations",
            key="apt.packages",
        )
    # system-wide op allowed when tier and arming match schema tier.
    data = validate_scenario(
        {"tier": "system-wide", "expect": {"changed": True}},
        "operations",
        key="apt.packages",
    )
    assert data["tier"] == "system-wide"
    with pytest.raises(SchemaError, match="system-wide"):
        validate_operation_scenario(
            {
                "tier": "isolated",
                "setup": [{"op": "systemd.service", "kwargs": {"name": "ssh"}}],
                "expect": {"changed": True},
            }
        )


@pytest.mark.parametrize("bad_key", ["_sudo", "_su", "_doas", "_env"])
def test_forbidden_pyinfra_kwargs_in_scenario_kwargs(bad_key):
    with pytest.raises(SchemaError, match="forbidden"):
        validate_operation_scenario(
            {"kwargs": {bad_key: True, "path": "/tmp/x"}, "expect": {"changed": True}},
            op_func=files_file,
        )


def test_allowed_dropped_kwargs_and_unknown_kwargs_rejected():
    with pytest.raises(SchemaError):
        validate_operation_scenario(
            {
                "allowed_dropped_kwargs": ["user"],
                "kwargs": {"path": "/tmp/x"},
                "expect": {"changed": True},
            },
            op_func=files_file,
        )
    with pytest.raises(SchemaError, match="unknown kwarg"):
        validate_operation_scenario(
            {"kwargs": {"path": "/tmp/x", "nonexistent_param_xyz": 1}, "expect": {"changed": True}},
            op_func=files_file,
        )


def test_fact_anti_vacuity_rules():
    with pytest.raises(SchemaError, match="requires 'expect'"):
        validate_fact_scenario({})
    with pytest.raises(SchemaError, match="fact, contains, or shell"):
        validate_fact_scenario({"expect": {}})
    with pytest.raises(SchemaError, match="allow_none"):
        validate_fact_scenario({"expect": {"fact": None}})
    with pytest.raises(SchemaError, match="allow_false"):
        validate_fact_scenario({"expect": {"fact": False}})

    ok_none = validate_fact_scenario({"expect": {"fact": None, "allow_none": True}})
    assert ok_none["expect"]["fact"] is None
    ok_false = validate_fact_scenario({"expect": {"fact": False, "allow_false": True}})
    assert ok_false["expect"]["fact"] is False

    with pytest.raises(SchemaError, match="mutually exclusive"):
        validate_fact_scenario({"expect": {"fact": "a", "contains": {"x": 1}}})
    # Shell oracle alone is a substantive assertion.
    out = validate_fact_scenario({"expect": {"shell": [{"cmd": "true", "exit_status": 0}]}})
    assert out["expect"]["shell"][0]["exit_status"] == 0


def test_fact_arg_binding_checked_against_process_signature():
    from reemote.modules.files.files import FileContents

    out = validate_fact_scenario({"arg": "/tmp/a", "expect": {"contains": "a"}}, fact_cls=FileContents)
    assert out["arg"] == "/tmp/a"
    with pytest.raises(SchemaError, match="invalid fact arg"):
        validate_fact_scenario(
            {"arg": {"not_a_param": 1}, "expect": {"fact": "x"}}, fact_cls=FileContents
        )


def test_operation_expect_and_idempotence_and_exception_gates():
    with pytest.raises(SchemaError, match="requires 'expect' or 'expect_exception'"):
        validate_operation_scenario({})
    with pytest.raises(SchemaError, match="at least one of"):
        validate_operation_scenario({"expect": {}})
    with pytest.raises(SchemaError, match="notes"):
        validate_operation_scenario(
            {"idempotence": False, "expect": {"changed": True}}
        )
    ok = validate_operation_scenario(
        {"idempotence": False, "notes": "touch option always rewrites", "expect": {"changed": True}}
    )
    assert ok["idempotence"] is False

    with pytest.raises(SchemaError, match="mutually exclusive"):
        validate_operation_scenario(
            {"expect": {"changed": True}, "expect_exception": {"name": "ValueError"}}
        )
    with pytest.raises(SchemaError, match="idempotence"):
        validate_operation_scenario(
            {
                "idempotence": True,
                "expect_exception": {"name": "ValueError"},
            }
        )
    with pytest.raises(SchemaError, match="phase"):
        validate_operation_scenario(
            {"expect_exception": {"name": "ValueError", "phase": "run"}}
        )
    with pytest.raises(SchemaError, match="name"):
        validate_operation_scenario({"expect_exception": {"phase": "any"}})

    exc_out = validate_operation_scenario(
        {"expect_exception": {"name": "reemote.hosts.CommandError", "phase": "apply"}}
    )
    assert exc_out["expect_exception"]["names"] == ["reemote.hosts.CommandError"]
    assert exc_out["expect_exception"]["phase"] == "apply"
