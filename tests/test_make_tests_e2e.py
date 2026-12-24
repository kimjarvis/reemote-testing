"""End-to-end tests for make_fact_tests and make_operation_tests."""

import json
import unittest

import pytest

from reemote_testing.facts import make_fact_tests
from reemote_testing.operations import make_operation_tests

BASE = "tests"


def write_cases(folder, cases):
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in cases.items():
        (folder / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")


def run(testcase_cls):
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(testcase_cls)
    result = unittest.TestResult()
    suite.run(result)
    return result


def test_fact_case_passes(tmp_path):
    write_cases(
        tmp_path,
        {
            "ok": {
                "command": "echo sample",
                "output": ["42"],
                "fact": {"value": 42},
            },
        },
    )
    cls = make_fact_tests(BASE, "_fixtures.SampleFact", tmp_path)
    assert cls.__name__ == "TestFact__fixtures_SampleFact"
    result = run(cls)
    assert result.testsRun == 1
    assert result.wasSuccessful(), result.failures


def test_fact_mismatch_is_reported_as_failure(tmp_path):
    write_cases(
        tmp_path,
        {
            "bad": {
                "command": "echo sample",
                "output": ["42"],
                "fact": {"value": 999},
            },
        },
    )
    result = run(make_fact_tests(BASE, "_fixtures.SampleFact", tmp_path))
    assert not result.wasSuccessful()
    assert len(result.failures) == 1


def test_fact_wrong_command_is_reported(tmp_path):
    write_cases(
        tmp_path,
        {
            "badcmd": {
                "command": "echo WRONG",
                "output": ["1"],
                "fact": {"value": 1},
            },
        },
    )
    result = run(make_fact_tests(BASE, "_fixtures.SampleFact", tmp_path))
    assert result.testsRun == 1
    assert not result.wasSuccessful()


def test_fact_constant_command_passes(tmp_path):
    write_cases(
        tmp_path,
        {
            "constant": {
                "command": "echo constant",
                "output": ["hello"],
                "fact": "hello",
            },
        },
    )
    result = run(make_fact_tests(BASE, "_fixtures.ConstantFact", tmp_path))
    assert result.wasSuccessful(), result.failures or result.errors


def test_fact_multi_probe_shell_results_pass(tmp_path):
    write_cases(
        tmp_path,
        {
            "multi": {
                "command": "probe one",
                "output": ["one"],
                "shell_results": {"probe two": "two"},
                "fact": {"first": "one", "second": "two"},
            },
        },
    )
    result = run(make_fact_tests(BASE, "_fixtures.MultiProbeFact", tmp_path))
    assert result.wasSuccessful(), result.failures or result.errors


def test_fact_unseeded_secondary_shell_errors(tmp_path):
    write_cases(
        tmp_path,
        {
            "multi": {
                "command": "probe one",
                "output": ["one"],
                "fact": {"first": "one", "second": "two"},
            },
        },
    )
    result = run(make_fact_tests(BASE, "_fixtures.MultiProbeFact", tmp_path))
    assert not result.wasSuccessful()
    assert result.errors
    assert "UnseededShellError" in result.errors[0][1]


def test_fact_dynamic_command_compared_against_ran_shells(tmp_path):
    write_cases(
        tmp_path,
        {
            "dynamic": {
                "command": "dynamic shell",
                "output": ["from dyn"],
                "fact": "from dyn",
            },
        },
    )
    result = run(make_fact_tests(BASE, "_fixtures.DynamicFact", tmp_path))
    assert result.wasSuccessful(), result.failures or result.errors


def test_fact_kwargs_arg_splitting(tmp_path):
    write_cases(
        tmp_path,
        {
            "arg": {
                "arg": {"name": "web"},
                "command": "check web",
                "output": ["ok"],
                "fact": "ok",
            },
        },
    )
    result = run(make_fact_tests(BASE, "_fixtures.ArgFact", tmp_path))
    assert result.wasSuccessful(), result.failures or result.errors


def test_fact_arity_validation(tmp_path):
    write_cases(
        tmp_path,
        {
            "too_many": {
                "arg": ["a", "extra"],
                "output": ["x"],
                "fact": "x",
            },
        },
    )
    result = run(make_fact_tests(BASE, "_fixtures.ArgFact", tmp_path))
    assert not result.wasSuccessful()
    assert result.errors


def test_fact_duplicate_stems_raise(tmp_path):
    folder = tmp_path / "dupes"
    folder.mkdir()
    (folder / "a.json").write_text("{}", encoding="utf-8")
    (folder / "a.yaml").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        make_fact_tests(BASE, "_fixtures.SampleFact", folder)


def test_operation_with_enum_and_dataclass_args(tmp_path):
    write_cases(
        tmp_path,
        {
            "create": {
                "args": ["host1"],
                "kwargs": {
                    "color": "red",
                    "opts": {"loud": True, "tags": ["a", "b"]},
                },
                "facts": {},
                "commands": ["echo host1 red --loud a,b"],
            },
        },
    )
    cls = make_operation_tests(BASE, "_fixtures.sample_op", tmp_path)
    assert cls.__name__ == "TestOp__fixtures_sample_op"
    result = run(cls)
    assert result.testsRun == 1
    assert result.wasSuccessful(), result.failures or result.errors


def test_operation_noop_reason(tmp_path):
    write_cases(
        tmp_path,
        {
            "absent": {
                "args": ["host1"],
                "kwargs": {"present": False},
                "facts": {},
                "commands": [],
                "reason": "host1 is absent",
            },
        },
    )
    result = run(make_operation_tests(BASE, "_fixtures.sample_op", tmp_path))
    assert result.wasSuccessful(), result.failures or result.errors


def test_operation_legacy_noop_description(tmp_path):
    write_cases(
        tmp_path,
        {
            "absent": {
                "args": ["host1"],
                "kwargs": {"present": False},
                "facts": {},
                "commands": [],
                "noop_description": "host1 is absent",
            },
        },
    )
    result = run(make_operation_tests(BASE, "_fixtures.sample_op", tmp_path))
    assert result.wasSuccessful(), result.failures or result.errors


def test_operation_reads_injected_fact(tmp_path):
    write_cases(
        tmp_path,
        {
            "reads_fact": {
                "args": ["host1"],
                "facts": {"_fixtures.SampleFact": {"value": 7}},
                "commands": ["echo host1 7"],
            },
        },
    )
    result = run(make_operation_tests(BASE, "_fixtures.fact_op", tmp_path))
    assert result.wasSuccessful(), result.failures or result.errors


def test_operation_command_mismatch_is_reported(tmp_path):
    write_cases(
        tmp_path,
        {
            "wrong": {
                "args": ["host1"],
                "kwargs": {},
                "facts": {},
                "commands": ["echo WRONG"],
            },
        },
    )
    result = run(make_operation_tests(BASE, "_fixtures.sample_op", tmp_path))
    assert result.testsRun == 1
    assert not result.wasSuccessful()


def test_operation_unknown_kwarg_rejected_with_var_kwargs(tmp_path):
    write_cases(
        tmp_path,
        {
            "unknown": {
                "args": ["host1"],
                "kwargs": {"force": True},
                "commands": ["echo host1"],
            },
        },
    )
    result = run(make_operation_tests(BASE, "_fixtures.sample_op", tmp_path))
    assert not result.wasSuccessful()
    assert result.errors
    assert "Unknown fixture kwarg" in result.errors[0][1]


def test_operation_allowed_dropped_kwargs(tmp_path):
    write_cases(
        tmp_path,
        {
            "drop": {
                "args": ["host1"],
                "kwargs": {"force": True},
                "commands": ["echo host1"],
            },
        },
    )
    result = run(
        make_operation_tests(
            BASE,
            "_fixtures.sample_op",
            tmp_path,
            allowed_dropped_kwargs=["force"],
        )
    )
    assert result.wasSuccessful(), result.failures or result.errors


def test_operation_empty_commands_with_changed_fails(tmp_path):
    write_cases(
        tmp_path,
        {"bad": {"commands": []}},
    )
    result = run(make_operation_tests(BASE, "_fixtures.bad_changed_op", tmp_path))
    assert not result.wasSuccessful()
    assert result.failures


def test_operation_silent_noop_and_require_reason(tmp_path):
    pass_dir = tmp_path / "pass"
    fail_dir = tmp_path / "fail"
    write_cases(pass_dir, {"noop": {"commands": []}})
    write_cases(fail_dir, {"noop": {"commands": [], "require_reason": True}})
    result = run(make_operation_tests(BASE, "_fixtures.silent_noop_op", pass_dir))
    assert result.wasSuccessful(), result.failures or result.errors
    result = run(make_operation_tests(BASE, "_fixtures.silent_noop_op", fail_dir))
    assert not result.wasSuccessful()
    assert result.failures


def test_operation_allowed_exception(tmp_path):
    write_cases(
        tmp_path,
        {
            "fail": {
                "exception": {"name": "ValueError", "message": "boom"},
            },
        },
    )
    result = run(make_operation_tests(BASE, "_fixtures.failing_op", tmp_path))
    assert result.wasSuccessful(), result.failures or result.errors


def test_operation_wrong_exception_name_fails(tmp_path):
    write_cases(
        tmp_path,
        {
            "fail": {
                "exception": {"name": "TypeError", "message": "boom"},
            },
        },
    )
    result = run(make_operation_tests(BASE, "_fixtures.failing_op", tmp_path))
    assert not result.wasSuccessful()
    assert result.errors


def test_operation_wrong_exception_message_fails(tmp_path):
    write_cases(
        tmp_path,
        {
            "fail": {
                "exception": {"name": "ValueError", "message": "nope"},
            },
        },
    )
    result = run(make_operation_tests(BASE, "_fixtures.failing_op", tmp_path))
    assert not result.wasSuccessful()
    assert result.failures


def test_operation_elevated_normalization(tmp_path):
    write_cases(
        tmp_path,
        {
            "elev": {
                "args": ["host1"],
                "kwargs": {"_sudo": True, "_env": {"A": "1"}},
                "commands": ["sudo env A=1 echo host1"],
            },
        },
    )
    result = run(
        make_operation_tests(
            BASE,
            "_fixtures.sample_op",
            tmp_path,
            elevated=True,
        )
    )
    assert result.wasSuccessful(), result.failures or result.errors


def test_operation_unelevated_normalization_default(tmp_path):
    write_cases(
        tmp_path,
        {
            "elev": {
                "args": ["host1"],
                "kwargs": {"_sudo": True, "_env": {"A": "1"}},
                "commands": ["echo host1"],
            },
        },
    )
    result = run(make_operation_tests(BASE, "_fixtures.sample_op", tmp_path))
    assert result.wasSuccessful(), result.failures or result.errors


def test_operation_family_override(tmp_path):
    write_cases(
        tmp_path,
        {
            "alpine": {"family": "Alpine", "commands": ["echo Alpine"]},
        },
    )
    result = run(make_operation_tests(BASE, "_fixtures.family_op", tmp_path))
    assert result.wasSuccessful(), result.failures or result.errors


def test_operation_family_default(tmp_path):
    write_cases(
        tmp_path,
        {"ubuntu": {"commands": ["echo Ubuntu"]}},
    )
    result = run(make_operation_tests(BASE, "_fixtures.family_op", tmp_path))
    assert result.wasSuccessful(), result.failures or result.errors


def test_operation_time_fixture_freezes_clock(tmp_path):
    write_cases(
        tmp_path,
        {"clock": {"time": "2025-03-04", "commands": ["echo 2025-03-04"]}},
    )
    result = run(make_operation_tests(BASE, "_fixtures.time_op", tmp_path))
    assert result.wasSuccessful(), result.failures or result.errors


def test_operation_put_transfer_normalization(tmp_path):
    write_cases(
        tmp_path,
        {
            "upload": {
                "commands": [["upload", "hello\n", "/srv/app.conf"]],
            },
        },
    )
    result = run(make_operation_tests(BASE, "_fixtures.transfer_op", tmp_path))
    assert result.wasSuccessful(), result.failures or result.errors


def test_operation_wait_normalization(tmp_path):
    write_cases(
        tmp_path,
        {"wait": {"commands": [{"wait": "SampleWait"}]}},
    )
    result = run(make_operation_tests(BASE, "_fixtures.wait_op", tmp_path))
    assert result.wasSuccessful(), result.failures or result.errors


def test_operation_factory_rejects_non_asyncgen(tmp_path):
    with pytest.raises(TypeError):
        make_operation_tests(BASE, "_fixtures.NOT_AN_OP", tmp_path)


def test_operation_fixture_elevated_overrides_factory_default(tmp_path):
    write_cases(
        tmp_path,
        {
            "from_fixture": {
                "args": ["host1"],
                "kwargs": {"_sudo": True, "_env": {"A": "1"}},
                "elevated": True,
                "commands": ["sudo env A=1 echo host1"],
            },
            "default_unelev": {
                "args": ["host1"],
                "kwargs": {"_sudo": True, "_env": {"A": "1"}},
                "commands": ["echo host1"],
            },
        },
    )
    result = run(make_operation_tests(BASE, "_fixtures.sample_op", tmp_path))
    assert result.wasSuccessful(), result.failures or result.errors


def test_operation_fixture_elevated_disables_factory_true(tmp_path):
    write_cases(
        tmp_path,
        {
            "unelev": {
                "args": ["host1"],
                "kwargs": {"_sudo": True, "_env": {"A": "1"}},
                "elevated": False,
                "commands": ["echo host1"],
            },
        },
    )
    result = run(
        make_operation_tests(
            BASE,
            "_fixtures.sample_op",
            tmp_path,
            elevated=True,
        )
    )
    assert result.wasSuccessful(), result.failures or result.errors
