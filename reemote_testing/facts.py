"""Generate fact tests from YAML/JSON fixtures."""

from __future__ import annotations

import asyncio
import json
import re
import warnings
from collections.abc import Callable
from importlib import import_module
from inspect import signature
from pathlib import Path
from typing import Any
from unittest import TestCase

from freezegun import freeze_time

from . import util
from .testgen import TestGenerator


def _make_command(
    command_attribute: str | Callable[..., str],
    args: dict[str, Any] | list[Any] | Any,
) -> str:
    if callable(command_attribute):
        if isinstance(args, dict):
            return command_attribute(**args)
        if not isinstance(args, list):
            args = [args]
        return command_attribute(*args)
    return command_attribute


def _split_args(test_data: dict[str, Any]) -> tuple[list[Any], dict[str, Any]]:
    arg = test_data.get("arg", [])
    if isinstance(arg, dict):
        return [], arg
    if isinstance(arg, list):
        return arg, {}
    return [arg], {}


def _process_call_signature(fact_cls):
    sig = signature(fact_cls.process)
    params = list(sig.parameters.values())
    if params and params[0].name == "host":
        params = params[1:]
    return sig.replace(parameters=params)


def _primary_command(fact_cls, arg: Any) -> str | None:
    """Primary command for a fact class given its fixture 'arg' value."""
    command_attr = getattr(fact_cls, "command", None)
    if callable(command_attr):
        return _make_command(command_attr, arg)
    if isinstance(getattr(fact_cls, "COMMAND", None), str):
        return fact_cls.COMMAND
    return None


def _output_stdout(output: Any) -> str:
    if isinstance(output, list):
        return "\n".join(str(item) for item in output)
    if output is None:
        return ""
    if isinstance(output, str):
        return output
    return str(output)


def make_fact_tests(
    base_import_path: str,
    fact_path: str,
    tests_folder: Path,
    *,
    target_name: str | None = None,
    family: str = "Ubuntu",
) -> type[TestCase]:
    module_name, fact_name = (target_name or fact_path).rsplit(".", 1)
    module = import_module(f"{base_import_path}.{module_name}")
    fact_cls = getattr(module, fact_name)

    safe_name = re.sub(r"\W", "_", fact_path)

    class TestTests(
        TestCase,
        metaclass=TestGenerator,
        tests_dir=tests_folder,
        test_prefix=f"test_{safe_name}_",
        test_method="_test",
    ):
        maxDiff = None

        def _test(self, test_name, test_data):
            with freeze_time("2025-01-01"):
                asyncio.run(self._run_case(test_name, test_data))

        async def _run_case(
            self,
            test_name,
            test_data,
            fact_cls=fact_cls,
            host_family=family,
        ):
            pos, kw = _split_args(test_data)
            _process_call_signature(fact_cls).bind_partial(*pos, **kw)

            computed_command = _primary_command(fact_cls, test_data.get("arg", []))

            if "command" in test_data:
                if computed_command is not None:
                    assert computed_command == test_data["command"]
            else:
                warnings.warn(
                    f'No command set for test: {test_name} (got "{computed_command}")',
                )

            host = util.FixtureHost(family=host_family)
            primary_command = (
                computed_command
                if computed_command is not None
                else test_data.get("command")
            )
            if primary_command is not None:
                host.shell_results[primary_command] = util.normalize_shell_record(
                    {
                        "exit_status": test_data.get("exit_status", 0),
                        "stdout": _output_stdout(test_data.get("output", [])),
                        "stderr": test_data.get("stderr", ""),
                    }
                )
            for shell, record in (test_data.get("shell_results") or {}).items():
                host.shell_results[shell] = util.normalize_shell_record(record)

            data = await fact_cls.process(host, *pos, **kw)

            if primary_command is not None and host.ran_shells:
                assert host.ran_shells[0] == primary_command, (
                    f"Fact ran {host.ran_shells[0]!r} instead of {primary_command!r}"
                )

            data = util.json_roundtrip(data)
            try:
                assert data == test_data["fact"]
            except AssertionError:
                print()
                print("--> GOT:\n", json.dumps(data, indent=4, default=util.json_default))
                print(
                    "--> WANT:",
                    json.dumps(
                        test_data["fact"],
                        indent=4,
                        default=util.json_default,
                    ),
                )
                raise

    TestTests.__name__ = f"TestFact_{safe_name}"
    return TestTests
