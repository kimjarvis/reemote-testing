"""Generate operation tests from YAML/JSON fixtures."""

from __future__ import annotations

import asyncio
import inspect
import platform
import re
from collections.abc import Iterable
from importlib import import_module
from inspect import Parameter, signature
from pathlib import Path
from typing import Any
from unittest import TestCase

from freezegun import freeze_time
from reemote.core import OpContext

from . import util
from .testgen import TestGenerator

PLATFORM_NAME = platform.system()

_DROPPED_GLOBAL_KEYS = ("_sudo", "_su", "_doas", "_env")


def make_operation_tests(
    base_import_path: str,
    operation_path: str,
    tests_folder: Path,
    *,
    target_name: str | None = None,
    family: str = "Ubuntu",
    allowed_dropped_kwargs: Iterable[str] = (),
    elevated: bool = False,
    time: str | None = None,
) -> type[TestCase]:
    module_name, op_name = (target_name or operation_path).rsplit(".", 1)
    module = import_module(f"{base_import_path}.{module_name}")
    op_func = getattr(module, op_name)
    if not inspect.isasyncgenfunction(op_func):
        raise TypeError(
            f"{base_import_path}.{module_name}.{op_name} is not an async generator "
            f"operation (got {type(op_func).__name__})"
        )

    safe_name = re.sub(r"\W", "_", operation_path)
    allowed_dropped = set(allowed_dropped_kwargs)

    class TestTests(
        TestCase,
        metaclass=TestGenerator,
        tests_dir=tests_folder,
        test_prefix=f"test_{safe_name}_",
        test_method="_test",
    ):
        maxDiff = None

        def _test(self, test_name, test_data):
            if (
                "require_platform" in test_data
                and PLATFORM_NAME not in test_data["require_platform"]
            ):
                return

            effective_time = test_data.get("time", time)
            if effective_time is not None:
                with freeze_time(effective_time):
                    asyncio.run(self._run_case(test_name, test_data))
            else:
                asyncio.run(self._run_case(test_name, test_data))

        async def _run_case(
            self,
            test_name,
            test_data,
            op_func=op_func,
            host_family=family,
        ):
            fam = test_data.get("family", host_family)
            host = util.FixtureHost(family=fam)
            fact_cache = util.FixtureFactCache(
                host, facts=test_data.get("facts", {})
            )

            sudo = False
            su = False
            doas = False
            env = None
            dropped = 0

            raw_kwargs = util.parse_value(test_data.get("kwargs", {}))
            op_kwargs: dict[str, Any] = {}
            for key, value in raw_kwargs.items():
                if key == "_sudo":
                    sudo = bool(value)
                    continue
                if key == "_su":
                    su = bool(value)
                    continue
                if key == "_doas":
                    doas = bool(value)
                    continue
                if key == "_env":
                    env = value
                    continue
                if key in allowed_dropped:
                    dropped += 1
                    continue
                op_kwargs[key] = value

            sig = signature(op_func)
            named_params = {
                name
                for name, param in sig.parameters.items()
                if name != "ctx"
                and param.kind
                not in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD)
            }
            for key in op_kwargs:
                if key not in named_params:
                    raise TypeError(
                        f"Unknown fixture kwarg {key!r} for "
                        f"{op_func.__module__}.{op_func.__name__} "
                        f"in test {test_name!r}"
                    )

            args = util.parse_value(test_data.get("args", []))
            args, op_kwargs = util.coerce_operation_arguments(
                op_func, args, op_kwargs
            )

            ctx = OpContext(
                host=host,
                facts=fact_cache,
                sudo=sudo,
                su=su,
                doas=doas,
                planning=False,
            )

            module = import_module(op_func.__module__)
            allowed_exception = test_data.get("exception")
            with util.patch_files(test_data.get("local_files", {}), module=module):
                try:

                    async def _collect():
                        return [cmd async for cmd in op_func(ctx, *args, **op_kwargs)]

                    output_commands = await _collect()
                except Exception as e:
                    if allowed_exception:
                        allowed_names = allowed_exception.get("names")
                        if not allowed_names:
                            allowed_names = [allowed_exception["name"]]
                        if e.__class__.__name__ not in allowed_names:
                            print("Wrong exception raised!")
                            raise
                        assert str(e) == allowed_exception["message"]
                        return
                    raise

            commands = util.parse_commands(
                output_commands,
                ctx=ctx,
                env=env,
                elevated=elevated,
            )
            util.assert_commands(commands, test_data["commands"])

            if not commands:
                assert not ctx.changed, (
                    f"Operation {op_func.__name__} yielded no commands but set "
                    f"changed=True (reason={ctx.reason!r})"
                )

            if "reason" in test_data:
                assert ctx.reason == test_data["reason"]
            else:
                noop_description = test_data.get("noop_description")
                if noop_description is not None:
                    assert ctx.reason == noop_description
                elif not commands and test_data.get("require_reason"):
                    assert ctx.reason, "no reason was set on the operation context"

    TestTests.__name__ = f"TestOp_{safe_name}"
    return TestTests
