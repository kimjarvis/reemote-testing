"""Synthetic reemote-style facts and operations for harness tests."""

from __future__ import annotations

import datetime
import enum
from dataclasses import dataclass
from io import StringIO
from typing import Any

from reemote.commands import Command, StringCommand, TransferCommand, WaitCommand
from reemote.core import OpContext
from reemote.modules.files.files import PutCommand


class SampleFact:
    @classmethod
    def command(cls):
        return "echo sample"

    @classmethod
    async def process(cls, host):
        output = await host.run_shell(cls.command())
        return {"value": int(output.splitlines()[0])}


class ConstantFact:
    COMMAND = "echo constant"

    @classmethod
    async def process(cls, host):
        return await host.run_shell(cls.COMMAND)


class MultiProbeFact:
    COMMAND = "probe one"

    @classmethod
    async def process(cls, host):
        first = await host.run_shell("probe one")
        second = await host.run_shell("probe two")
        return {"first": first, "second": second}


class DynamicFact:
    @classmethod
    async def process(cls, host):
        return await host.run_shell("dynamic shell")


class ArgFact:
    @classmethod
    def command(cls, name):
        return f"check {name}"

    @classmethod
    async def process(cls, host, name: str):
        return await host.run_shell(cls.command(name))


class DefaultArgFact:
    @classmethod
    async def process(cls, host, path: str = "/tmp", limit: int | None = None):
        return [path, limit]


class Color(str, enum.Enum):
    RED = "red"
    BLUE = "blue"


@dataclass
class Opts:
    loud: bool | None = None
    tags: list[str] | None = None


async def sample_op(
    ctx: OpContext,
    name: str,
    color: Color | None = None,
    opts: Opts | None = None,
    present: bool = True,
    **kwargs: Any,
):
    if not present:
        ctx.reason = f"{name} is absent"
        return
    parts = ["echo", name]
    if color is not None:
        parts.append(color.value)
    if opts is not None and opts.loud:
        parts.append("--loud")
    if opts is not None and opts.tags:
        parts.append(",".join(opts.tags))
    ctx.changed = True
    yield StringCommand(" ".join(parts))


async def fact_op(ctx: OpContext, name: str):
    fact = await ctx.facts.get(SampleFact)
    ctx.changed = True
    yield StringCommand(f"echo {name} {fact['value']}")


async def bad_changed_op(ctx: OpContext):
    ctx.changed = True
    for _ in ():
        yield StringCommand("never")


async def silent_noop_op(ctx: OpContext):
    for _ in ():
        yield StringCommand("never")


async def failing_op(ctx: OpContext):
    for _ in ():
        yield StringCommand("never")
    raise ValueError("boom")


async def elevated_op(ctx: OpContext):
    ctx.changed = True
    yield StringCommand("echo hi")


async def family_op(ctx: OpContext):
    ctx.changed = True
    yield StringCommand(f"echo {ctx.host.family}")


async def time_op(ctx: OpContext):
    ctx.changed = True
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d")
    yield StringCommand(f"echo {stamp}")


async def transfer_op(ctx: OpContext):
    ctx.changed = True
    yield PutCommand(StringIO("hello\n"), "/srv/app.conf")


async def wait_op(ctx: OpContext):
    ctx.changed = True
    yield SampleWait()


@dataclass(frozen=True)
class SampleTransfer(TransferCommand):
    src: Any
    dest: str


@dataclass(frozen=True)
class SampleWait(WaitCommand):
    note: str = "waited"


@dataclass(frozen=True)
class UnregisteredShell(Command):
    text: str

    def shell(self) -> str:
        return self.text


NOT_AN_OP = object()
