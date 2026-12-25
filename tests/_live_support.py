"""Offline test doubles and synthetic operations for live engine tests."""

from __future__ import annotations

import asyncio
import hashlib
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from reemote.commands import Command, StringCommand
from reemote.core import OpContext
from reemote.hosts import Host

OS_RELEASE = {
    "Ubuntu": "NAME=\"Ubuntu\"\nID=ubuntu\nID_LIKE=debian\n",
    "RedHat": "NAME=\"Red Hat Enterprise Linux\"\nID=rhel\nID_LIKE=\"fedora centos\"\n",
    "Alpine": "NAME=\"Alpine Linux\"\nID=alpine\n",
}


def make_entry(
    name: str = "h1",
    family: str = "Ubuntu",
    *,
    tags: list[str] | None = None,
    password: str | None = None,
    privilege_password: str | None = None,
    **conn_extra: Any,
) -> dict[str, Any]:
    connection: dict[str, Any] = {"address": "127.0.0.1", "username": "tester", **conn_extra}
    if password is not None:
        connection["password"] = password
    entry: dict[str, Any] = {
        "host": name,
        "family": family,
        "connection": connection,
        "tags": list(tags or []),
    }
    if privilege_password is not None:
        entry["privilege"] = {"sudo_password": privilege_password}
    return entry


class FakeConn:
    """Minimal stand-in for an open asyncssh connection."""

    def __init__(self):
        self.closed = False

    def is_closed(self) -> bool:
        return self.closed

    def close(self) -> None:
        self.closed = True

    async def wait_closed(self) -> None:
        return None

    async def run(self, *args, **kwargs):
        return SimpleNamespace(exit_status=0, stdout="", stderr="")


class SpyHost(Host):
    """Pure Host subclass overriding _run_shell/upload_file (real send_command path).

    Deliberately does NOT define ``execute_command`` so ``send_command`` takes
    the exact transport branch used on a real SSH machine.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ran_shells: list[str] = []
        self.uploads: list[tuple[bytes, str]] = []
        self.files: dict[str, str] = {}
        self.responder = None  # optional callable(shell) -> dict/SimpleNamespace/None
        self.before_shell = None  # optional callable(shell) -> None
        self.fail_substrings: list[str] = []
        self.hang_substrings: list[str] = []
        self.privilege_calls: list[tuple[str, dict[str, bool]]] = []
        self.closed_count = 0

    async def aclose(self) -> None:
        self.closed_count += 1
        await super().aclose()

    async def run_shell_privileged(self, shell: str, *, sudo=False, su=False, doas=False) -> str:
        self.privilege_calls.append((shell, {"sudo": sudo, "su": su, "doas": doas}))
        return await super().run_shell_privileged(shell, sudo=sudo, su=su, doas=doas)

    async def _run_shell(self, shell: str) -> Any:
        self.ran_shells.append(shell)
        if self.before_shell is not None:
            self.before_shell(shell)
        for needle in self.hang_substrings:
            if needle in shell:
                await asyncio.sleep(30)

        result: dict[str, Any] | None = None
        if self.responder is not None:
            result = self.responder(shell)
        if result is None:
            if any(needle in shell for needle in self.fail_substrings):
                result = {"exit_status": 1, "stdout": "", "stderr": f"simulated failure: {shell}"}
            elif shell == "true" or shell.startswith("true "):
                result = {"exit_status": 0, "stdout": "", "stderr": ""}
            elif shell == "cat /etc/os-release":
                result = {"exit_status": 0, "stdout": OS_RELEASE.get(self.family, "ID=ubuntu\n"), "stderr": ""}
            elif shell.startswith(("mkdir ", "chmod ", "rm -rf -- /tmp/reemote-live-")):
                result = {"exit_status": 0, "stdout": "", "stderr": ""}
            elif shell.startswith("command -v "):
                result = {"exit_status": 0, "stdout": f"/usr/bin/{shell.split()[-1]}\n", "stderr": ""}
            elif shell.startswith("sha1sum "):
                path = shlex.split(shell)[1]
                if path in self.files:
                    digest = hashlib.sha1(self.files[path].encode("utf-8")).hexdigest()
                    result = {"exit_status": 0, "stdout": f"{digest}  {path}\n", "stderr": ""}
                else:
                    result = {"exit_status": 1, "stdout": "", "stderr": "No such file"}
            elif shell.startswith("rm "):
                result = {"exit_status": 0, "stdout": "", "stderr": ""}
            else:
                result = {"exit_status": 0, "stdout": "", "stderr": ""}
        if isinstance(result, dict):
            return SimpleNamespace(
                exit_status=result.get("exit_status", 0),
                stdout=result.get("stdout", ""),
                stderr=result.get("stderr", ""),
            )
        return result

    async def upload_file(self, src, remote: str) -> None:
        src.seek(0)
        data = src.read()
        if isinstance(data, str):
            text = data
            data = data.encode("utf-8")
        else:
            text = data.decode("utf-8")
        self.uploads.append((data, remote))
        self.files[remote] = text


class ExecuteSeamHost(SpyHost):
    """Host double exposing ``execute_command`` (SimulatedHost branch of send_command)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.executed: list[tuple[Any, bool, bool, bool]] = []

    def execute_command(self, cmd: Command, *, sudo=False, su=False, doas=False) -> None:
        self.executed.append((cmd, sudo, su, doas))
        if hasattr(cmd, "dest") and hasattr(cmd, "src"):
            src = cmd.src
            src.seek(0)
            data = src.read()
            text = data.decode("utf-8") if isinstance(data, bytes) else data
            self.files[cmd.dest] = text


def load_simulated_host_class():
    """Import reemote's real SimulatedHost when a sibling checkout exists."""
    candidates = [
        Path(__file__).resolve().parents[2] / "reemote" / "tests",
        Path.home() / "reemote" / "tests",
    ]
    for folder in candidates:
        if (folder / "simulated_host.py").is_file():
            import importlib

            sys.path.insert(0, str(folder))
            try:
                module = importlib.import_module("simulated_host")
                return getattr(module, "SimulatedHost", None)
            except ImportError:
                return None
            finally:
                if sys.path[0] == str(folder):
                    sys.path.pop(0)
    return None


# ---------------------------------------------------------------------------
# Synthetic async-generator operations and facts with clean signatures.
# ---------------------------------------------------------------------------


class StateFact:
    @classmethod
    async def process(cls, host: Host, key: str = "value") -> Any:
        return getattr(host, "state_values", {}).get(key)


class ConstantInfoFact:
    @classmethod
    async def process(cls, host: Host) -> dict[str, Any]:
        out = await host.run_shell("probe info")
        return {"raw": out.strip(), "count": len(out.split())}


class BrokenFact:
    @classmethod
    async def process(cls, host: Host) -> None:
        raise RuntimeError("fact boom")


async def echo_op(ctx: OpContext, text: str = "hi", fail_flag: bool = False):
    if fail_flag:
        raise ValueError("bad input")
    ctx.changed = True
    ctx.reason = f"echo {text}"
    yield StringCommand(f"echo {text}")


async def noop_op(ctx: OpContext):
    ctx.changed = False
    ctx.reason = "already set"
    yield StringCommand("echo never-sent")


async def bad_changed_empty_op(ctx: OpContext):
    ctx.changed = True
    if False:
        yield StringCommand("never")


async def non_idempotent_op(ctx: OpContext, tag: str = "x"):
    ctx.changed = True
    yield StringCommand(f"touch {tag}")


async def state_write_op(ctx: OpContext, key: str = "value", value: str = "on"):
    current = await ctx.facts.get(StateFact, key)
    if current == value:
        ctx.changed = False
        ctx.reason = "unchanged"
        return
    ctx.changed = True
    ctx.reason = "state differs"
    yield StringCommand(f"set-state {key} {value}")


async def stream_echo_op(ctx: OpContext, src, dest: str):
    content = src.read()
    ctx.changed = True
    yield StringCommand(f"write {dest} {content}")


async def apply_fail_op(ctx: OpContext):
    ctx.changed = True
    yield StringCommand("apply-fail-cmd")


async def raise_custom_error_op(ctx: OpContext, mode: str = "value"):
    if mode == "key":
        raise KeyError("missing key")
    raise ValueError("custom failure message")
    yield  # pragma: no cover
