"""Tests for command descriptor normalization."""

from io import StringIO

import pytest
from reemote.commands import StringCommand
from reemote.core import OpContext
from reemote.modules.files.files import PutCommand

from reemote_testing import util
from tests._fixtures import SampleTransfer, SampleWait, UnregisteredShell


def test_string_command_becomes_plain_string():
    assert util.parse_commands([StringCommand("echo hi")]) == ["echo hi"]


def test_raw_string_is_wrapped_and_stripped():
    assert util.parse_commands(["  echo hi  "]) == ["echo hi"]


def test_multiple_commands_preserve_order():
    cmds = [StringCommand("pct destroy 150"), StringCommand("pct create 150")]
    assert util.parse_commands(cmds) == ["pct destroy 150", "pct create 150"]


def test_put_command_normalizes():
    result = util.parse_commands([PutCommand(StringIO("hello\n"), "/srv/app.conf")])
    assert result == [["upload", "hello\n", "/srv/app.conf"]]


def test_put_command_rewinds_stream():
    src = StringIO("hello")
    src.read(2)
    result = util.parse_commands([PutCommand(src, "/srv/app.conf")])
    assert result == [["upload", "hello", "/srv/app.conf"]]


def test_generic_transfer_command_field_dict():
    result = util.parse_commands([SampleTransfer(StringIO("abc"), "/x")])
    assert result == [
        {
            "command_type": "SampleTransfer",
            "src": {"stream": "StringIO", "content": "abc"},
            "dest": "/x",
        }
    ]


def test_wait_command_normalizes():
    assert util.parse_commands([SampleWait()]) == [{"wait": "SampleWait"}]


def test_unregistered_shell_descriptor():
    assert util.parse_commands([UnregisteredShell("echo x")]) == ["echo x"]


def test_non_command_raises_type_error():
    with pytest.raises(TypeError):
        util.parse_commands([object()])


def test_elevated_shell_uses_command_shell():
    host = util.FixtureHost()
    ctx = OpContext(host=host, facts=util.FixtureFactCache(host), sudo=True)
    result = util.parse_commands(
        [StringCommand("echo hi")],
        ctx=ctx,
        env={"A": "1"},
        elevated=True,
    )
    assert result == ["sudo env A=1 echo hi"]


def test_elevated_keeps_transfer_normalized():
    host = util.FixtureHost()
    ctx = OpContext(host=host, facts=util.FixtureFactCache(host), sudo=True)
    result = util.parse_commands(
        [PutCommand(StringIO("hi"), "/x")],
        ctx=ctx,
        env={"A": "1"},
        elevated=True,
    )
    assert result == [["upload", "hi", "/x"]]
