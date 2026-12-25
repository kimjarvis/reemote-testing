"""Pytest-wide offline tripwire: unit tests must never open sockets."""

from __future__ import annotations

import asyncio
import socket

import pytest


@pytest.fixture(autouse=True)
def _no_network_sockets(monkeypatch):
    """Fail immediately if any test attempts DNS or socket/SSH connections."""

    def _forbidden(*args, **kwargs):
        raise AssertionError(f"network operation forbidden in offline tests: {args!r}")

    monkeypatch.setattr(socket, "create_connection", _forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", _forbidden)
    monkeypatch.setattr(socket.socket, "connect", _forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", _forbidden)
    monkeypatch.setattr(asyncio, "open_connection", _forbidden)

    import asyncssh

    monkeypatch.setattr(asyncssh, "connect", _forbidden)
    monkeypatch.setattr(asyncssh, "connect_reverse", _forbidden, raising=False)
    yield



@pytest.fixture(autouse=True)
def _reset_live_counters():
    from reemote_testing.live import LIVE_COUNTERS

    LIVE_COUNTERS.reset()
    yield
    LIVE_COUNTERS.reset()
