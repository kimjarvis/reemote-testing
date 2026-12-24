"""Tests for FixtureHost, FixtureFactCache and fact key resolution."""

import asyncio
from datetime import datetime

import pytest
from reemote.modules.server.server import Locales

from reemote_testing import util
from tests._fixtures import (
    ArgFact,
    DefaultArgFact,
    SampleFact,
)


def _get(cache, fact_cls, *args, **kwargs):
    return asyncio.run(cache.get(fact_cls, *args, **kwargs))


def test_shell_results_normalize_string_list_dict():
    host = util.FixtureHost(
        shell_results={
            "a": "out",
            "b": ["1", "2"],
            "c": {"stdout": ["x", "y"], "exit_status": 2, "stderr": "err"},
        }
    )
    assert host.shell_results["a"] == {
        "exit_status": 0,
        "stdout": "out",
        "stderr": "",
    }
    assert host.shell_results["b"]["stdout"] == "1\n2"
    assert host.shell_results["c"] == {
        "exit_status": 2,
        "stdout": "x\ny",
        "stderr": "err",
    }


def test_run_shell_records_and_returns_result():
    host = util.FixtureHost(shell_results={"echo hi": {"stdout": "hi"}})
    result = asyncio.run(host._run_shell("echo hi"))
    assert result.stdout == "hi"
    assert result.exit_status == 0
    assert result.stderr == ""
    assert host.ran_shells == ["echo hi"]


def test_unseeded_shell_raises_with_shell_text():
    host = util.FixtureHost()
    with pytest.raises(util.UnseededShellError) as excinfo:
        asyncio.run(host._run_shell("missing command"))
    assert "missing command" in str(excinfo.value)


def test_seed_shell_helper():
    host = util.FixtureHost()
    host.seed_shell("cmd", stdout=["a", "b"], exit_status=1, stderr="bad")
    assert host.shell_results["cmd"] == {
        "exit_status": 1,
        "stdout": "a\nb",
        "stderr": "bad",
    }


def test_privilege_method_defaults_and_override():
    assert asyncio.run(util.FixtureHost().privilege_method()) == "sudo"
    host = util.FixtureHost(privilege={"method": "doas"}, family="Alpine")
    assert asyncio.run(host.privilege_method()) == "doas"
    assert host.family == "Alpine"
    assert host.privilege == {"method": "doas"}


def test_fixture_host_has_no_fact_seam_attributes():
    host = util.FixtureHost()
    for seam in ("file_stats", "locales", "packages", "links", "remote_files"):
        assert getattr(host, seam, None) is None


def test_fact_cache_returns_plain_parsed_values():
    host = util.FixtureHost()
    cache = util.FixtureFactCache(
        host,
        facts={
            "_fixtures.SampleFact": {
                "when": "datetime:2025-01-02T03:04:05",
                "value": 7,
            }
        },
    )
    result = _get(cache, SampleFact)
    assert result == {"when": datetime(2025, 1, 2, 3, 4, 5), "value": 7}
    assert type(result) is dict


def test_fact_cache_resolves_positional_and_keyword_args():
    host = util.FixtureHost()
    cache = util.FixtureFactCache(
        host,
        facts={"_fixtures.ArgFact": {"name=web": {"status": "running"}}},
    )
    assert _get(cache, ArgFact, "web") == {"status": "running"}
    assert _get(cache, ArgFact, name="web") == {"status": "running"}


def test_fact_cache_includes_defaults_in_key():
    host = util.FixtureHost()
    cache = util.FixtureFactCache(
        host,
        facts={"_fixtures.DefaultArgFact": {"limit=None, path=/var": "ok"}},
    )
    assert _get(cache, DefaultArgFact, path="/var") == "ok"


def test_fact_cache_no_arg_returns_bare_value():
    host = util.FixtureHost()
    cache = util.FixtureFactCache(
        host,
        facts={"_fixtures.DefaultArgFact": "bare"},
    )
    assert _get(cache, DefaultArgFact) == "bare"


def test_fact_cache_uses_reemote_module_namespace():
    host = util.FixtureHost()
    cache = util.FixtureFactCache(
        host,
        facts={"server.Locales": ["C", "C.UTF-8"]},
    )
    assert _get(cache, Locales) == ["C", "C.UTF-8"]


def test_fact_cache_caches_result():
    host = util.FixtureHost()
    cache = util.FixtureFactCache(host, facts={"server.Locales": ["C"]})
    first = _get(cache, Locales)
    second = _get(cache, Locales)
    assert first is second
    assert len(cache._data) == 1


def test_fact_cache_missing_fact_raises():
    host = util.FixtureHost()
    cache = util.FixtureFactCache(host, facts={})
    with pytest.raises(KeyError) as excinfo:
        _get(cache, SampleFact)
    assert "Missing test fact: _fixtures.SampleFact" in str(excinfo.value)


def test_fact_cache_missing_arg_key_raises():
    host = util.FixtureHost()
    cache = util.FixtureFactCache(
        host,
        facts={"_fixtures.ArgFact": {"name=other": {"status": "idle"}}},
    )
    with pytest.raises(KeyError):
        _get(cache, ArgFact, "web")


def test_fact_cache_composite_key_precedes_bare_fact_entry():
    host = util.FixtureHost()
    for composite_key in (
        "_fixtures.ArgFact name=web",
        ("_fixtures.ArgFact", "name=web"),
    ):
        cache = util.FixtureFactCache(
            host,
            facts={
                composite_key: {"status": "exact"},
                "_fixtures.ArgFact": {"name=web": {"status": "nested"}},
            },
        )
        assert _get(cache, ArgFact, "web") == {"status": "exact"}


def test_fact_cache_arg_call_falls_back_to_bare_value_dict_or_dict():
    host = util.FixtureHost()
    cache = util.FixtureFactCache(
        host,
        facts={
            "_fixtures.ArgFact": {"status": "running"},
            "_fixtures.DefaultArgFact": {"empty": {}},
        },
    )
    assert _get(cache, ArgFact, "web") == {"status": "running"}
    assert _get(cache, DefaultArgFact, path="/var", limit=5) == {"empty": {}}


def test_fact_cache_empty_dict_returns_empty_dict_value():
    host = util.FixtureHost()
    cache = util.FixtureFactCache(
        host,
        facts={"_fixtures.ArgFact": {}},
    )
    assert _get(cache, ArgFact, "web") == {}


def test_fact_cache_defaults_key_consistent_with_and_without_explicit_args():
    host = util.FixtureHost()
    cache = util.FixtureFactCache(
        host,
        facts={"_fixtures.DefaultArgFact": {"limit=None, path=/tmp": "default"}},
    )
    assert _get(cache, DefaultArgFact) == "default"
    assert _get(cache, DefaultArgFact, path="/tmp") == "default"
