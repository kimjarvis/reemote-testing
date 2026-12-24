"""Tests for fact-result serialisation helpers."""

import enum
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from reemote_testing.util import _jsonable_key, _to_jsonable, json_default


@dataclass
class Info:
    a: int
    b: str


class Color(enum.Enum):
    RED = "red"


def test_jsonable_key_keeps_json_scalars():
    assert _jsonable_key("s") == "s"
    assert _jsonable_key(100) == 100
    assert _jsonable_key(True) is True
    assert _jsonable_key(None) is None


def test_jsonable_key_stringifies_tuple():
    assert _jsonable_key(("/", "user")) == '["/", "user"]'


def test_to_jsonable_expands_dataclass():
    assert _to_jsonable(Info(1, "x")) == {"a": 1, "b": "x"}


def test_to_jsonable_rewrites_tuple_keys():
    assert _to_jsonable({("a", "b"): 1}) == {'["a", "b"]': 1}


def test_to_jsonable_recurses_dataclass_values_under_tuple_keys():
    assert _to_jsonable({("/", "u"): Info(1, "x")}) == {'["/", "u"]': {"a": 1, "b": "x"}}


def test_to_jsonable_leaves_unknown_leaves_for_default():
    data = _to_jsonable({"s": {1, 2}})
    assert data == {"s": {1, 2}}


def test_json_default_serialises_dataclass():
    assert json_default(Info(1, "x")) == {"a": 1, "b": "x"}


def test_json_default_serialises_leaf_types():
    assert json_default({3, 1, 2}) == [1, 2, 3]
    assert json_default(datetime(2025, 1, 1)) == "2025-01-01T00:00:00"
    assert json_default(Color.RED) == "red"
    assert json_default(Path("/etc/hosts")) == "/etc/hosts"
    assert json_default(b"hi") == "hi"
    assert json_default(b"\xff") == "ff"


def test_full_pipeline_tuple_keyed_dataclass_dict():
    data = {("/", "user", "alice@pve"): Info(1, "x")}
    out = json.loads(json.dumps(_to_jsonable(data), default=json_default))
    assert out == {'["/", "user", "alice@pve"]': {"a": 1, "b": "x"}}
