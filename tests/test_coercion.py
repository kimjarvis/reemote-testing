"""Tests for enum/dataclass argument coercion."""

import enum
from dataclasses import dataclass

import pytest

from reemote_testing.util import _coerce_value, coerce_operation_arguments


class Arch(str, enum.Enum):
    AMD64 = "amd64"
    ARM64 = "arm64"


class Proto(str, enum.Enum):
    TCP = "tcp"
    UDP = "udp"


@dataclass
class Net:
    name: str
    tag: int | None = None


@dataclass
class Feat:
    nesting: bool | None = None
    mount: list[str] | None = None


def test_enum_value_is_constructed():
    assert _coerce_value("amd64", Arch) is Arch.AMD64


def test_optional_enum():
    assert _coerce_value("arm64", Arch | None) is Arch.ARM64


def test_invalid_enum_value_is_left_unchanged():
    assert _coerce_value("sparc", Arch) == "sparc"


def test_none_passes_through():
    assert _coerce_value(None, Arch | None) is None


def test_union_with_str_keeps_the_string():
    result = _coerce_value("tcp", Proto | str)
    assert result == "tcp"
    assert type(result) is str
    assert not isinstance(result, Proto)


def test_dataclass_is_built():
    assert _coerce_value({"name": "eth0", "tag": 5}, Net) == Net("eth0", 5)


def test_dataclass_uses_defaults_for_missing_fields():
    assert _coerce_value({"name": "eth0"}, Net) == Net("eth0", None)


def test_dataclass_with_list_field():
    assert _coerce_value({"nesting": True, "mount": ["nfs", "cifs"]}, Feat) == Feat(
        nesting=True, mount=["nfs", "cifs"]
    )


def test_dict_values_are_coerced_first_matching_union_member():
    result = _coerce_value({"0": {"name": "eth0"}}, dict[int, Net] | list[Net] | None)
    assert result == {"0": Net("eth0")}
    assert isinstance(result["0"], Net)


def test_list_items_are_coerced():
    result = _coerce_value([{"name": "eth0"}, {"name": "eth1", "tag": 9}], list[Net])
    assert result == [Net("eth0"), Net("eth1", 9)]


def test_tuple_and_set_items_are_coerced():
    assert _coerce_value([{"name": "eth0"}], tuple[Net, ...]) == (Net("eth0"),)
    assert _coerce_value(["amd64", "arm64"], set[Arch]) == {Arch.AMD64, Arch.ARM64}


def test_plain_values_untouched():
    assert _coerce_value("hello", str) == "hello"
    assert _coerce_value(5, int) == 5


def op_positional(ctx, a: Arch, b: int, present: bool = True):
    pass


def op_kwargs(ctx, name, color: Arch | None = None, feat: Feat | None = None):
    pass


def op_plain(ctx, name: str, count: int):
    pass


def op_unresolved(ctx, x: "NopeNotARealType", y=1):  # noqa: F821 - intentional
    pass


def test_positional_enum_arg_is_coerced_by_signature():
    args, kwargs = coerce_operation_arguments(op_positional, ["amd64", 3], {})
    assert args == [Arch.AMD64, 3]
    assert kwargs == {}


def test_keyword_enum_and_dataclass_are_coerced():
    args, kwargs = coerce_operation_arguments(
        op_kwargs, ["n"], {"color": "arm64", "feat": {"nesting": True}}
    )
    assert args == ["n"]
    assert kwargs == {"color": Arch.ARM64, "feat": Feat(nesting=True)}


def test_plain_signature_is_untouched():
    args, kwargs = coerce_operation_arguments(op_plain, ["n"], {"count": 2})
    assert (args, kwargs) == (["n"], {"count": 2})


def test_unresolvable_hints_fall_back_to_inputs():
    args, kwargs = coerce_operation_arguments(op_unresolved, ["a"], {"y": 2})
    assert (args, kwargs) == (["a"], {"y": 2})


def test_extra_positional_args_raise():
    with pytest.raises(TypeError):
        coerce_operation_arguments(op_plain, ["n", 2, "extra"], {})
