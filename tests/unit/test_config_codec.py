"""Unit tests of `ConfigCodec`: encoding by runtime type, decoding by annotation."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from numbers import Real
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest

from pystuds import ConfigCodec, field_outside_identity


class Color(Enum):
    RED = 1
    BLUE = 2


@dataclass(frozen=True)
class Inner:
    amount: float = 1.0


@dataclass(frozen=True)
class OtherInner:
    count: int = 2


@dataclass(frozen=True)
class Outer:
    inner: Inner = Inner()
    note: str = field_outside_identity(default="")
    derived: float = field(default=0.0, init=False)


@dataclass(frozen=True)
class Holder:
    anything: Any = None
    scalar: float = 0.0
    flag: bool = False
    path: Path = Path()
    color: Color = Color.RED
    mode: Literal["a", "b"] = "a"
    optional: int | None = None
    sequence: tuple[int, ...] = ()
    pair: tuple[int, str] = (0, "")
    items: list[float] = field(default_factory=list)
    mapping: dict[str, int] = field(default_factory=dict)
    either: Inner | OtherInner = Inner()
    number: int | float = 0
    float_first: float | int = 0


# ==================================================================================================
@pytest.mark.parametrize("value", [None, True, 3, 1.5, "text"])
def test_encode_keeps_json_primitives(value: object) -> None:
    assert ConfigCodec.encode(value) == value


# --------------------------------------------------------------------------------------------------
def test_encode_turns_negative_zero_into_zero() -> None:
    encoded = ConfigCodec.encode(-0.0)

    assert str(encoded) == "0.0"


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_encode_rejects_non_finite_numbers(value: float) -> None:
    with pytest.raises(ValueError, match="non-finite"):
        ConfigCodec.encode(value)


# --------------------------------------------------------------------------------------------------
def test_encode_turns_path_enum_and_sequences_into_json_types() -> None:
    assert ConfigCodec.encode(Path("a/b")) == "a/b"
    assert ConfigCodec.encode(Color.BLUE) == "BLUE"
    assert ConfigCodec.encode((1, [2, 3])) == [1, [2, 3]]
    assert ConfigCodec.encode({"x": (1, 2)}) == {"x": [1, 2]}


# --------------------------------------------------------------------------------------------------
def test_encode_turns_numpy_scalars_into_python_numbers() -> None:
    encoded = ConfigCodec.encode(np.float32(0.5))

    assert encoded == 0.5
    assert type(encoded) is float


# --------------------------------------------------------------------------------------------------
def test_encode_rejects_arrays_and_unsupported_types() -> None:
    with pytest.raises(TypeError, match="ndarray"):
        ConfigCodec.encode(np.zeros(2))
    with pytest.raises(TypeError, match="set"):
        ConfigCodec.encode({1, 2})


# --------------------------------------------------------------------------------------------------
def test_encode_rejects_dicts_with_non_string_keys() -> None:
    with pytest.raises(TypeError, match="keys"):
        ConfigCodec.encode({1: "a"})


# --------------------------------------------------------------------------------------------------
def test_encode_tags_dataclasses_with_their_class_name() -> None:
    encoded = ConfigCodec.encode(Outer(inner=Inner(2.0), note="n"))

    assert encoded == {
        "__type__": "Outer",
        "inner": {"__type__": "Inner", "amount": 2.0},
        "note": "n",
    }


# --------------------------------------------------------------------------------------------------
def test_encode_leaves_out_fields_outside_the_identity_on_request() -> None:
    encoded = ConfigCodec.encode(Outer(note="n"), identity_only=True)

    assert "note" not in encoded
    assert "inner" in encoded


# --------------------------------------------------------------------------------------------------
def test_encode_applies_identity_only_to_nested_dataclasses() -> None:
    @dataclass(frozen=True)
    class Wrapper:
        outer: Outer = Outer(note="n")

    encoded = ConfigCodec.encode(Wrapper(), identity_only=True)

    assert "note" not in encoded["outer"]


# ==================================================================================================
def test_decode_coerces_integers_into_float_fields() -> None:
    decoded = ConfigCodec.decode(3, float)

    assert decoded == 3.0
    assert type(decoded) is float


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("value", [3, 1.5])
def test_decode_keeps_numbers_of_real_fields_unchanged(value: float) -> None:
    decoded = ConfigCodec.decode(value, Real)

    assert decoded == value
    assert type(decoded) is type(value)


# --------------------------------------------------------------------------------------------------
def test_decode_rejects_booleans_for_real_fields() -> None:
    with pytest.raises(TypeError):
        ConfigCodec.decode(True, Real)


# --------------------------------------------------------------------------------------------------
def test_decode_rejects_booleans_for_float_fields() -> None:
    with pytest.raises(TypeError):
        ConfigCodec.decode(True, float)


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(("value", "annotation"), [(1.5, int), (1, str), ("1", int), (1, bool)])
def test_decode_rejects_values_of_the_wrong_primitive_type(value: object, annotation: type) -> None:
    with pytest.raises(TypeError, match="Cannot decode"):
        ConfigCodec.decode(value, annotation)


# --------------------------------------------------------------------------------------------------
def test_decode_passes_values_through_for_any() -> None:
    assert ConfigCodec.decode({"free": [1]}, Any) == {"free": [1]}


# --------------------------------------------------------------------------------------------------
def test_decode_builds_paths_and_enums() -> None:
    assert ConfigCodec.decode("a/b", Path) == Path("a/b")
    assert ConfigCodec.decode("BLUE", Color) is Color.BLUE


# --------------------------------------------------------------------------------------------------
def test_decode_rejects_unknown_enum_members() -> None:
    with pytest.raises(ValueError, match="not a member of Color"):
        ConfigCodec.decode("GREEN", Color)


# --------------------------------------------------------------------------------------------------
def test_decode_accepts_only_the_values_of_a_literal() -> None:
    assert ConfigCodec.decode("b", Literal["a", "b"]) == "b"
    with pytest.raises(ValueError, match="not one of"):
        ConfigCodec.decode("c", Literal["a", "b"])


# --------------------------------------------------------------------------------------------------
def test_decode_builds_variable_and_fixed_length_tuples() -> None:
    assert ConfigCodec.decode([1, 2, 3], tuple[int, ...]) == (1, 2, 3)
    assert ConfigCodec.decode([1, "a"], tuple[int, str]) == (1, "a")


# --------------------------------------------------------------------------------------------------
def test_decode_rejects_fixed_tuples_of_the_wrong_length() -> None:
    with pytest.raises(ValueError):
        ConfigCodec.decode([1], tuple[int, str])


# --------------------------------------------------------------------------------------------------
def test_decode_builds_lists_and_dicts_with_coercion_of_their_items() -> None:
    assert ConfigCodec.decode([1, 2], list[float]) == [1.0, 2.0]
    assert ConfigCodec.decode({"a": 1}, dict[str, float]) == {"a": 1.0}


# --------------------------------------------------------------------------------------------------
def test_decode_chooses_none_for_optional_annotations() -> None:
    assert ConfigCodec.decode(None, int | None) is None
    assert ConfigCodec.decode(4, int | None) == 4


# --------------------------------------------------------------------------------------------------
def test_decode_rejects_none_where_it_is_not_allowed() -> None:
    with pytest.raises(ValueError, match="None is not allowed"):
        ConfigCodec.decode(None, int | str)


# --------------------------------------------------------------------------------------------------
def test_decode_tries_union_members_in_the_order_of_the_annotation() -> None:
    int_first = ConfigCodec.decode(3, int | float)
    float_first = ConfigCodec.decode(3, float | int)

    assert type(int_first) is int
    assert type(float_first) is float


# --------------------------------------------------------------------------------------------------
def test_decode_rejects_values_that_no_union_member_accepts() -> None:
    with pytest.raises(ValueError, match="any of"):
        ConfigCodec.decode([1], int | str)


# --------------------------------------------------------------------------------------------------
def test_decode_chooses_the_dataclass_of_a_union_by_its_type_tag() -> None:
    decoded = ConfigCodec.decode({"__type__": "OtherInner", "count": 5}, Inner | OtherInner)

    assert decoded == OtherInner(5)


# --------------------------------------------------------------------------------------------------
def test_decode_rejects_a_type_tag_that_is_not_a_member_of_the_union() -> None:
    with pytest.raises(ValueError, match="need 1"):
        ConfigCodec.decode({"__type__": "Missing"}, Inner | OtherInner)


# ==================================================================================================
def test_decode_dataclass_rebuilds_what_encode_wrote() -> None:
    holder = Holder(
        anything={"x": 1},
        scalar=2.5,
        flag=True,
        path=Path("p/q"),
        color=Color.BLUE,
        mode="b",
        optional=3,
        sequence=(1, 2),
        pair=(4, "x"),
        items=[0.5],
        mapping={"k": 1},
        either=OtherInner(7),
        number=2,
        float_first=2.0,
    )

    decoded = ConfigCodec.decode_dataclass(ConfigCodec.encode(holder), Holder)

    assert decoded == holder


# --------------------------------------------------------------------------------------------------
def test_decode_dataclass_uses_defaults_for_entries_that_are_missing() -> None:
    decoded = ConfigCodec.decode_dataclass({"__type__": "Inner"}, Inner)

    assert decoded == Inner()


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("data", [[1], "Inner", {"amount": 1.0}, {"__type__": "Outer"}])
def test_decode_dataclass_rejects_data_of_another_shape_or_type(data: object) -> None:
    with pytest.raises(ValueError, match="Expected a Inner entry"):
        ConfigCodec.decode_dataclass(data, Inner)


# --------------------------------------------------------------------------------------------------
def test_decode_dataclass_rejects_unknown_fields_by_default() -> None:
    with pytest.raises(ValueError, match="no fields"):
        ConfigCodec.decode_dataclass({"__type__": "Inner", "gone": 1}, Inner)


# --------------------------------------------------------------------------------------------------
def test_decode_dataclass_can_drop_unknown_fields_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    data = {"__type__": "Inner", "amount": 2.0, "gone": 1}

    with caplog.at_level(logging.WARNING):
        decoded = ConfigCodec.decode_dataclass(data, Inner, ignore_unknown_fields=True)

    assert decoded == Inner(2.0)
    assert "gone" in caplog.text


# --------------------------------------------------------------------------------------------------
def test_decode_dataclass_drops_unknown_fields_of_nested_dataclasses() -> None:
    data = {"__type__": "Outer", "inner": {"__type__": "Inner", "amount": 2.0, "gone": 1}}

    decoded = ConfigCodec.decode_dataclass(data, Outer, ignore_unknown_fields=True)

    assert decoded.inner == Inner(2.0)


# --------------------------------------------------------------------------------------------------
def test_decode_dataclass_ignores_fields_that_are_not_init_parameters() -> None:
    encoded = ConfigCodec.encode(Outer())

    assert "derived" not in encoded


# --------------------------------------------------------------------------------------------------
def test_decode_skips_dataclass_members_when_a_union_value_is_not_tagged() -> None:
    assert ConfigCodec.decode(3, Inner | int) == 3


# --------------------------------------------------------------------------------------------------
def test_decode_requires_exact_container_annotations() -> None:
    with pytest.raises(TypeError, match="Cannot decode"):
        ConfigCodec.decode([1, 2], Sequence[int])
