"""Unit tests of `RunConfig`: JSON form, run id, overrides and description."""

import dataclasses
import hashlib
from pathlib import Path

import pytest

from tests.helpers import GridConfig, ToyConfig

# A change of a run id orphans the results of every study that was created before it. These
# values are pinned: update them only if a change of the identity is intended, and say so in the
# commit message.
GOLDEN_RUN_IDS = {
    "default": (ToyConfig(), "701ee948"),
    "other_value": (ToyConfig(value=2.5), "543a6195"),
    "nested": (ToyConfig(grid=GridConfig(size=5, spacing=0.5)), "3502440c"),
    "with_path": (ToyConfig(data_file=Path("data/in.txt")), "b0073fec"),
}


# ==================================================================================================
@pytest.mark.parametrize("name", GOLDEN_RUN_IDS)
def test_run_id_matches_the_pinned_value(name: str) -> None:
    config, expected_run_id = GOLDEN_RUN_IDS[name]

    assert config.run_id == expected_run_id


# --------------------------------------------------------------------------------------------------
def test_run_id_is_the_hash_of_the_canonical_identity_json() -> None:
    canonical_json = (
        '{"__type__":"ToyConfig","data_file":null,'
        '"grid":{"__type__":"GridConfig","size":3,"spacing":1.0},"value":1.0}'
    )

    assert ToyConfig().run_id == hashlib.sha256(canonical_json.encode()).hexdigest()[:8]


# --------------------------------------------------------------------------------------------------
def test_run_id_has_eight_hexadecimal_digits() -> None:
    run_id = ToyConfig().run_id

    assert len(run_id) == 8
    int(run_id, 16)


# --------------------------------------------------------------------------------------------------
def test_run_id_is_equal_for_equal_configurations() -> None:
    assert ToyConfig(value=2.0).run_id == ToyConfig(value=2.0).run_id


# --------------------------------------------------------------------------------------------------
def test_run_id_is_equal_for_an_integer_and_a_float_in_a_float_field() -> None:
    assert ToyConfig(value=2).run_id == ToyConfig(value=2.0).run_id


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "changed",
    [
        ToyConfig(value=1.5),
        ToyConfig(grid=GridConfig(size=4)),
        ToyConfig(grid=GridConfig(spacing=2.0)),
        ToyConfig(data_file=Path("x")),
    ],
)
def test_run_id_changes_with_every_field_of_the_identity(changed: ToyConfig) -> None:
    assert changed.run_id != ToyConfig().run_id


# --------------------------------------------------------------------------------------------------
def test_run_id_ignores_fields_outside_the_identity_but_the_json_keeps_them() -> None:
    plain = ToyConfig()
    annotated = ToyConfig(label="remark")

    assert plain.run_id == annotated.run_id
    assert plain.to_json_dict() != annotated.to_json_dict()


# --------------------------------------------------------------------------------------------------
def test_run_id_depends_on_the_class_name() -> None:
    @dataclasses.dataclass(frozen=True)
    class OtherToyConfig(ToyConfig):
        pass

    assert OtherToyConfig().run_id != ToyConfig().run_id


# --------------------------------------------------------------------------------------------------
def test_json_round_trip_gives_an_equal_configuration() -> None:
    config = ToyConfig(value=2.0, grid=GridConfig(size=2), data_file=Path("a/b"), label="remark")

    assert ToyConfig.from_json_dict(config.to_json_dict()) == config


# --------------------------------------------------------------------------------------------------
def test_from_json_dict_rejects_the_json_of_another_class() -> None:
    with pytest.raises(ValueError, match="Expected a ToyConfig"):
        ToyConfig.from_json_dict(GridConfig().__dict__ | {"__type__": "GridConfig"})


# --------------------------------------------------------------------------------------------------
def test_from_json_dict_can_read_a_record_with_a_removed_field() -> None:
    data = ToyConfig(value=2.0).to_json_dict() | {"removed_setting": 1}

    with pytest.raises(ValueError, match="removed_setting"):
        ToyConfig.from_json_dict(data)
    assert ToyConfig.from_json_dict(data, ignore_unknown_fields=True) == ToyConfig(value=2.0)


# --------------------------------------------------------------------------------------------------
def test_configurations_are_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        ToyConfig().value = 2.0  # type: ignore[misc]


# ==================================================================================================
def test_with_overrides_replaces_top_level_and_nested_fields() -> None:
    config = ToyConfig().with_overrides({"value": 4.0, "grid.size": 9})

    assert config.value == 4.0
    assert config.grid == GridConfig(size=9)


# --------------------------------------------------------------------------------------------------
def test_with_overrides_does_not_change_the_original() -> None:
    original = ToyConfig()

    original.with_overrides({"value": 4.0})

    assert original.value == 1.0


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("path", ["missing", "grid.missing", "value.deeper"])
def test_with_overrides_rejects_paths_that_are_no_fields(path: str) -> None:
    with pytest.raises(ValueError, match="not a field"):
        ToyConfig().with_overrides({path: 1})


# --------------------------------------------------------------------------------------------------
def test_with_overrides_changes_the_run_id_with_the_values() -> None:
    config = ToyConfig()

    assert config.with_overrides({"grid.size": 9}).run_id != config.run_id
    assert config.with_overrides({"label": "remark"}).run_id == config.run_id


# --------------------------------------------------------------------------------------------------
def test_describe_lists_every_setting_and_the_nested_type() -> None:
    description = ToyConfig(value=2.0).describe()

    assert description.splitlines()[0] == "ToyConfig"
    assert "value" in description
    assert "grid (GridConfig):" in description
    assert "size" in description
