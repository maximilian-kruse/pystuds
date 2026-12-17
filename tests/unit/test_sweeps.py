"""Unit tests of the sweep nodes `Axis`, `Zip` and `Product`."""

from pathlib import Path

import pytest

from pystuds import Axis, Product, SweepNode, Zip
from tests.helpers import GridConfig


# ==================================================================================================
def test_axis_expands_into_one_override_per_value() -> None:
    assert Axis("a", [1, 2]).expand_overrides() == [{"a": 1}, {"a": 2}]


# --------------------------------------------------------------------------------------------------
def test_axis_stores_its_values_as_a_tuple() -> None:
    assert Axis("a", [1, 2]).values == (1, 2)


# --------------------------------------------------------------------------------------------------
def test_axis_requires_values() -> None:
    with pytest.raises(ValueError, match="no values"):
        Axis("a", [])


# --------------------------------------------------------------------------------------------------
def test_axis_rejects_a_string_instead_of_a_sequence_of_values() -> None:
    with pytest.raises(TypeError, match="string"):
        Axis("a", "abc")


# --------------------------------------------------------------------------------------------------
def test_axis_reports_its_path() -> None:
    assert Axis("grid.size", [1]).paths == ("grid.size",)


# --------------------------------------------------------------------------------------------------
def test_axis_json_form_encodes_the_values_like_a_configuration() -> None:
    node = Axis("data_file", [Path("a"), Path("b")])

    assert node.to_json_dict() == {"kind": "axis", "path": "data_file", "values": ["a", "b"]}


# --------------------------------------------------------------------------------------------------
def test_axis_json_form_tags_dataclass_values() -> None:
    node = Axis("grid", [GridConfig(size=2)])

    assert node.to_json_dict()["values"] == [{"__type__": "GridConfig", "size": 2, "spacing": 1.0}]


# --------------------------------------------------------------------------------------------------
def test_axis_describes_scalars_and_names_dataclass_values_by_class() -> None:
    assert Axis("a", [1, 2]).describe(level=1) == "  a: 1, 2"
    assert Axis("grid", [GridConfig()]).describe() == "grid: GridConfig"


# ==================================================================================================
def test_zip_pairs_the_values_of_its_axes() -> None:
    node = Zip(Axis("a", [1, 2]), Axis("b", [3, 4]))

    assert node.expand_overrides() == [{"a": 1, "b": 3}, {"a": 2, "b": 4}]


# --------------------------------------------------------------------------------------------------
def test_zip_requires_axes_of_equal_length() -> None:
    with pytest.raises(ValueError, match="equal lengths"):
        Zip(Axis("a", [1, 2]), Axis("b", [3]))


# --------------------------------------------------------------------------------------------------
def test_zip_requires_at_least_one_axis() -> None:
    with pytest.raises(ValueError, match="at least one"):
        Zip()


# --------------------------------------------------------------------------------------------------
def test_zip_rejects_two_axes_of_the_same_parameter() -> None:
    with pytest.raises(ValueError, match="more than once"):
        Zip(Axis("a", [1, 2]), Axis("a", [3, 4]))


# --------------------------------------------------------------------------------------------------
def test_zip_reports_the_paths_of_its_axes_in_order() -> None:
    assert Zip(Axis("a", [1]), Axis("b", [2])).paths == ("a", "b")


# --------------------------------------------------------------------------------------------------
def test_zip_json_form_and_description_list_its_axes() -> None:
    node = Zip(Axis("a", [1, 2]), Axis("b", [3, 4]))

    assert node.to_json_dict()["kind"] == "zip"
    assert len(node.to_json_dict()["axes"]) == 2
    assert node.describe() == "zip\n  a: 1, 2\n  b: 3, 4"


# ==================================================================================================
def test_product_varies_the_last_group_fastest() -> None:
    node = Product(Axis("a", [1, 2]), Axis("b", [3, 4]))

    assert node.expand_overrides() == [
        {"a": 1, "b": 3},
        {"a": 1, "b": 4},
        {"a": 2, "b": 3},
        {"a": 2, "b": 4},
    ]


# --------------------------------------------------------------------------------------------------
def test_product_without_groups_is_a_single_run_without_overrides() -> None:
    assert Product().expand_overrides() == [{}]


# --------------------------------------------------------------------------------------------------
def test_product_combines_axes_zips_and_nested_products() -> None:
    node = Product(
        Axis("a", [1, 2]),
        Zip(Axis("b", [3, 4]), Axis("c", [5, 6])),
        Product(Axis("d", [7])),
    )

    expanded = node.expand_overrides()

    assert len(expanded) == 4
    assert expanded[1] == {"a": 1, "b": 4, "c": 6, "d": 7}
    assert node.paths == ("a", "b", "c", "d")


# --------------------------------------------------------------------------------------------------
def test_product_rejects_two_groups_that_vary_the_same_parameter() -> None:
    with pytest.raises(ValueError, match="more than once"):
        Product(Axis("a", [1, 2]), Zip(Axis("b", [1, 2]), Axis("a", [3, 4])))


# --------------------------------------------------------------------------------------------------
def test_product_json_form_and_description_list_its_groups() -> None:
    node = Product(Axis("a", [1]), Zip(Axis("b", [2]), Axis("c", [3])))

    assert node.to_json_dict()["kind"] == "product"
    assert node.describe() == "product\n  a: 1\n  zip\n    b: 2\n    c: 3"


# --------------------------------------------------------------------------------------------------
def test_sweep_nodes_share_the_sweep_node_interface() -> None:
    nodes = [Axis("a", [1]), Zip(Axis("a", [1])), Product()]

    assert all(isinstance(node, SweepNode) for node in nodes)
