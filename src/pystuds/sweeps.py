"""Sweeps: variations of configuration parameters, as a tree of axes, zips and products.

A sweep node expands into a list of override dicts (dotted configuration path to value), one per
run, that a study applies to its base configuration.

Classes:
    SweepNode: Base class of the nodes.
    Axis: One parameter and its values.
    Zip: Axes varied together.
    Product: All combinations of groups.
"""

import itertools
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import is_dataclass
from typing import Any, override

from pystuds.config import ConfigCodec


# ==================================================================================================
def _check_paths_are_distinct(node_name: str, paths_of_parts: list[tuple[str, ...]]) -> None:
    """Raise if two parts of a node vary the same parameter.

    Raises:
        ValueError: If a path occurs in more than one part, or twice in one.
    """
    all_paths = [path for paths in paths_of_parts for path in paths]
    repeated = sorted({path for path in all_paths if all_paths.count(path) > 1})
    if repeated:
        raise ValueError(f"{node_name} varies the parameters {repeated} more than once.")


# ==================================================================================================
class SweepNode(ABC):
    """A variation of configuration parameters: a tree of axes, zips and products."""

    @property
    @abstractmethod
    def paths(self) -> tuple[str, ...]:
        """The dotted paths of the parameters this node varies."""

    # ----------------------------------------------------------------------------------------------
    @abstractmethod
    def expand_overrides(self) -> list[dict[str, Any]]:
        """One override dict (dotted path to value) per combination."""

    # ----------------------------------------------------------------------------------------------
    @abstractmethod
    def to_json_dict(self) -> dict[str, Any]:
        """JSON-compatible form."""

    # ----------------------------------------------------------------------------------------------
    @abstractmethod
    def describe(self, level: int = 0) -> str:
        """Indented text overview, starting at indentation `level`."""


# ==================================================================================================
class Axis(SweepNode):
    """One parameter, addressed by dotted path, and the values it takes.

    Attributes:
        path (str): Dotted path into the base configuration, e.g. `"prior.kappa"`.
        values (tuple[Any, ...]): Values of the parameter.
    """

    def __init__(self, path: str, values: Sequence[Any]) -> None:
        """Vary the parameter at `path` over `values`.

        Raises:
            TypeError: If `values` is a string, which would be taken as its characters.
            ValueError: If there are no values.
        """
        if isinstance(values, str):
            raise TypeError(f"Axis {path!r} needs a sequence of values, got the string {values!r}.")
        if len(values) == 0:
            raise ValueError(f"Axis {path!r} has no values.")
        self.path = path
        self.values = tuple(values)

    @property
    @override
    def paths(self) -> tuple[str, ...]:
        return (self.path,)

    @override
    def expand_overrides(self) -> list[dict[str, Any]]:
        return [{self.path: value} for value in self.values]

    @override
    def to_json_dict(self) -> dict[str, Any]:
        return {"kind": "axis", "path": self.path, "values": ConfigCodec.encode(self.values)}

    @override
    def describe(self, level: int = 0) -> str:
        labels = ", ".join(self._label(value) for value in self.values)
        return f"{'  ' * level}{self.path}: {labels}"

    @staticmethod
    def _label(value: Any) -> str:
        """A value for display: scalars as they are, config objects by their class name."""
        return type(value).__name__ if is_dataclass(value) else str(value)


# ==================================================================================================
class Zip(SweepNode):
    """Axes varied together: the i-th value of every axis forms one combination.

    Attributes:
        axes (tuple[Axis, ...]): The axes.
    """

    def __init__(self, *axes: Axis) -> None:
        """Group axes of equal length.

        Raises:
            ValueError: If there are no axes, their lengths differ, or two vary the same parameter.
        """
        if not axes:
            raise ValueError("Zip needs at least one axis.")
        lengths = {len(axis.values) for axis in axes}
        if len(lengths) != 1:
            raise ValueError(f"Zip axes must have equal lengths, got {sorted(lengths)}.")
        _check_paths_are_distinct("Zip", [axis.paths for axis in axes])
        self.axes = axes

    @property
    @override
    def paths(self) -> tuple[str, ...]:
        return tuple(axis.path for axis in self.axes)

    @override
    def expand_overrides(self) -> list[dict[str, Any]]:
        return [
            {axis.path: axis.values[position] for axis in self.axes}
            for position in range(len(self.axes[0].values))
        ]

    @override
    def to_json_dict(self) -> dict[str, Any]:
        return {"kind": "zip", "axes": [axis.to_json_dict() for axis in self.axes]}

    @override
    def describe(self, level: int = 0) -> str:
        lines = [f"{'  ' * level}zip"] + [axis.describe(level + 1) for axis in self.axes]
        return "\n".join(lines)


# ==================================================================================================
class Product(SweepNode):
    """All combinations of its groups; the last group varies fastest. No groups: a single run.

    Attributes:
        groups (tuple[SweepNode, ...]): The groups.
    """

    def __init__(self, *groups: SweepNode) -> None:
        """Combine axes, zips and further products.

        Raises:
            ValueError: If two groups vary the same parameter.
        """
        _check_paths_are_distinct("Product", [group.paths for group in groups])
        self.groups = groups

    @property
    @override
    def paths(self) -> tuple[str, ...]:
        return tuple(path for group in self.groups for path in group.paths)

    @override
    def expand_overrides(self) -> list[dict[str, Any]]:
        return [
            {path: value for part in parts for path, value in part.items()}
            for parts in itertools.product(*(group.expand_overrides() for group in self.groups))
        ]

    @override
    def to_json_dict(self) -> dict[str, Any]:
        return {"kind": "product", "groups": [group.to_json_dict() for group in self.groups]}

    @override
    def describe(self, level: int = 0) -> str:
        lines = [f"{'  ' * level}product"] + [group.describe(level + 1) for group in self.groups]
        return "\n".join(lines)
