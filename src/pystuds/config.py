"""Base class of run configurations: JSON round trip, content-hash run id and text overview.

A configuration is a frozen dataclass holding paths and settings only, never arrays. Its JSON form
tags every nested dataclass with a `__type__` entry (the class name), so that e.g. two different
optimizer strategies never serialize identically. Decoding is driven by the type hints of the
fields, with no registry: a union field is resolved through the `__type__` tag. Class names are
therefore part of the identity of a configuration: renaming a class changes the run ids of all
configurations containing it, and two classes of the same name cannot share a union.

Functions:
    field_outside_identity: A configuration field that is not part of the identity of a run.
    format_config_tree: Indented text overview of JSON-compatible configuration data.

Classes:
    ConfigCodec: Conversion of configuration values to and from JSON-compatible data.
    RunConfig: Base class of all run configurations.
"""

import hashlib
import json
import logging
import math
from dataclasses import MISSING, dataclass, field, fields, is_dataclass, replace
from enum import Enum
from functools import cache, cached_property
from numbers import Real
from pathlib import Path
from typing import Any, Literal, Self, Union, get_args, get_origin, get_type_hints

import numpy as np

LOGGER = logging.getLogger(__name__)
RUN_ID_LENGTH = 8
TYPE_KEY = "__type__"
IDENTITY_KEY = "identity"

type JsonValue = None | bool | int | float | str | list[JsonValue] | dict[str, JsonValue]
type JsonDict = dict[str, JsonValue]


# ==================================================================================================
def field_outside_identity(default: Any = MISSING, default_factory: Any = MISSING) -> Any:
    """A dataclass field of a configuration that is not part of the identity of a run.

    The field is recorded in `config.json` and round-trips like any other, but the run id does
    not depend on it: two configurations that differ only in such fields are the same run. Use it
    for settings that cannot change the result, e.g. the verbosity of the output. A value that
    changes the result must not be one; this is why the field is marked explicitly where the
    configuration is defined.

    Args:
        default (Any): Default value of the field; none if omitted.
        default_factory (Any): Factory of the default value; none if omitted.

    Returns:
        Any: The dataclass field, to be assigned in the class body like `dataclasses.field`.
    """
    return field(default=default, default_factory=default_factory, metadata={IDENTITY_KEY: False})


# ==================================================================================================
def format_config_tree(data: dict[str, Any], level: int = 0) -> str:
    """Indented text overview of JSON-compatible configuration data.

    Nested dicts become indented blocks headed by their key and `__type__`; other values are
    aligned in one column per block.

    Args:
        data (dict[str, Any]): Configuration in JSON form (`RunConfig.to_json_dict` or a
            `config.json`).
        level (int): Indentation level of the block. Defaults to `0`.

    Returns:
        str: The overview, one line per setting.
    """
    pad = "  " * (level + 1)
    lines = [data[TYPE_KEY]] if level == 0 and TYPE_KEY in data else []
    keys = [key for key in data if key != TYPE_KEY]
    width = max((len(key) for key in keys), default=0)
    for key in keys:
        value = data[key]
        if isinstance(value, dict):
            tag = f" ({value[TYPE_KEY]})" if TYPE_KEY in value else ""
            lines.append(f"{pad}{key}{tag}:")
            lines.append(format_config_tree(value, level + 1))
        else:
            lines.append(f"{pad}{key:<{width}} : {value}")
    return "\n".join(line for line in lines if line)


# ==================================================================================================
class ConfigCodec:
    """Conversion of configuration values to and from JSON-compatible data.

    Encoding follows the runtime type of a value, decoding follows the type annotation of the field
    that holds it. The two are inverse for everything a configuration may contain: dataclasses,
    paths, enums, finite numbers, strings, `None`, and tuples, lists and string-keyed dicts of
    these, annotated as exactly `tuple`, `list` and `dict` (not `Sequence` or `Mapping`). Numbers
    are coerced to the annotated type on decoding (an `int` in a `float` field becomes a `float`); a
    field annotated `numbers.Real` keeps the `int` or `float` it was encoded from.
    """

    @classmethod
    def encode(cls, value: object, identity_only: bool = False) -> JsonValue:
        """Convert a configuration value to JSON-compatible data.

        Args:
            value (object): Dataclass, path, enum, finite number, string, `None`, or tuple, list or
                dict (with string keys) of these.
            identity_only (bool): Whether to leave out the fields that are not part of the identity
                of a configuration (see `field_outside_identity`). Defaults to `False`.

        Returns:
            JsonValue: JSON-compatible data; dataclasses become dicts of their fields plus
                `__type__`.

        Raises:
            TypeError: For arrays, non-string dict keys and any other unsupported type; arrays do
                not belong in a configuration.
            ValueError: For `NaN` and infinite numbers.
        """
        if is_dataclass(value) and not isinstance(value, type):
            entries = {
                f.name: cls.encode(getattr(value, f.name), identity_only)
                for f in fields(value)
                if f.init and (not identity_only or f.metadata.get(IDENTITY_KEY, True))
            }
            return {TYPE_KEY: type(value).__name__, **entries}
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, Enum):
            return value.name
        if isinstance(value, tuple | list):
            return [cls.encode(item, identity_only) for item in value]
        if isinstance(value, dict):
            if not all(isinstance(key, str) for key in value):
                raise TypeError(f"Dict keys in a configuration must be strings, got {list(value)}.")
            return {key: cls.encode(item, identity_only) for key, item in value.items()}
        if isinstance(value, np.generic):
            return cls.encode(value.item(), identity_only)
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError(
                    f"Cannot serialize the non-finite number {value} in a configuration."
                )
            return value + 0.0  # turns -0.0 into 0.0, which hash and compare equal
        if value is None or isinstance(value, bool | int | str):
            return value
        raise TypeError(f"Cannot serialize {type(value).__name__} in a configuration.")

    # ----------------------------------------------------------------------------------------------
    @classmethod
    def decode_dataclass(
        cls, data: object, dataclass_type: type, ignore_unknown_fields: bool = False
    ) -> Any:
        """Rebuild a dataclass instance from its JSON form.

        Args:
            data (object): The JSON form, a dict with a `__type__` entry.
            dataclass_type (type): The dataclass to rebuild.
            ignore_unknown_fields (bool): Whether to drop entries that are no longer fields of
                `dataclass_type` (or of the dataclasses nested in it), with a warning, instead of
                raising. For reading records written by an earlier version of the class; never
                use it for a configuration that is executed. Defaults to `False`.

        Raises:
            ValueError: If `data` does not describe `dataclass_type`, or contains unknown fields
                (unless ignored), or a `Literal` or enum value is not allowed.
            TypeError: If a value does not fit the type of its field.
        """
        if not isinstance(data, dict) or data.get(TYPE_KEY) != dataclass_type.__name__:
            raise ValueError(f"Expected a {dataclass_type.__name__} entry, got {data!r}.")
        hints = cls._field_types(dataclass_type)
        names = {f.name for f in fields(dataclass_type) if f.init}
        unknown = set(data) - names - {TYPE_KEY}
        if unknown and not ignore_unknown_fields:
            raise ValueError(f"{dataclass_type.__name__} has no fields {sorted(unknown)}.")
        if unknown:
            LOGGER.warning(
                f"Ignoring the entries {sorted(unknown)}, which are not fields of "
                f"{dataclass_type.__name__}."
            )
        return dataclass_type(
            **{
                name: cls.decode(data[name], hints[name], ignore_unknown_fields)
                for name in names
                if name in data
            }
        )

    # ----------------------------------------------------------------------------------------------
    @classmethod
    def decode(cls, value: object, annotation: Any, ignore_unknown_fields: bool = False) -> Any:
        """Rebuild a value from its JSON form, following the type annotation of its field.

        Containers are annotated as exactly `tuple`, `list` and `dict`, not as `Sequence` or
        `Mapping`. `ignore_unknown_fields` is as in `decode_dataclass`.
        """
        origin = get_origin(annotation)
        if annotation is Any:
            return value
        if origin is Literal:
            if value not in get_args(annotation):
                raise ValueError(f"{value!r} is not one of {get_args(annotation)}.")
            return value
        if origin is Union:
            return cls._decode_union(value, get_args(annotation), ignore_unknown_fields)
        if origin is tuple:
            args = get_args(annotation)
            if len(args) == 2 and args[1] is Ellipsis:
                return tuple(cls.decode(item, args[0], ignore_unknown_fields) for item in value)
            return tuple(
                cls.decode(item, arg, ignore_unknown_fields)
                for item, arg in zip(value, args, strict=True)
            )
        if origin is list:
            (item_type,) = get_args(annotation)
            return [cls.decode(item, item_type, ignore_unknown_fields) for item in value]
        if origin is dict:
            _, value_type = get_args(annotation)
            return {
                key: cls.decode(item, value_type, ignore_unknown_fields)
                for key, item in value.items()
            }
        if isinstance(annotation, type):
            if is_dataclass(annotation):
                return cls.decode_dataclass(value, annotation, ignore_unknown_fields)
            if issubclass(annotation, Enum):
                if value not in annotation.__members__:
                    raise ValueError(f"{value!r} is not a member of {annotation.__name__}.")
                return annotation[value]
            if annotation is Path:
                return Path(value)
            if (
                annotation is float
                and isinstance(value, int | float)
                and not isinstance(value, bool)
            ):
                return float(value)
            if annotation in (int, str, bool) and type(value) is annotation:
                return value
            if (
                annotation is Real
                and isinstance(value, int | float)
                and not isinstance(value, bool)
            ):
                return value
        raise TypeError(f"Cannot decode {value!r} as {annotation}.")

    # ----------------------------------------------------------------------------------------------
    @staticmethod
    @cache
    def _field_types(dataclass_type: type) -> dict[str, Any]:
        """Resolved type hints of a dataclass, computed once per class."""
        return get_type_hints(dataclass_type)

    # ----------------------------------------------------------------------------------------------
    @classmethod
    def _decode_union(
        cls, value: object, members: tuple[Any, ...], ignore_unknown_fields: bool
    ) -> Any:
        """Decode into one member of a union: by `__type__` tag for dataclasses, else by trying.

        The members that are not dataclasses are tried in the order of the annotation, and the
        first that accepts the value wins: `int | float` keeps `3` an `int`, `float | int` makes
        it `3.0`.
        """
        if value is None:
            if type(None) in members:
                return None
            raise ValueError(f"None is not allowed in {members}.")
        if isinstance(value, dict) and TYPE_KEY in value:
            matches = [m for m in members if is_dataclass(m) and m.__name__ == value[TYPE_KEY]]
            if len(matches) != 1:
                tag = value[TYPE_KEY]
                raise ValueError(f"{len(matches)} members of {members} are named {tag!r}, need 1.")
            return cls.decode_dataclass(value, matches[0], ignore_unknown_fields)
        for member in members:
            if member is type(None) or is_dataclass(member):
                continue
            try:
                return cls.decode(value, member, ignore_unknown_fields)
            except TypeError, ValueError:
                continue
        raise ValueError(f"Cannot decode {value!r} as any of {members}.")


# ==================================================================================================
@dataclass(frozen=True)
class RunConfig:
    """Base class of run configurations; subclasses are frozen dataclasses of paths and settings.

    The JSON form round-trips: `Config.from_json_dict(config.to_json_dict()) == config`. Equal
    configurations have equal run ids, independent of how they were constructed (the id is
    computed from the decoded form, so `1` and `1.0` in a `float` field give the same id).

    The identity of a run is its configuration alone: the paths in it, not the content of the
    files behind them, nor the code. Input contents and code state are recorded per run in
    `metadata.json` (see `Run.input_files` and `Environment`); two runs with the same id but
    different input contents are told apart there. Fields declared with `field_outside_identity`
    are not part of the identity: configurations that differ only in them have the same id.
    """

    def to_json_dict(self) -> JsonDict:
        """JSON-compatible form, with a `__type__` entry for every nested dataclass."""
        return ConfigCodec.encode(self)

    # ----------------------------------------------------------------------------------------------
    @classmethod
    def from_json_dict(cls, data: JsonDict, ignore_unknown_fields: bool = False) -> Self:
        """Rebuild a configuration from `to_json_dict` output.

        Args:
            data (JsonDict): The JSON form.
            ignore_unknown_fields (bool): Whether to drop entries that are no longer fields (see
                `ConfigCodec.decode_dataclass`). It lets a record of an earlier version of the
                class be read, e.g. to plot a finished run; the result is not the configuration
                the run executed with. Defaults to `False`.

        Raises:
            ValueError: If `data` does not describe this class, or contains unknown fields
                (unless ignored).
            TypeError: If a value does not fit the type of its field.
        """
        return ConfigCodec.decode_dataclass(data, cls, ignore_unknown_fields)

    # ----------------------------------------------------------------------------------------------
    @cached_property
    def run_id(self) -> str:
        """First `RUN_ID_LENGTH` hex digits of the sha256 of the identity JSON.

        The identity JSON has sorted keys, no whitespace and no field outside the identity (see
        `field_outside_identity`). It is taken after a decode round trip, which coerces every value
        to the type of its field. The id is computed once per configuration.
        """
        normalized = type(self).from_json_dict(self.to_json_dict())
        identity = ConfigCodec.encode(normalized, identity_only=True)
        canonical_json = json.dumps(identity, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical_json.encode()).hexdigest()[:RUN_ID_LENGTH]

    # ----------------------------------------------------------------------------------------------
    def with_overrides(self, overrides: dict[str, Any]) -> Self:
        """A copy with nested fields replaced, addressed by dotted paths.

        Args:
            overrides (dict[str, Any]): Dotted path to new value, e.g. `{"prior.kappa": 0.1}`.

        Returns:
            Self: The updated configuration; this one is not modified.

        Raises:
            ValueError: If a path does not address a field of the configuration.
        """
        config = self
        for path, value in overrides.items():
            config = RunConfig._replace_field(config, path, path.split("."), value)
        return config

    # ----------------------------------------------------------------------------------------------
    @staticmethod
    def _replace_field(obj: Any, full_path: str, parts: list[str], value: Any) -> Any:
        """Copy of the dataclass `obj` with the field at `parts` replaced."""
        head, rest = parts[0], parts[1:]
        if not is_dataclass(obj) or head not in {f.name for f in fields(obj)}:
            raise ValueError(f"{full_path!r} is not a field of the configuration (at {head!r}).")
        if rest:
            value = RunConfig._replace_field(getattr(obj, head), full_path, rest, value)
        return replace(obj, **{head: value})

    # ----------------------------------------------------------------------------------------------
    def describe(self) -> str:
        """Indented text overview of all settings."""
        return format_config_tree(self.to_json_dict())
