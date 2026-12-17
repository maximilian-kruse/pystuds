"""Unit tests of `StudySetup`: validation, loading from a module file, and resolving the runs."""

import dataclasses
import sys
from pathlib import Path

import pytest

from pystuds import Axis, Product, Project, RunConfig, SlurmSettings, StudySetup, Zip
from tests.helpers import GridConfig, ToyConfig, ToyRun, write_study_module


def make_setup(**changes: object) -> StudySetup:
    arguments: dict[str, object] = {
        "name": "toy",
        "description": "A toy study.",
        "run_type": ToyRun,
        "base": ToyConfig(),
        "sweep": Axis("value", [1.0, 2.0, 3.0]),
        "root": Path("work/toy"),
    }
    arguments.update(changes)
    return StudySetup(**arguments)  # type: ignore[arg-type]


# ==================================================================================================
@pytest.mark.parametrize("name", ["study", "Study_1", "a-b", "0study", "x"])
def test_setup_accepts_names_that_are_safe_directory_names(name: str) -> None:
    assert make_setup(name=name).name == name


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["", "-study", "_study", "my study", "a/b", "ä", ".hidden"])
def test_setup_rejects_names_that_are_not_safe_directory_names(name: str) -> None:
    with pytest.raises(ValueError, match="Study name must match"):
        make_setup(name=name)


# --------------------------------------------------------------------------------------------------
def test_setup_requires_a_base_configuration_of_the_type_of_the_run(project: Project) -> None:
    @dataclasses.dataclass(frozen=True)
    class DerivedConfig(ToyConfig):
        pass

    @dataclasses.dataclass(frozen=True)
    class UnrelatedConfig(RunConfig):
        pass

    assert make_setup(base=DerivedConfig()).base == DerivedConfig()
    with pytest.raises(TypeError, match="needs a ToyConfig as base, got UnrelatedConfig"):
        make_setup(base=UnrelatedConfig())


# --------------------------------------------------------------------------------------------------
def test_setup_is_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        make_setup().name = "other"  # type: ignore[misc]


# --------------------------------------------------------------------------------------------------
def test_setup_names_its_run_type_as_module_and_class() -> None:
    assert make_setup().run_type_path == "tests.helpers:ToyRun"


# ==================================================================================================
def test_resolve_runs_numbers_the_runs_and_records_their_overrides() -> None:
    runs = make_setup().resolve_runs()

    assert [run.index for run in runs] == [0, 1, 2]
    assert [run.overrides for run in runs] == [{"value": 1.0}, {"value": 2.0}, {"value": 3.0}]
    assert [run.config.value for run in runs] == [1.0, 2.0, 3.0]
    assert [run.run_id for run in runs] == [run.config.run_id for run in runs]


# --------------------------------------------------------------------------------------------------
def test_resolve_runs_applies_the_sweep_to_the_base_configuration() -> None:
    base = ToyConfig(value=5.0, grid=GridConfig(size=7))
    setup = make_setup(base=base, sweep=Product(Axis("value", [1.0]), Axis("grid.spacing", [0.5])))

    (run,) = setup.resolve_runs()

    assert run.config == ToyConfig(value=1.0, grid=GridConfig(size=7, spacing=0.5))


# --------------------------------------------------------------------------------------------------
def test_resolve_runs_rejects_two_runs_with_the_same_configuration() -> None:
    setup = make_setup(sweep=Axis("value", [1.0, 2.0, 1.0]))

    with pytest.raises(ValueError, match="Runs 0 and 2 have the same run id"):
        setup.resolve_runs()


# --------------------------------------------------------------------------------------------------
def test_resolve_runs_rejects_two_runs_that_differ_only_outside_the_identity() -> None:
    setup = make_setup(sweep=Axis("label", ["a", "b"]))

    with pytest.raises(ValueError, match="same run id"):
        setup.resolve_runs()


# --------------------------------------------------------------------------------------------------
def test_resolve_runs_rejects_a_sweep_over_a_field_that_does_not_exist() -> None:
    setup = make_setup(sweep=Axis("missing", [1, 2]))

    with pytest.raises(ValueError, match="not a field"):
        setup.resolve_runs()


# --------------------------------------------------------------------------------------------------
def test_resolve_runs_returns_a_copy_that_the_caller_may_change() -> None:
    setup = make_setup()

    setup.resolve_runs().clear()

    assert len(setup.resolve_runs()) == 3


# --------------------------------------------------------------------------------------------------
def test_resolve_runs_expands_the_sweep_only_once() -> None:
    setup = make_setup()

    first = setup.resolve_runs()
    second = setup.resolve_runs()

    assert all(a is b for a, b in zip(first, second, strict=True))


# --------------------------------------------------------------------------------------------------
def test_resolve_runs_of_a_study_without_a_sweep_is_one_run() -> None:
    setup = make_setup(sweep=Product())

    (run,) = setup.resolve_runs()

    assert run.overrides == {}
    assert run.config == ToyConfig()


# ==================================================================================================
def test_run_directories_follow_the_root_of_the_study_in_the_order_of_the_runs() -> None:
    setup = make_setup(root=Path("work/toy"))

    directories = setup.run_directories()

    assert directories == [Path("work/toy/runs") / run.run_id for run in setup.resolve_runs()]


# --------------------------------------------------------------------------------------------------
def test_results_directories_are_the_results_folders_of_the_run_directories() -> None:
    setup = make_setup()

    assert setup.results_directories() == [
        directory / "results" for directory in setup.run_directories()
    ]


# --------------------------------------------------------------------------------------------------
def test_run_directory_of_a_configuration_finds_the_run_with_that_configuration() -> None:
    setup = make_setup()
    config = ToyConfig(value=2.0)

    assert setup.run_directory(config) == Path("work/toy/runs") / config.run_id
    assert setup.results_directory(config) == Path("work/toy/runs") / config.run_id / "results"


# --------------------------------------------------------------------------------------------------
def test_run_directory_of_a_configuration_outside_the_study_raises() -> None:
    setup = make_setup()

    with pytest.raises(ValueError, match="has no run with the configuration"):
        setup.run_directory(ToyConfig(value=99.0))


# ==================================================================================================
def test_describe_gives_name_description_run_type_and_number_of_runs() -> None:
    description = make_setup().describe()

    assert description.startswith("Study toy\nA toy study.\n")
    assert "run type  : tests.helpers:ToyRun" in description
    assert "num runs  : 3" in description
    assert "executor  : local" in description


# --------------------------------------------------------------------------------------------------
def test_describe_shows_the_base_configuration_and_the_sweep() -> None:
    description = make_setup(sweep=Zip(Axis("value", [1.0, 2.0]))).describe()

    assert "Base configuration\nToyConfig" in description
    assert "Sweep\n  zip\n    value: 1.0, 2.0" in description


# --------------------------------------------------------------------------------------------------
def test_describe_lists_the_executor_settings() -> None:
    setup = make_setup(executor=SlurmSettings(time_min=90, partition="gpu"))

    description = setup.describe()

    assert "executor  : SlurmSettings(time_min = 90" in description
    assert "partition = gpu" in description
    assert "__type__" not in description.split("Base configuration")[0]


# ==================================================================================================
def test_load_from_module_file_returns_the_study_of_the_module(project: Project) -> None:
    module_path = write_study_module(project.path, values=[4.0, 5.0], name="mine")

    setup = StudySetup.load_from_module_file(module_path)

    assert setup.name == "mine"
    assert [run.overrides["value"] for run in setup.resolve_runs()] == [4.0, 5.0]


# --------------------------------------------------------------------------------------------------
def test_load_from_module_file_gives_a_root_relative_to_the_project(project: Project) -> None:
    module_path = write_study_module(project.path, name="mine")

    setup = StudySetup.load_from_module_file(module_path)

    assert setup.root == Path("work/mine")


# --------------------------------------------------------------------------------------------------
def test_load_from_module_file_does_not_register_the_module(project: Project) -> None:
    module_path = write_study_module(project.path, name="unregistered")

    StudySetup.load_from_module_file(module_path)

    assert "study_unregistered" not in sys.modules


# --------------------------------------------------------------------------------------------------
def test_load_from_module_file_requires_a_study_in_the_module(tmp_path: Path) -> None:
    module_path = tmp_path / "empty.py"
    module_path.write_text("x = 1\n")

    with pytest.raises(ValueError, match="must define STUDY as a StudySetup"):
        StudySetup.load_from_module_file(module_path)


# --------------------------------------------------------------------------------------------------
def test_load_from_module_file_requires_the_study_to_be_a_study_setup(tmp_path: Path) -> None:
    module_path = tmp_path / "wrong.py"
    module_path.write_text("STUDY = 'not a setup'\n")

    with pytest.raises(ValueError, match="must define STUDY as a StudySetup"):
        StudySetup.load_from_module_file(module_path)


# --------------------------------------------------------------------------------------------------
def test_load_from_module_file_lets_errors_of_the_module_through(tmp_path: Path) -> None:
    module_path = tmp_path / "broken.py"
    module_path.write_text("raise RuntimeError('broken module')\n")

    with pytest.raises(RuntimeError, match="broken module"):
        StudySetup.load_from_module_file(module_path)


# --------------------------------------------------------------------------------------------------
def test_load_from_module_file_never_serves_an_edited_module_from_a_bytecode_cache(
    project: Project,
) -> None:
    # The values differ in content but not in size, and the edit follows within the same second:
    # a loader that validates its cache by modification time and size would serve the old module.
    module_path = write_study_module(project.path, values=[1.0, 2.0], name="edited")
    first = StudySetup.load_from_module_file(module_path)

    write_study_module(project.path, values=[3.0, 4.0], name="edited")
    second = StudySetup.load_from_module_file(module_path)

    assert [run.config.value for run in first.resolve_runs()] == [1.0, 2.0]
    assert [run.config.value for run in second.resolve_runs()] == [3.0, 4.0]


# --------------------------------------------------------------------------------------------------
def test_load_from_module_file_rejects_a_file_that_is_not_a_python_module(tmp_path: Path) -> None:
    module_path = tmp_path / "study.txt"
    module_path.write_text("STUDY = None\n")

    with pytest.raises(ValueError, match="Cannot load a study from"):
        StudySetup.load_from_module_file(module_path)
