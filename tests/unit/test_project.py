"""Unit tests of `Project`: the root of the paths in configurations."""

import dataclasses
from pathlib import Path

import pytest
from beartype.roar import BeartypeCallHintViolation

from pystuds import Project


# ==================================================================================================
def test_project_resolves_its_root(tmp_path: Path) -> None:
    (tmp_path / "root").mkdir()

    project = Project(tmp_path / "root" / ".." / "root")

    assert project.path == (tmp_path / "root").resolve()


# --------------------------------------------------------------------------------------------------
def test_project_requires_an_existing_directory(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("x")

    with pytest.raises(ValueError, match="existing directory"):
        Project(tmp_path / "missing")
    with pytest.raises(ValueError, match="existing directory"):
        Project(tmp_path / "file")


# --------------------------------------------------------------------------------------------------
def test_project_rejects_absolute_environment_files(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="relative to the root"):
        Project(tmp_path, environment_files=(Path("pixi.lock"), tmp_path / "other.lock"))


# --------------------------------------------------------------------------------------------------
def test_project_keeps_its_environment_files_in_the_given_order(tmp_path: Path) -> None:
    project = Project(tmp_path, environment_files=(Path("pixi.lock"), Path("pyproject.toml")))

    assert project.environment_files == (Path("pixi.lock"), Path("pyproject.toml"))


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("environment_files", [["pixi.lock"], "pixi.lock"])
def test_project_rejects_environment_files_that_are_not_a_tuple_of_paths(
    tmp_path: Path, environment_files: object
) -> None:
    with pytest.raises(BeartypeCallHintViolation):
        Project(tmp_path, environment_files=environment_files)  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------------------
def test_project_is_frozen(tmp_path: Path) -> None:
    project = Project(tmp_path)

    with pytest.raises(dataclasses.FrozenInstanceError):
        project.path = tmp_path / "other"  # type: ignore[misc]


# ==================================================================================================
def test_resolve_path_joins_relative_paths_with_the_root_not_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "root").mkdir()
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")
    project = Project(tmp_path / "root")

    assert project.resolve_path(Path("data/in.txt")) == project.path / "data" / "in.txt"


# --------------------------------------------------------------------------------------------------
def test_resolve_path_keeps_absolute_paths(tmp_path: Path) -> None:
    project = Project(tmp_path)

    assert project.resolve_path(Path("/some/absolute/path")) == Path("/some/absolute/path")


# ==================================================================================================
def test_relative_path_if_inside_gives_the_relative_form_inside_the_root(tmp_path: Path) -> None:
    project = Project(tmp_path)

    assert project.relative_path_if_inside(project.path / "a" / ".." / "b") == Path("b")


# --------------------------------------------------------------------------------------------------
def test_relative_path_if_inside_gives_the_absolute_form_outside_the_root(tmp_path: Path) -> None:
    (tmp_path / "root").mkdir()
    (tmp_path / "outside").mkdir()
    project = Project(tmp_path / "root")

    assert project.relative_path_if_inside(tmp_path / "outside" / "x") == (
        (tmp_path / "outside" / "x").resolve()
    )


# --------------------------------------------------------------------------------------------------
def test_relative_path_if_inside_follows_symbolic_links_out_of_the_root(tmp_path: Path) -> None:
    (tmp_path / "root").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "root" / "link").symlink_to(tmp_path / "data", target_is_directory=True)
    project = Project(tmp_path / "root")

    resolved = project.relative_path_if_inside(project.path / "link" / "file.txt")

    assert resolved == (tmp_path / "data").resolve() / "file.txt"


# ==================================================================================================
def test_path_relative_to_module_is_relative_to_the_root_inside_the_project(
    tmp_path: Path,
) -> None:
    project = Project(tmp_path)
    module_file = tmp_path / "studies" / "my_study.py"

    path = project.path_relative_to_module(module_file, "../working_data/my_study")

    assert path == Path("working_data/my_study")


# --------------------------------------------------------------------------------------------------
def test_path_relative_to_module_is_independent_of_where_the_project_is_checked_out(
    tmp_path: Path,
) -> None:
    paths = []
    for checkout in ("first", "second"):
        (tmp_path / checkout / "studies").mkdir(parents=True)
        project = Project(tmp_path / checkout)
        paths.append(
            project.path_relative_to_module(tmp_path / checkout / "studies" / "s.py", "../data/s")
        )

    assert paths[0] == paths[1]


# --------------------------------------------------------------------------------------------------
def test_path_relative_to_module_is_absolute_outside_the_project(tmp_path: Path) -> None:
    (tmp_path / "root").mkdir()
    project = Project(tmp_path / "root")

    path = project.path_relative_to_module(tmp_path / "root" / "s.py", "../outside/data")

    assert path == (tmp_path / "outside" / "data").resolve()


# --------------------------------------------------------------------------------------------------
def test_path_relative_to_module_treats_an_absolute_path_like_its_result(tmp_path: Path) -> None:
    project = Project(tmp_path)

    path = project.path_relative_to_module(tmp_path / "s.py", tmp_path / "inside" / "data")

    assert path == Path("inside/data")
