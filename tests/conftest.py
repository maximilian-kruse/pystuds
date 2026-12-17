"""Fixtures shared by all tests; the building blocks are in `tests.helpers`."""

import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

from pystuds import Project
from pystuds.provenance import Environment
from tests import helpers


# ==================================================================================================
@pytest.fixture
def project(tmp_path: Path) -> Project:
    """A project in a fresh directory, without environment files."""
    root = tmp_path / "project"
    root.mkdir()
    return Project(root)


# --------------------------------------------------------------------------------------------------
@pytest.fixture
def environment() -> Environment:
    """An environment record that costs nothing to create."""
    return helpers.make_environment()


# --------------------------------------------------------------------------------------------------
@pytest.fixture
def fake_cluster(monkeypatch: pytest.MonkeyPatch) -> Iterator[type[helpers.FakeAutoExecutor]]:
    """Replace `submitit.AutoExecutor` by an executor that runs the tasks synchronously."""
    helpers.FakeAutoExecutor.reset()
    monkeypatch.setattr("pystuds.executor.submitit.AutoExecutor", helpers.FakeAutoExecutor)
    yield helpers.FakeAutoExecutor
    helpers.FakeAutoExecutor.reset()


# --------------------------------------------------------------------------------------------------
@pytest.fixture
def git_working_tree(tmp_path: Path) -> helpers.GitWorkingTree:
    """An empty git repository without commits."""
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    return helpers.GitWorkingTree(tmp_path / "repository")
