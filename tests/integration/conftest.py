"""Fixtures of the integration tests: a study module of the toy run type and the study created."""

from pathlib import Path

import pytest

from pystuds import Project, Study
from tests.helpers import write_study_module


# ==================================================================================================
@pytest.fixture
def module_path(project: Project) -> Path:
    """A study module of the toy run type with the values 1, 2 and 3."""
    return write_study_module(project.path)


# --------------------------------------------------------------------------------------------------
@pytest.fixture
def study(module_path: Path, project: Project) -> Study:
    """The study of `module_path`, created but not executed."""
    return Study.create(module_path, project)
