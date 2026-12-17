"""Shared building blocks of the tests: a toy run type, study modules and a fake `submitit`.

The toy run type is small on purpose: `ToyRun` writes one result file and a few metrics, and
fails on request, which is all that the machinery around runs needs.

Constants:
    STUDY_MODULE_TEMPLATE: Source of a study module that uses the toy run type.
    SELF_CONTAINED_STUDY_MODULE: Source of a study module that defines its own run type.

Functions:
    make_environment: An `Environment` without any scan of the process.
    editable_direct_url: The `direct_url.json` of an editable install of a directory.
    write_study_module: Write a study module for the toy run type into a project.
    write_self_contained_study_module: Write a study module that defines its own run type.

Classes:
    FakeDistribution: The part of an installed distribution that the library reads.
    GridConfig: Nested part of the toy configuration.
    ToyConfig: Configuration of the toy run type.
    ToyRun: Toy run type.
    FakeJob: Result of a submission to the fake cluster.
    FakeAutoExecutor: Stand-in for `submitit.AutoExecutor` that executes jobs synchronously.
    GitWorkingTree: A real git repository in a temporary directory.
"""

import json
import logging
import os
import subprocess
import textwrap
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from importlib.metadata import Distribution
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from pystuds import Metrics, Run, RunConfig, RunDirectory, field_outside_identity
from pystuds.provenance import Environment, GitState

STUDY_MODULE_TEMPLATE = """
from pathlib import Path

from pystuds import Axis, Product, Project, SlurmSettings, StudySetup, Zip
from tests.helpers import GridConfig, ToyConfig, ToyRun

PROJECT = Project(Path(__file__).parent.parent)
STUDY = StudySetup(
    name="{name}",
    description="{description}",
    run_type=ToyRun,
    base={base},
    sweep={sweep},
    root=PROJECT.path_relative_to_module(__file__, "../work/{name}"),
    executor={executor},
)
"""

SELF_CONTAINED_STUDY_MODULE = """
from dataclasses import dataclass
from pathlib import Path

from pystuds import Axis, Project, Run, RunConfig, StudySetup


@dataclass(frozen=True)
class LoneConfig(RunConfig):
    value: float = 1.0


class LoneRun(Run[LoneConfig]):
    config_type = LoneConfig
    outputs = {}

    def input_files(self):
        return []

    def report(self, directory):
        pass

    def _execute(self, directory, logger):
        return {"value": self.config.value}


PROJECT = Project(Path(__file__).parent.parent)
STUDY = StudySetup(
    name="lone",
    description="Defines its own run type.",
    run_type=LoneRun,
    base=LoneConfig(),
    sweep=Axis("value", [1.0, 2.0]),
    root=PROJECT.path_relative_to_module(__file__, "../work/lone"),
)
"""


# ==================================================================================================
def make_environment() -> Environment:
    """An environment record with fixed content, without scanning the current process."""
    return Environment(
        python="3.14.0",
        environment_files_sha256={},
        git=GitState(commit=None, dirty=None, diff_sha256=None),
        editable_packages={},
    )


# --------------------------------------------------------------------------------------------------
def write_self_contained_study_module(project_path: Path, name: str = "lone") -> Path:
    """Write a study module that defines its own run type into `<project_path>/studies/`.

    The run type `LoneRun` records a metric `value`, which has the name of the swept parameter.

    Returns:
        Path: The module file.
    """
    module_path = project_path / "studies" / f"{name}.py"
    module_path.parent.mkdir(parents=True, exist_ok=True)
    module_path.write_text(textwrap.dedent(SELF_CONTAINED_STUDY_MODULE).lstrip())
    return module_path


# --------------------------------------------------------------------------------------------------
def write_study_module(
    project_path: Path,
    values: Iterable[float] = (1.0, 2.0, 3.0),
    name: str = "toy",
    description: str = "A toy study.",
    sweep: str | None = None,
    base: str = "ToyConfig()",
    executor: str = "None",
) -> Path:
    """Write a study module of the toy run type into `<project_path>/studies/<name>.py`.

    The study has its root in `<project_path>/work/<name>`. The expressions are Python source in
    the namespace of the module (`Axis`, `Zip`, `Product`, `SlurmSettings`, `ToyConfig`,
    `GridConfig`, `Path`).

    Args:
        project_path (Path): The root of the project.
        values (Iterable[float]): The values of `value` that the default sweep takes.
        name (str): The name of the study and its module.
        description (str): The description of the study.
        sweep (str | None): The sweep as an expression; an axis over `value` if `None`.
        base (str): The base configuration as an expression.
        executor (str): The executor settings as an expression.

    Returns:
        Path: The module file.
    """
    module_path = project_path / "studies" / f"{name}.py"
    module_path.parent.mkdir(parents=True, exist_ok=True)
    source = STUDY_MODULE_TEMPLATE.format(
        name=name,
        description=description,
        base=base,
        sweep=f"Axis('value', {list(values)!r})" if sweep is None else sweep,
        executor=executor,
    )
    module_path.write_text(textwrap.dedent(source).lstrip())
    return module_path


# ==================================================================================================
class FakeDistribution(Distribution):
    """An installed distribution with a given name and `direct_url.json`."""

    def __init__(self, name: str | None, direct_url: str | None) -> None:
        self._name = name
        self._direct_url = direct_url

    def read_text(self, filename: str) -> str | None:
        if filename == "direct_url.json":
            return self._direct_url
        if filename == "METADATA":
            return "Version: 1\n" if self._name is None else f"Name: {self._name}\n"
        return None

    def locate_file(self, path: str | os.PathLike[str]) -> Path:
        return Path(path)


# ==================================================================================================
def editable_direct_url(source_directory: Path) -> str:
    """The content of `direct_url.json` of an editable install of `source_directory`."""
    return json.dumps({"url": source_directory.as_uri(), "dir_info": {"editable": True}})


# ==================================================================================================
@dataclass(frozen=True)
class GridConfig:
    """Nested part of the toy configuration."""

    size: int = 3
    spacing: float = 1.0


# ==================================================================================================
@dataclass(frozen=True)
class ToyConfig(RunConfig):
    """Configuration of the toy run type.

    Attributes:
        value (float): The value the run writes; a negative value makes the run fail.
        grid (GridConfig): A nested configuration.
        data_file (Path | None): An input file, relative to the project root.
        label (str): Free text, not part of the identity of the run.
    """

    value: float = 1.0
    grid: GridConfig = GridConfig()
    data_file: Path | None = None
    label: str = field_outside_identity(default="")


# ==================================================================================================
class ToyRun(Run[ToyConfig]):
    """Writes `value` to `value.npy` and records it and its square as the metrics `stored_value` and
    `squared`; none is named `value`, so that a study may sweep `value` without a clash."""

    config_type = ToyConfig
    outputs: ClassVar[dict[str, str]] = {"value.npy": "The value."}

    def input_files(self) -> list[Path]:
        return [] if self.config.data_file is None else [self.config.data_file]

    def report(self, directory: RunDirectory) -> None:
        (directory.plots_path / "plot.txt").write_text(f"value {self.config.value}")

    def _execute(self, directory: RunDirectory, logger: logging.Logger) -> Metrics:
        if self.config.value < 0:
            raise ValueError("The value is negative.")
        logger.info(f"Writing the value {self.config.value}")
        np.save(directory.results_path / "value.npy", np.array([self.config.value]))
        return {"stored_value": np.float64(self.config.value), "squared": self.config.value**2}


# ==================================================================================================
class FakeJob:
    """The result of a submission to the fake cluster.

    Attributes:
        job_id (str): Identifier of the job.
    """

    def __init__(self, job_id: str, outcome: object, lost: bool) -> None:
        self.job_id = job_id
        self._outcome = outcome
        self._lost = lost

    def result(self) -> object:
        """The return value of the task; raises if the job was lost."""
        if self._lost:
            raise RuntimeError(f"Job {self.job_id} was killed by the scheduler.")
        return self._outcome


# ==================================================================================================
class FakeAutoExecutor:
    """Stand-in for `submitit.AutoExecutor` that executes the tasks synchronously.

    Install it with `monkeypatch.setattr("pystuds.executor.submitit.AutoExecutor", ...)`. The
    class records how it was used, and can lose jobs (the task does not run, `result` raises) or
    refuse a submission.

    Attributes:
        instances (list[FakeAutoExecutor]): Every executor created since the last `reset`.
        submitted_task_counts (list[int]): The number of tasks of every submitted job array.
        lost_job_positions (set[int]): Positions in the job array whose jobs are lost: the task
            does not run and `result` raises.
        crashing_job_positions (set[int]): Positions whose task runs, but whose `result` raises
            afterwards, as if the job had died after recording its end.
        submission_error (Exception | None): Raised by `map_array` if set.
    """

    instances: ClassVar[list[FakeAutoExecutor]] = []
    submitted_task_counts: ClassVar[list[int]] = []
    lost_job_positions: ClassVar[set[int]] = set()
    crashing_job_positions: ClassVar[set[int]] = set()
    submission_error: ClassVar[Exception | None] = None

    def __init__(self, folder: Path, cluster: str, **arguments: Any) -> None:
        self.folder = folder
        self.cluster = cluster
        self.arguments = arguments
        self.parameters: dict[str, Any] = {}
        self.instances.append(self)

    @classmethod
    def reset(cls) -> None:
        """Forget all instances and failure settings."""
        cls.instances = []
        cls.submitted_task_counts = []
        cls.lost_job_positions = set()
        cls.crashing_job_positions = set()
        cls.submission_error = None

    def update_parameters(self, **parameters: Any) -> None:
        self.parameters.update(parameters)

    def map_array(self, function: Callable[..., object], *arguments: list[Any]) -> list[FakeJob]:
        if self.submission_error is not None:
            raise self.submission_error
        self.submitted_task_counts.append(len(arguments[0]))
        jobs = []
        for position, task_arguments in enumerate(zip(*arguments, strict=True)):
            lost = position in self.lost_job_positions
            outcome = None if lost else function(*task_arguments)
            lost = lost or position in self.crashing_job_positions
            jobs.append(FakeJob(f"{1000 + position}", outcome, lost))
        return jobs


# ==================================================================================================
class GitWorkingTree:
    """A real git repository in a temporary directory, driven through the `git` command line.

    Attributes:
        path (Path): The root of the working tree.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        path.mkdir(parents=True, exist_ok=True)
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.email", "tests@example.org")
        self.git("config", "user.name", "Tests")
        self.git("config", "commit.gpgsign", "false")

    def git(self, *arguments: str, input_bytes: bytes | None = None) -> subprocess.CompletedProcess:
        """Run `git <arguments>` in the working tree; raises if git fails."""
        return subprocess.run(
            ["git", "-C", str(self.path), *arguments],
            check=True,
            capture_output=True,
            input=input_bytes,
        )

    def write(self, relative_path: str, content: bytes | str) -> Path:
        """Write a file below the root, creating its directories."""
        path = self.path / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, str):
            path.write_text(content)
        else:
            path.write_bytes(content)
        return path

    def commit_all(self, message: str = "commit") -> str:
        """Commit everything and return the hash of the commit."""
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        return self.head()

    def head(self) -> str:
        """The hash of the checked-out commit."""
        return self.git("rev-parse", "HEAD").stdout.decode().strip()
