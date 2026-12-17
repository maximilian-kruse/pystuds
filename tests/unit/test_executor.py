"""Unit tests of `SlurmSettings` and `Executor`, the latter against a fake cluster."""

import dataclasses
import json
import logging
from pathlib import Path
from typing import Any

import pytest

from pystuds import Project, RunDirectory, RunState, SlurmSettings
from pystuds.executor import Executor
from pystuds.provenance import Environment
from tests import helpers
from tests.helpers import ToyConfig, ToyRun


def make_runs(project: Project, values: list[float]) -> list[ToyRun]:
    return [ToyRun(ToyConfig(value=value), project, write_to_console=False) for value in values]


def make_directories(tmp_path: Path, count: int) -> list[RunDirectory]:
    return [RunDirectory(tmp_path / "runs" / f"run{number}") for number in range(count)]


@pytest.fixture
def job_dir(tmp_path: Path) -> Path:
    return tmp_path / "jobs"


# ==================================================================================================
def test_slurm_settings_have_defaults_that_ask_for_nothing_special() -> None:
    settings = SlurmSettings()

    assert (settings.time_min, settings.cpus_per_task, settings.gpus_per_task) == (240, 4, 0)
    assert settings.mem_gb is None
    assert settings.partition is None
    assert settings.max_parallel is None
    assert settings.python_command is None
    assert settings.setup_commands == ()
    assert settings.environment_variables == {}


# --------------------------------------------------------------------------------------------------
def test_slurm_settings_are_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        SlurmSettings().time_min = 1  # type: ignore[misc]


# --------------------------------------------------------------------------------------------------
def test_slurm_settings_reject_a_negative_gpu_count() -> None:
    with pytest.raises(ValueError, match="gpus_per_task"):
        SlurmSettings(gpus_per_task=-1)


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["1A", "A-B", "", "A B", "A=B", "ä"])
def test_slurm_settings_reject_invalid_names_of_environment_variables(name: str) -> None:
    with pytest.raises(ValueError, match="environment variables"):
        SlurmSettings(environment_variables={name: "1"})


# --------------------------------------------------------------------------------------------------
def test_slurm_settings_accept_valid_names_of_environment_variables() -> None:
    settings = SlurmSettings(environment_variables={"OMP_NUM_THREADS": "1", "_x9": "y"})

    assert settings.environment_variables == {"OMP_NUM_THREADS": "1", "_x9": "y"}


# ==================================================================================================
def test_run_rejects_runs_and_directories_of_different_numbers(
    project: Project, environment: Environment, tmp_path: Path, job_dir: Path
) -> None:
    executor = Executor(None, job_dir, "study")

    with pytest.raises(ValueError, match="2 runs but 1 run directories"):
        executor.run(make_runs(project, [1.0, 2.0]), make_directories(tmp_path, 1), environment)


# --------------------------------------------------------------------------------------------------
def test_run_without_runs_does_nothing_not_even_on_slurm(
    environment: Environment, job_dir: Path, fake_cluster: type[helpers.FakeAutoExecutor]
) -> None:
    executor = Executor(SlurmSettings(), job_dir, "study")

    assert executor.run([], [], environment) == []
    assert fake_cluster.instances == []


# --------------------------------------------------------------------------------------------------
def test_run_cannot_decline_to_wait_without_slurm(
    project: Project, environment: Environment, tmp_path: Path, job_dir: Path
) -> None:
    executor = Executor(None, job_dir, "study")

    with pytest.raises(ValueError, match="Not waiting requires SlurmSettings"):
        executor.run(
            make_runs(project, [1.0]), make_directories(tmp_path, 1), environment, wait=False
        )


# ==================================================================================================
def test_local_execution_runs_everything_in_order_and_returns_the_states(
    project: Project, environment: Environment, tmp_path: Path, job_dir: Path
) -> None:
    directories = make_directories(tmp_path, 3)
    executor = Executor(None, job_dir, "study")

    states = executor.run(make_runs(project, [1.0, -1.0, 3.0]), directories, environment)

    assert states == [RunState.DONE, RunState.FAILED, RunState.DONE]
    assert [directory.read_state() for directory in directories] == states


# --------------------------------------------------------------------------------------------------
def test_local_execution_continues_after_a_failed_run(
    project: Project, environment: Environment, tmp_path: Path, job_dir: Path
) -> None:
    directories = make_directories(tmp_path, 2)

    Executor(None, job_dir, "study").run(make_runs(project, [-1.0, 2.0]), directories, environment)

    assert (directories[1].results_path / "value.npy").exists()


# --------------------------------------------------------------------------------------------------
def test_local_execution_removes_the_files_of_an_earlier_attempt(
    project: Project, environment: Environment, tmp_path: Path, job_dir: Path
) -> None:
    directory = make_directories(tmp_path, 1)[0]
    directory.results_path.mkdir(parents=True)
    (directory.results_path / "stale.txt").write_text("from an earlier attempt")

    Executor(None, job_dir, "study").run(make_runs(project, [1.0]), [directory], environment)

    assert not (directory.results_path / "stale.txt").exists()
    assert (directory.results_path / "value.npy").exists()


# --------------------------------------------------------------------------------------------------
def test_local_execution_reports_a_divider_per_run_and_the_failures(
    project: Project,
    environment: Environment,
    tmp_path: Path,
    job_dir: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO):
        Executor(None, job_dir, "study").run(
            make_runs(project, [1.0, -1.0]), make_directories(tmp_path, 2), environment
        )

    assert "Run 1/2" in caplog.text
    assert "Run 2/2" in caplog.text
    assert f"Run {ToyConfig(value=-1.0).run_id} failed" in caplog.text


# ==================================================================================================
def test_slurm_execution_creates_the_executor_for_the_slurm_cluster_in_the_job_directory(
    project: Project,
    environment: Environment,
    tmp_path: Path,
    job_dir: Path,
    fake_cluster: type[helpers.FakeAutoExecutor],
) -> None:
    Executor(SlurmSettings(), job_dir, "my-study").run(
        make_runs(project, [1.0]), make_directories(tmp_path, 1), environment
    )

    (submitit_executor,) = fake_cluster.instances
    assert submitit_executor.cluster == "slurm"
    assert submitit_executor.folder == job_dir
    assert submitit_executor.parameters["name"] == "my-study"


# --------------------------------------------------------------------------------------------------
def test_slurm_execution_translates_the_settings_into_job_parameters(
    project: Project,
    environment: Environment,
    tmp_path: Path,
    job_dir: Path,
    fake_cluster: type[helpers.FakeAutoExecutor],
) -> None:
    settings = SlurmSettings(
        time_min=90,
        cpus_per_task=8,
        mem_gb=32,
        partition="gpu",
        gpus_per_task=2,
        max_parallel=5,
    )

    Executor(settings, job_dir, "study").run(
        make_runs(project, [1.0]), make_directories(tmp_path, 1), environment
    )

    parameters = fake_cluster.instances[0].parameters
    assert parameters["timeout_min"] == 90
    assert parameters["cpus_per_task"] == 8
    assert parameters["mem_gb"] == 32
    assert parameters["slurm_partition"] == "gpu"
    assert parameters["slurm_gres"] == "gpu:2"
    assert parameters["slurm_array_parallelism"] == 5


# --------------------------------------------------------------------------------------------------
def test_slurm_execution_leaves_out_the_parameters_that_are_not_set(
    project: Project,
    environment: Environment,
    tmp_path: Path,
    job_dir: Path,
    fake_cluster: type[helpers.FakeAutoExecutor],
) -> None:
    Executor(SlurmSettings(), job_dir, "study").run(
        make_runs(project, [1.0]), make_directories(tmp_path, 1), environment
    )

    parameters = fake_cluster.instances[0].parameters
    assert (
        not {"mem_gb", "slurm_partition", "slurm_gres", "slurm_array_parallelism"}
        & parameters.keys()
    )
    assert fake_cluster.instances[0].arguments == {}


# --------------------------------------------------------------------------------------------------
def test_slurm_execution_passes_the_python_command_to_the_constructor(
    project: Project,
    environment: Environment,
    tmp_path: Path,
    job_dir: Path,
    fake_cluster: type[helpers.FakeAutoExecutor],
) -> None:
    settings = SlurmSettings(python_command="pixi run -e env python")

    Executor(settings, job_dir, "study").run(
        make_runs(project, [1.0]), make_directories(tmp_path, 1), environment
    )

    assert fake_cluster.instances[0].arguments == {"slurm_python": "pixi run -e env python"}


# --------------------------------------------------------------------------------------------------
def test_slurm_execution_exports_the_variables_before_the_setup_commands_and_quotes_them(
    project: Project,
    environment: Environment,
    tmp_path: Path,
    job_dir: Path,
    fake_cluster: type[helpers.FakeAutoExecutor],
) -> None:
    settings = SlurmSettings(
        setup_commands=("module load gcc", "source env.sh"),
        environment_variables={"OMP_NUM_THREADS": "1", "FLAGS": "-a $HOME; rm -rf x"},
    )

    Executor(settings, job_dir, "study").run(
        make_runs(project, [1.0]), make_directories(tmp_path, 1), environment
    )

    assert fake_cluster.instances[0].parameters["slurm_setup"] == [
        "export OMP_NUM_THREADS=1",
        "export FLAGS='-a $HOME; rm -rf x'",
        "module load gcc",
        "source env.sh",
    ]


# --------------------------------------------------------------------------------------------------
def test_slurm_execution_without_setup_passes_an_empty_setup(
    project: Project,
    environment: Environment,
    tmp_path: Path,
    job_dir: Path,
    fake_cluster: type[helpers.FakeAutoExecutor],
) -> None:
    Executor(SlurmSettings(), job_dir, "study").run(
        make_runs(project, [1.0]), make_directories(tmp_path, 1), environment
    )

    assert fake_cluster.instances[0].parameters["slurm_setup"] == []


# --------------------------------------------------------------------------------------------------
def test_slurm_execution_returns_the_states_of_the_jobs(
    project: Project,
    environment: Environment,
    tmp_path: Path,
    job_dir: Path,
    fake_cluster: type[helpers.FakeAutoExecutor],
) -> None:
    directories = make_directories(tmp_path, 3)

    states = Executor(SlurmSettings(), job_dir, "study").run(
        make_runs(project, [1.0, -1.0, 3.0]), directories, environment
    )

    assert states == [RunState.DONE, RunState.FAILED, RunState.DONE]
    assert [directory.read_state() for directory in directories] == states


# --------------------------------------------------------------------------------------------------
def test_slurm_execution_marks_the_runs_submitted_before_any_job_can_start(
    project: Project,
    environment: Environment,
    tmp_path: Path,
    job_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directories = make_directories(tmp_path, 2)
    states_at_submission: list[RunState] = []

    class SnapshotExecutor(helpers.FakeAutoExecutor):
        def map_array(self, function: Any, *arguments: list[Any]) -> list[helpers.FakeJob]:
            states_at_submission.extend(directory.read_state() for directory in directories)
            return super().map_array(function, *arguments)

    monkeypatch.setattr("pystuds.executor.submitit.AutoExecutor", SnapshotExecutor)

    Executor(SlurmSettings(), job_dir, "study").run(
        make_runs(project, [1.0, 2.0]), directories, environment
    )

    assert states_at_submission == [RunState.SUBMITTED, RunState.SUBMITTED]


# --------------------------------------------------------------------------------------------------
def test_slurm_execution_without_waiting_returns_submitted_for_every_run(
    project: Project,
    environment: Environment,
    tmp_path: Path,
    job_dir: Path,
    fake_cluster: type[helpers.FakeAutoExecutor],
) -> None:
    states = Executor(SlurmSettings(), job_dir, "study").run(
        make_runs(project, [1.0, 2.0]), make_directories(tmp_path, 2), environment, wait=False
    )

    assert states == [RunState.SUBMITTED, RunState.SUBMITTED]


# --------------------------------------------------------------------------------------------------
def test_a_failed_submission_marks_every_run_failed_and_raises(
    project: Project,
    environment: Environment,
    tmp_path: Path,
    job_dir: Path,
    fake_cluster: type[helpers.FakeAutoExecutor],
) -> None:
    directories = make_directories(tmp_path, 2)
    fake_cluster.submission_error = RuntimeError("sbatch is not available")

    with pytest.raises(RuntimeError, match="sbatch is not available"):
        Executor(SlurmSettings(), job_dir, "study").run(
            make_runs(project, [1.0, 2.0]), directories, environment
        )

    for directory in directories:
        status = json.loads((directory.path / "status.json").read_text())
        assert status["state"] == "failed"
        assert "sbatch is not available" in status["error"]
        assert not directory.read_state().is_active


# --------------------------------------------------------------------------------------------------
def test_a_lost_job_is_recorded_as_failed_while_the_other_runs_finish(
    project: Project,
    environment: Environment,
    tmp_path: Path,
    job_dir: Path,
    fake_cluster: type[helpers.FakeAutoExecutor],
) -> None:
    directories = make_directories(tmp_path, 3)
    fake_cluster.lost_job_positions = {1}

    states = Executor(SlurmSettings(), job_dir, "study").run(
        make_runs(project, [1.0, 2.0, 3.0]), directories, environment
    )

    assert states == [RunState.DONE, RunState.FAILED, RunState.DONE]
    status = json.loads((directories[1].path / "status.json").read_text())
    assert status["state"] == "failed"
    assert "killed by the scheduler" in status["error"]


# --------------------------------------------------------------------------------------------------
def test_a_job_that_raises_after_a_run_recorded_its_end_returns_the_recorded_state(
    project: Project,
    environment: Environment,
    tmp_path: Path,
    job_dir: Path,
    fake_cluster: type[helpers.FakeAutoExecutor],
) -> None:
    directories = make_directories(tmp_path, 1)
    fake_cluster.crashing_job_positions = {0}

    states = Executor(SlurmSettings(), job_dir, "study").run(
        make_runs(project, [1.0]), directories, environment
    )

    assert states == [RunState.DONE]
    assert directories[0].read_state() is RunState.DONE
    assert directories[0].read_metrics() == {"stored_value": 1.0, "squared": 1.0}


# --------------------------------------------------------------------------------------------------
def test_a_job_that_raises_after_a_run_recorded_its_failure_keeps_the_error_of_the_run(
    project: Project,
    environment: Environment,
    tmp_path: Path,
    job_dir: Path,
    fake_cluster: type[helpers.FakeAutoExecutor],
) -> None:
    directories = make_directories(tmp_path, 1)
    fake_cluster.crashing_job_positions = {0}

    states = Executor(SlurmSettings(), job_dir, "study").run(
        make_runs(project, [-1.0]), directories, environment
    )

    status = json.loads((directories[0].path / "status.json").read_text())
    assert states == [RunState.FAILED]
    assert status["error"] == "ValueError: The value is negative."
