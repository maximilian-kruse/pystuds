"""Integration tests of a study executed on SLURM, against a fake cluster."""

import json
from pathlib import Path

import pytest

from pystuds import Project, RunOutcome, RunState, Study
from tests import helpers
from tests.helpers import write_study_module

SLURM_EXECUTOR = (
    "SlurmSettings(time_min=30, cpus_per_task=2, partition='short', "
    "setup_commands=('module load python',), environment_variables={'OMP_NUM_THREADS': '1'})"
)


@pytest.fixture
def slurm_study(project: Project) -> Study:
    module = write_study_module(project.path, executor=SLURM_EXECUTOR)
    return Study.create(module, project)


# ==================================================================================================
def test_a_study_with_slurm_settings_is_executed_through_the_cluster(
    slurm_study: Study, fake_cluster: type[helpers.FakeAutoExecutor]
) -> None:
    outcomes = slurm_study.execute_runs()

    assert outcomes == {0: RunOutcome.DONE, 1: RunOutcome.DONE, 2: RunOutcome.DONE}
    assert fake_cluster.submitted_task_counts == [3]
    assert set(slurm_study.read_states().values()) == {RunState.DONE}


# --------------------------------------------------------------------------------------------------
def test_the_job_array_goes_to_the_job_directory_of_the_study_under_the_name_of_the_study(
    slurm_study: Study, fake_cluster: type[helpers.FakeAutoExecutor]
) -> None:
    slurm_study.execute_runs()

    (cluster_executor,) = fake_cluster.instances
    assert cluster_executor.folder == slurm_study.directory.job_dir
    assert cluster_executor.parameters["name"] == "toy"


# --------------------------------------------------------------------------------------------------
def test_the_settings_of_the_study_reach_the_job_script(
    slurm_study: Study, fake_cluster: type[helpers.FakeAutoExecutor]
) -> None:
    slurm_study.execute_runs()

    parameters = fake_cluster.instances[0].parameters
    assert parameters["timeout_min"] == 30
    assert parameters["cpus_per_task"] == 2
    assert parameters["slurm_partition"] == "short"
    assert parameters["slurm_setup"] == ["export OMP_NUM_THREADS=1", "module load python"]


# --------------------------------------------------------------------------------------------------
def test_only_the_pending_runs_are_submitted(
    slurm_study: Study, fake_cluster: type[helpers.FakeAutoExecutor]
) -> None:
    slurm_study.execute_runs(indices=[0])
    fake_cluster.submitted_task_counts.clear()

    outcomes = slurm_study.execute_runs()

    assert fake_cluster.submitted_task_counts == [2]
    assert outcomes[0] is RunOutcome.SKIPPED


# --------------------------------------------------------------------------------------------------
def test_executing_nothing_does_not_touch_the_cluster(
    slurm_study: Study, fake_cluster: type[helpers.FakeAutoExecutor]
) -> None:
    slurm_study.execute_runs()
    fake_cluster.reset()

    slurm_study.execute_runs()

    assert fake_cluster.instances == []


# --------------------------------------------------------------------------------------------------
def test_not_waiting_returns_submitted_for_the_runs_that_were_queued(
    slurm_study: Study, fake_cluster: type[helpers.FakeAutoExecutor]
) -> None:
    outcomes = slurm_study.execute_runs(wait=False)

    assert set(outcomes.values()) == {RunOutcome.SUBMITTED}


# --------------------------------------------------------------------------------------------------
def test_a_lost_job_fails_its_run_and_the_next_execution_repeats_only_that_run(
    slurm_study: Study, fake_cluster: type[helpers.FakeAutoExecutor]
) -> None:
    fake_cluster.lost_job_positions = {1}

    first = slurm_study.execute_runs()
    assert first == {0: RunOutcome.DONE, 1: RunOutcome.FAILED, 2: RunOutcome.DONE}
    status = json.loads(
        (
            slurm_study.directory.run_directory(slurm_study.runs[1].run_id).path / "status.json"
        ).read_text()
    )
    assert "killed by the scheduler" in status["error"]

    fake_cluster.reset()
    second = slurm_study.execute_runs()

    assert second == {0: RunOutcome.SKIPPED, 1: RunOutcome.DONE, 2: RunOutcome.SKIPPED}
    assert fake_cluster.submitted_task_counts == [1]


# --------------------------------------------------------------------------------------------------
def test_a_failed_submission_leaves_no_run_looking_active_and_can_be_repeated(
    slurm_study: Study, fake_cluster: type[helpers.FakeAutoExecutor]
) -> None:
    fake_cluster.submission_error = RuntimeError("sbatch is not available")

    with pytest.raises(RuntimeError, match="sbatch is not available"):
        slurm_study.execute_runs()

    assert set(slurm_study.read_states().values()) == {RunState.FAILED}
    fake_cluster.reset()
    assert set(slurm_study.execute_runs().values()) == {RunOutcome.DONE}


# --------------------------------------------------------------------------------------------------
def test_runs_of_a_dead_job_stay_active_until_they_are_restarted_on_request(
    slurm_study: Study, fake_cluster: type[helpers.FakeAutoExecutor]
) -> None:
    slurm_study.execute_runs(wait=False)
    dead = slurm_study.directory.run_directory(slurm_study.runs[0].run_id)
    dead.record_submitted()

    default = slurm_study.execute_runs(indices=[0])
    restarted = slurm_study.execute_runs(indices=[0], include_active=True)

    assert default == {0: RunOutcome.ACTIVE}
    assert restarted == {0: RunOutcome.DONE}


# --------------------------------------------------------------------------------------------------
def test_a_study_without_slurm_settings_cannot_be_executed_without_waiting(
    study: Study,
) -> None:
    with pytest.raises(ValueError, match="Not waiting requires SlurmSettings"):
        study.execute_runs(wait=False)

    assert set(study.read_states().values()) == {RunState.PENDING}


# --------------------------------------------------------------------------------------------------
def test_the_executor_of_the_module_is_not_part_of_the_run_ids(project: Project) -> None:
    local = Study.create(write_study_module(project.path, name="local"), project)
    cluster = Study.create(
        write_study_module(project.path, name="cluster", executor=SLURM_EXECUTOR), project
    )

    assert [run.run_id for run in local.runs] == [run.run_id for run in cluster.runs]


# --------------------------------------------------------------------------------------------------
def test_the_run_directories_of_a_cluster_study_are_below_its_root(
    slurm_study: Study, project: Project, fake_cluster: type[helpers.FakeAutoExecutor]
) -> None:
    slurm_study.execute_runs()

    run_directory = slurm_study.directory.run_directory(slurm_study.runs[0].run_id)

    assert run_directory.path.parent == project.path / "work" / "toy" / "runs"
    assert Path(run_directory.path / "metrics.json").exists()
