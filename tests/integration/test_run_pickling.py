"""Integration tests that the runs survive the transport to a SLURM job.

submitit sends the function of a task, with its runs, to the job through `cloudpickle`. A run
type that a study module defines is loaded from a file and is not importable by name in the job,
so it has to be sent by value.
"""

from functools import partial
from pathlib import Path

import cloudpickle

from pystuds import Project, RunState, StudySetup
from pystuds.directories import RunDirectory
from pystuds.executor import Executor
from pystuds.provenance import Environment
from tests.helpers import make_environment, write_self_contained_study_module


# ==================================================================================================
def test_a_run_of_a_type_from_a_study_module_survives_cloudpickle_and_executes(
    project: Project, tmp_path: Path
) -> None:
    setup = StudySetup.load_from_module_file(write_self_contained_study_module(project.path))
    run = setup.run_type(setup.resolve_runs()[1].config, project, write_to_console=False)

    transported = cloudpickle.loads(cloudpickle.dumps(run))
    state = transported.execute(RunDirectory(tmp_path / "run"), make_environment())

    assert state is RunState.DONE
    assert transported.config == run.config
    assert transported.config.run_id == run.config.run_id
    assert RunDirectory(tmp_path / "run").read_metrics() == {"value": 2.0}


# --------------------------------------------------------------------------------------------------
def test_the_task_function_with_its_environment_survives_cloudpickle(
    project: Project, tmp_path: Path
) -> None:
    setup = StudySetup.load_from_module_file(write_self_contained_study_module(project.path))
    run = setup.run_type(setup.resolve_runs()[0].config, project, write_to_console=False)
    task = partial(Executor._execute_run, environment=make_environment())

    transported_task = cloudpickle.loads(cloudpickle.dumps(task))
    transported_run = cloudpickle.loads(cloudpickle.dumps(run))
    state = transported_task(transported_run, RunDirectory(tmp_path / "run"))

    assert state is RunState.DONE


# --------------------------------------------------------------------------------------------------
def test_the_environment_record_survives_cloudpickle_unchanged() -> None:
    environment: Environment = make_environment()

    assert cloudpickle.loads(cloudpickle.dumps(environment)) == environment
