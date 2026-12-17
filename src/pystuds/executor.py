"""Execution of runs: one after the other in this process, or as a job array on SLURM.

The executor knows nothing about studies: it is given `Run` objects and their run directories.
Choosing which runs to execute is up to the caller. The executor is the only owner of the
clean-up of earlier attempts: before a run starts (in process, or in its SLURM job), the files of
any earlier attempt in its run directory are removed (an active status stays, see
`RunDirectory.clear_for_new_attempt`). Before a SLURM job may start, the executor records the run
as `SUBMITTED`, and a job that is lost (killed, timed out) is recorded as `FAILED`.

The executor knows no package manager and no numerical library. What a SLURM task needs besides
Python (the command that starts the interpreter, thread counts, caches, a module system) is given
in the settings. Messages go to the `logging` logger of this module; the application decides where
they are shown.

Classes:
    SlurmSettings: Run the tasks as a SLURM job array.
    Executor: Execute runs in their run directories.
"""

import logging
import re
import shlex
import traceback
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import submitit

from pystuds.directories import RunDirectory, RunState
from pystuds.provenance import Environment
from pystuds.run import Run

LOGGER = logging.getLogger(__name__)
DIVIDER_WIDTH = 100
ENVIRONMENT_VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


# ==================================================================================================
@dataclass(frozen=True)
class SlurmSettings:
    """Run the tasks on the SLURM cluster as a job array.

    Attributes:
        time_min (int): Wall-clock limit per run, in minutes.
        cpus_per_task (int): Cores per run.
        mem_gb (int | None): Memory per run in GB; the cluster default if `None`.
        partition (str | None): SLURM partition; the cluster default if `None`.
        gpus_per_task (int): GPUs per run; `0` requests none.
        max_parallel (int | None): Maximum number of runs executing at once; unlimited if `None`.
        python_command (str | None): The command that starts Python in the tasks, e.g. one that
            runs the interpreter of a particular environment; the interpreter of the submitting
            process if `None`. Anything it needs, such as installing that environment, is done
            by the caller before submitting.
        setup_commands (tuple[str, ...]): Shell lines that run in the job script before Python
            starts, e.g. `module load`. Defaults to none.
        environment_variables (dict[str, str]): Variables exported in the job script before Python
            starts, e.g. the thread counts of numerical libraries. They are exported before the
            `setup_commands`. They are not in the environment of the submission itself. Defaults
            to none.
    """

    time_min: int = 240
    cpus_per_task: int = 4
    mem_gb: int | None = None
    partition: str | None = None
    gpus_per_task: int = 0
    max_parallel: int | None = None
    python_command: str | None = None
    setup_commands: tuple[str, ...] = ()
    environment_variables: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.gpus_per_task < 0:
            raise ValueError(f"gpus_per_task must not be negative, got {self.gpus_per_task}.")
        invalid = [
            name
            for name in self.environment_variables
            if not ENVIRONMENT_VARIABLE_NAME.fullmatch(name)
        ]
        if invalid:
            raise ValueError(f"Not valid names of environment variables: {invalid}.")


# ==================================================================================================
class Executor:
    """Executes runs one after the other in this process, or as a SLURM job array via `submitit`.

    SLURM tasks run in the file system of the submitting process, so the project and the
    environment must be reachable from the compute nodes (shared file system).

    Attributes:
        settings (SlurmSettings | None): The SLURM resources, or `None` to run in this process.
    """

    def __init__(self, settings: SlurmSettings | None, job_dir: Path, job_name: str) -> None:
        """Create an executor.

        Args:
            settings (SlurmSettings | None): The SLURM resources, or `None` to run the runs one
                after the other in this process, with console output.
            job_dir (Path): Where submitit writes its job folders and logs (SLURM only).
            job_name (str): Name of the jobs on the cluster (SLURM only).
        """
        self.settings = settings
        self._job_dir = job_dir
        self._job_name = job_name

    # ----------------------------------------------------------------------------------------------
    def run(
        self,
        runs: Sequence[Run],
        directories: Sequence[RunDirectory],
        environment: Environment,
        wait: bool = True,
    ) -> list[RunState]:
        """Execute the runs, each in its run directory.

        Args:
            runs (Sequence[Run]): The runs to execute.
            directories (Sequence[RunDirectory]): The run directory of each run; the files of an
                earlier attempt are removed.
            environment (Environment): The environment recorded by every run, collected once by
                the caller.
            wait (bool): Whether to wait for the runs to finish. `False` queues the runs and
                returns, which is only possible on SLURM, where the scheduler owns the jobs.
                Defaults to `True`.

        Returns:
            list[RunState]: The final state of each run, `DONE` or `FAILED`, or `SUBMITTED` if not
                waiting.

        Raises:
            ValueError: If `runs` and `directories` differ in length, or if not waiting without
                SLURM settings.
        """
        if len(runs) != len(directories):
            raise ValueError(f"Got {len(runs)} runs but {len(directories)} run directories.")
        if not wait and self.settings is None:
            raise ValueError("Not waiting requires SlurmSettings, got None (local).")
        if not runs:
            return []
        if self.settings is None:
            return self._run_locally(runs, directories, environment)
        return self._run_on_slurm(self.settings, runs, directories, environment, wait)

    # ----------------------------------------------------------------------------------------------
    @staticmethod
    def _execute_run(run: Run, directory: RunDirectory, environment: Environment) -> RunState:
        """Execute one run in its run directory, after removing the files of an earlier attempt.

        This is the function of every task, in process and on SLURM. A failure is recorded in the
        status record of the run and reported, not raised.
        """
        directory.clear_for_new_attempt()
        state = run.execute(directory, environment)
        if state == RunState.FAILED:
            LOGGER.error(
                f"Run {run.config.run_id} failed, see its status record in {directory.path}"
            )
        return state

    # ----------------------------------------------------------------------------------------------
    def _run_locally(
        self, runs: Sequence[Run], directories: Sequence[RunDirectory], environment: Environment
    ) -> list[RunState]:
        """Execute the runs one after the other in this process, a divider line before each."""
        states: list[RunState] = []
        for number, (run, directory) in enumerate(zip(runs, directories, strict=True), start=1):
            title = f" Run {number}/{len(runs)}: {run.config.run_id} "
            LOGGER.info(f"\n{title:=^{DIVIDER_WIDTH}}\n")
            states.append(self._execute_run(run, directory, environment))
        return states

    # ----------------------------------------------------------------------------------------------
    def _run_on_slurm(
        self,
        settings: SlurmSettings,
        runs: Sequence[Run],
        directories: Sequence[RunDirectory],
        environment: Environment,
        wait: bool,
    ) -> list[RunState]:
        """Submit the runs as one SLURM job array; wait for the jobs if `wait`."""
        for directory in directories:
            directory.record_submitted()
        # The command that starts Python is an argument of the constructor, not a job parameter.
        executor_arguments = (
            {} if settings.python_command is None else {"slurm_python": settings.python_command}
        )
        executor = submitit.AutoExecutor(
            folder=self._job_dir, cluster="slurm", **executor_arguments
        )
        parameters: dict[str, object] = {
            "name": self._job_name,
            "timeout_min": settings.time_min,
            "cpus_per_task": settings.cpus_per_task,
            "mem_gb": settings.mem_gb,
            "slurm_partition": settings.partition,
            "slurm_gres": f"gpu:{settings.gpus_per_task}" if settings.gpus_per_task else None,
            "slurm_array_parallelism": settings.max_parallel,
            "slurm_setup": [
                *(
                    f"export {name}={shlex.quote(value)}"
                    for name, value in settings.environment_variables.items()
                ),
                *settings.setup_commands,
            ],
        }
        try:
            executor.update_parameters(**{k: v for k, v in parameters.items() if v is not None})
            jobs = executor.map_array(
                partial(self._execute_run, environment=environment), list(runs), list(directories)
            )
        except BaseException as error:
            # No job exists, so the runs are not queued: do not leave them looking active.
            for directory in directories:
                directory.record_failure(error, traceback.format_exc())
            raise

        if not wait:
            LOGGER.info(f"Submitted {len(jobs)} runs: {[job.job_id for job in jobs]}")
            return [RunState.SUBMITTED] * len(jobs)
        states = []
        for job, directory in zip(jobs, directories, strict=True):
            try:
                states.append(job.result())
            except Exception as error:  # the job was lost (killed, timed out), not just failed
                LOGGER.error(f"Job {job.job_id} failed: {str(error)[:500]}")
                recorded_state = directory.read_state()
                if recorded_state in (RunState.DONE, RunState.FAILED):
                    # The run recorded its own end before the job went wrong: the record of the
                    # run is the truth, and is what is returned.
                    states.append(recorded_state)
                    continue
                # The job died before it could record its end.
                directory.record_failure(error, traceback.format_exc())
                states.append(RunState.FAILED)
        return states
