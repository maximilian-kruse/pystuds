"""Template of a run: the generic wrapper around the computation of one configuration.

A run leaves a record of itself next to its data: the configuration, metadata, status, log and
metrics, written through its `RunDirectory`.

Classes:
    StepReporter: Numbers the steps of a run and logs each with its wall-clock time.
    Run: Abstract run, paired with its configuration type.

Type aliases:
    Metrics: The scalar metrics of a run.
"""

import logging
import sys
import time
import traceback
from abc import ABC, abstractmethod
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import ClassVar

import numpy as np

from pystuds.config import RunConfig
from pystuds.directories import RunDirectory, RunState, format_current_time
from pystuds.project import Project
from pystuds.provenance import Environment, RunMetadata

type Metrics = dict[str, float | bool | int | str]


# ==================================================================================================
class StepReporter:
    """Numbers the steps of a run and logs each with its wall-clock time.

    A helper for `Run._execute`: `with steps.step("Loading data"):` logs `[1] Loading data ...` on
    entry and `done in <t> s` on a normal exit; the next step is `[2]`, and so on. If the body
    raises, no completion line is logged and the exception propagates.
    """

    def __init__(self, logger: logging.Logger) -> None:
        """Report the steps of a run to `logger`."""
        self._logger = logger
        self._num_started_steps = 0

    # ----------------------------------------------------------------------------------------------
    @contextmanager
    def step(self, description: str) -> Generator[None]:
        """Report the next step of the run: its numbered description, then its duration.

        Args:
            description (str): What the step does.

        Yields:
            None: Control to the body of the step.
        """
        self._num_started_steps += 1
        self._logger.info(f"[{self._num_started_steps}] {description} ...")
        start = time.perf_counter()
        yield
        self._logger.info(f"      done in {time.perf_counter() - start:.2f} s")


# ==================================================================================================
class Run[ConfigT: RunConfig](ABC):
    """A run: a pure function of one configuration, writing everything into its run directory.

    `execute` is the template method: it records the configuration, metadata, status, log and
    metrics, and calls `_execute` for the actual computation. A subclass names its configuration
    type as the generic argument (`class MyRun(Run[MyConfig])`), sets `config_type` to the same
    class and `outputs`, and implements `_execute`, `report` and `input_files`.

    Attributes:
        config_type (type[RunConfig]): The configuration class this run is paired with; set by the
            subclass, next to the generic argument that types `config`.
        outputs (dict[str, str]): Description of the result files a run writes, by path relative
            to the `results/` directory of the run. A key ending in `/` (or naming a directory)
            stands for everything below it. `execute` checks the files that were written against
            it (see `_check_outputs`).
        optional_outputs (frozenset[str]): The keys of `outputs` that a run may legitimately not
            write, e.g. because of a setting; empty by default.
        config (ConfigT): The configuration of this run.
        project (Project): The project the run belongs to. Paths in the configuration are relative
            to its root: a run resolves them with `project.resolve_path`.
        write_to_console (bool): Whether progress is also printed to the console.
    """

    config_type: ClassVar[type[RunConfig]]
    outputs: ClassVar[dict[str, str]]
    optional_outputs: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, config: ConfigT, project: Project, write_to_console: bool = True) -> None:
        """Pair the run with its configuration and its project.

        Args:
            config (ConfigT): Run configuration; must be an instance of `config_type`.
            project (Project): The project the run belongs to.
            write_to_console (bool): Whether progress is also printed to the console. Defaults to
                `True`.

        Raises:
            TypeError: If the subclass does not define `config_type` and `outputs`, or if
                `config` is not an instance of `config_type`.
            ValueError: If `optional_outputs` names files that are not in `outputs`.
        """
        for name in ("config_type", "outputs"):
            if not hasattr(type(self), name):
                raise TypeError(f"{type(self).__name__} must define {name}.")
        unknown_optional = self.optional_outputs - self.outputs.keys()
        if unknown_optional:
            raise ValueError(
                f"{type(self).__name__}.optional_outputs names files that are not in outputs: "
                f"{sorted(unknown_optional)}."
            )
        if not isinstance(config, self.config_type):
            raise TypeError(
                f"{type(self).__name__} needs a {self.config_type.__name__}, "
                f"got {type(config).__name__}."
            )
        self.config = config
        self.project = project
        self.write_to_console = write_to_console

    # ----------------------------------------------------------------------------------------------
    def execute(self, directory: RunDirectory, environment: Environment) -> RunState:
        """Run in `directory` and record everything about the run there.

        Records `config.json` and `metadata.json` first, then runs with the log in `run.log`, and
        finally records `metrics.json` and the end state. An exception, including one while
        recording, is recorded as the `failed` state with its traceback, and not raised, so that a
        study can continue. An interruption (`KeyboardInterrupt`, `SystemExit`) is recorded the
        same way and then raised again. A run that is killed without a chance to record (out of
        memory, `SIGKILL`) stays `running`.

        Args:
            directory (RunDirectory): The run directory. Removing the files of an earlier attempt
                is the executor's job (`Executor`), except for the status and metrics, which are
                replaced.
            environment (Environment): The environment to record. It is collected once by whoever
                submits many runs, since it costs several git calls and a scan of all installed
                packages.

        Returns:
            RunState: The final state, `DONE` or `FAILED`.
        """
        directory.path.mkdir(parents=True, exist_ok=True)
        try:
            metadata = RunMetadata.collect_for_run(self.input_files(), environment, self.project)
            directory.record_start(self.config, asdict(metadata))
            with self._run_logger(directory) as logger:
                directory.results_path.mkdir(parents=True, exist_ok=True)
                metrics = self._execute(directory, logger)
                self._check_outputs(directory, logger)
            directory.record_success(self._as_plain_metrics(metrics))
        except BaseException as error:
            directory.record_failure(error, traceback.format_exc())
            if not isinstance(error, Exception):
                raise
            return RunState.FAILED
        return RunState.DONE

    # ----------------------------------------------------------------------------------------------
    @abstractmethod
    def input_files(self) -> list[Path]:
        """Files the run reads, whose content hashes are recorded in the metadata.

        Every run states its inputs explicitly; a run that reads no files returns an empty list.
        Relative paths are relative to the project root.
        """

    # ----------------------------------------------------------------------------------------------
    @abstractmethod
    def report(self, directory: RunDirectory) -> None:
        """Write plots of a finished run to `directory.plots_path`, which exists.

        Plotting may need packages that are not available on a cluster, so this is a separate
        step from `execute`.
        """

    # ----------------------------------------------------------------------------------------------
    @abstractmethod
    def _execute(self, directory: RunDirectory, logger: logging.Logger) -> Metrics:
        """Perform the computation, writing result files into `directory.results_path`.

        The results directory exists when this is called.

        Args:
            directory (RunDirectory): The run directory.
            logger (logging.Logger): Logger for progress output.

        Returns:
            Metrics: Scalar metrics of the run, stored as `metrics.json`.
        """

    # ----------------------------------------------------------------------------------------------
    @contextmanager
    def _run_logger(self, directory: RunDirectory) -> Generator[logging.Logger]:
        """Provide the logger of the run, after logging which run it is and its configuration.

        The logger is private to the run (not in the registry of `logging`). The log file is
        overwritten and its missing parent directories are created. The console, if wanted,
        shows messages from `INFO` on; the file also has the `DEBUG` ones, such as a traceback.

        Args:
            directory (RunDirectory): The run directory; the log goes to its `log_path`.

        Yields:
            logging.Logger: The logger, closed on exit. An exception in the body is logged (with
                its traceback in the log file only) and propagates.
        """
        log_path = directory.log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logger = logging.Logger(f"pystuds.run.{self.config.run_id}", level=logging.DEBUG)
        file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
        logger.addHandler(file_handler)
        if self.write_to_console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(logging.INFO)
            console_handler.setFormatter(logging.Formatter("%(message)s"))
            logger.addHandler(console_handler)
        try:
            logger.info(f"Run started {format_current_time()}")
            logger.info(f"Command: {' '.join(sys.argv)}")
            logger.info(f"Log file: {log_path}")
            logger.info("")
            logger.info(f"{type(self).__name__} {self.config.run_id}")
            logger.info(self.config.describe())
            logger.info("")
            try:
                yield logger
            except BaseException as error:
                logger.error(f"Run failed: {type(error).__name__}: {error}")
                logger.debug(traceback.format_exc())
                raise
        finally:
            for handler in list(logger.handlers):
                handler.close()
                logger.removeHandler(handler)

    # ----------------------------------------------------------------------------------------------
    def _check_outputs(self, directory: RunDirectory, logger: logging.Logger) -> None:
        """Compare the files the run wrote into `results/` with `outputs`.

        Args:
            directory (RunDirectory): The run directory, after `_execute`.
            logger (logging.Logger): Receives a warning for every written file that `outputs` does
                not cover, so that `outputs` stays the complete description of a run.

        Raises:
            FileNotFoundError: If a declared output, not in `optional_outputs`, was not written.
        """
        results = directory.results_path
        declared = {key.rstrip("/") for key in self.outputs}
        optional = {key.rstrip("/") for key in self.optional_outputs}
        missing = sorted(path for path in declared - optional if not (results / path).exists())
        if missing:
            raise FileNotFoundError(f"Declared outputs were not written: {missing}")
        written = [path.relative_to(results) for path in results.rglob("*") if path.is_file()]
        undeclared = sorted(
            path.as_posix()
            for path in written
            if not any(path.is_relative_to(declared_path) for declared_path in declared)
        )
        if undeclared:
            logger.warning(f"Files written but not listed in outputs: {undeclared}")

    # ----------------------------------------------------------------------------------------------
    @staticmethod
    def _as_plain_metrics(metrics: Mapping[str, object]) -> Metrics:
        """The metrics with numpy scalars converted to Python scalars.

        The values come from the code of the run, which is not checked against its type hints, and
        may be numpy scalars, so they are validated here and the parameter is not typed `Metrics`.

        Raises:
            TypeError: If a metric is not a scalar number, boolean or string, so that a bad metric
                fails the run with a clear message instead of a JSON error while recording.
        """
        plain: Metrics = {}
        for name, value in metrics.items():
            item = value.item() if isinstance(value, np.generic) else value
            if not isinstance(item, float | bool | int | str):
                raise TypeError(f"Metric {name!r} must be a scalar, got {type(value).__name__}.")
            plain[name] = item
        return plain
