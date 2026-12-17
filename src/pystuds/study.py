"""Studies: the definition of a study, and a study written to disk.

A study is a run type, a base configuration and a sweep over it. `StudySetup` is what a study module
(a Python file) defines as `STUDY`, together with the settings for executing it (local or SLURM
resources) and the root directory of the study. It resolves into a fixed, ordered list of runs.

`Study` is a study written to disk: creating it, executing its runs, plotting and summarizing
them (see `directories` for the layout). `Study.create` resolves the module into the run list and
writes the study record, including the environment. A study outlives the code it was created
with, so a loaded `Study` is built from this record and not from the module: reading (states, run
table, plots) works whatever changed since. Executing runs looks each run up by its id, which is the
identity of its configuration and of its results, among the runs that the module resolved to when
the `Study` was created or loaded. A `Study` does not notice edits of the module after that: load it
again (`Study.load`) to work with the edited module. `Study.extend` adds runs the module resolves to
now that the study does not have, e.g. after a sweep was widened.

Classes:
    ResolvedRun: One run of a resolved study, with its configuration.
    RecordedRun: One run of a study as recorded at its creation or extension.
    RunOutcome: What became of a run in an execution request.
    StudySetup: Run type, base configuration, sweep and description.
    Study: A study directory together with the study setup it was created from.
"""

import csv
import importlib.util
import json
import logging
import re
import shutil
import warnings
from dataclasses import asdict, dataclass
from enum import StrEnum
from functools import cached_property
from pathlib import Path
from typing import Any, ClassVar, Self

from pystuds.config import TYPE_KEY, ConfigCodec, JsonValue, RunConfig, format_config_tree
from pystuds.directories import (
    RESULTS_DIR_NAME,
    RunState,
    StudyDirectory,
    format_current_time,
    write_json_record,
)
from pystuds.executor import Executor, SlurmSettings
from pystuds.project import Project
from pystuds.provenance import Environment, archive_environment
from pystuds.run import Run
from pystuds.sweeps import SweepNode

LOGGER = logging.getLogger(__name__)
STUDY_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
RUN_TABLE_FILE_NAME = "run_table.csv"


# ==================================================================================================
@dataclass(frozen=True)
class ResolvedRun:
    """One run of a resolved study.

    Attributes:
        index (int): Position in the run list.
        run_id (str): Content hash of `config`.
        config (RunConfig): Complete configuration of the run.
        overrides (dict[str, Any]): The swept parameters of this run, by dotted path.
    """

    index: int
    run_id: str
    config: RunConfig
    overrides: dict[str, Any]


# ==================================================================================================
@dataclass(frozen=True)
class RecordedRun:
    """One run of a study as recorded at its creation or extension.

    Attributes:
        index (int): Position in the run list.
        run_id (str): Content hash of the configuration of the run.
        overrides (dict[str, JsonValue]): The swept parameters of this run, by dotted path, in
            their JSON form (see `ConfigCodec.encode`).
    """

    index: int
    run_id: str
    overrides: dict[str, JsonValue]


# ==================================================================================================
class RunOutcome(StrEnum):
    """What became of one run in an execution request.

    `DONE`, `FAILED` and `SUBMITTED` are the states the executor leaves the run in. `SKIPPED`
    (already done) and `ACTIVE` (submitted or running) are runs the request did not start.
    """

    DONE = "done"
    FAILED = "failed"
    SUBMITTED = "submitted"
    SKIPPED = "skipped"
    ACTIVE = "active"


# ==================================================================================================
@dataclass(frozen=True)
class StudySetup:
    """A run type, the base configuration of its runs, the sweep over it, and a description.

    Attributes:
        name (str): Name of the study, also the name of its directory.
        description (str): What the study investigates and computes.
        run_type (type[Run]): The run type of all runs of the study.
        base (RunConfig): Configuration of all runs before the sweep is applied; fixes all
            parameters that are common to the runs.
        sweep (SweepNode): The parameter variations.
        root (Path): The study directory, conventionally named after the study. Relative to the
            project root, or absolute (see `Project.resolve_path`). Other studies find the
            runs of this one through it. A study module should give it relative to itself with
            `Project.path_relative_to_module`, which makes it relative to the project root if
            it lies inside it. This keeps the run ids independent of where the project is checked
            out: the run id is a hash of the configuration, paths included, and a study that
            reads the results of another one (see `results_directories`) gets the paths in its
            configurations from that study's `root`. With an absolute `root` the checkout location
            would end up in the run ids. Not part of a run's identity.
        executor (SlurmSettings | None): The SLURM resources of the runs, or `None` to execute them
            one after the other in this process. Not part of a run's identity.
    """

    name: str
    description: str
    run_type: type[Run]
    base: RunConfig
    sweep: SweepNode
    root: Path
    executor: SlurmSettings | None = None

    def __post_init__(self) -> None:
        if not STUDY_NAME_PATTERN.fullmatch(self.name):
            raise ValueError(
                f"Study name must match {STUDY_NAME_PATTERN.pattern}, got {self.name!r}."
            )
        if not isinstance(self.base, self.run_type.config_type):
            raise TypeError(
                f"{self.run_type.__name__} needs a {self.run_type.config_type.__name__} as base, "
                f"got {type(self.base).__name__}."
            )

    # ----------------------------------------------------------------------------------------------
    @property
    def run_type_path(self) -> str:
        """The run type as ``module:Class``."""
        return f"{self.run_type.__module__}:{self.run_type.__qualname__}"

    # ----------------------------------------------------------------------------------------------
    @classmethod
    def load_from_module_file(cls, module_path: Path) -> Self:
        """Load the study a study module file defines.

        The module is executed as a script, outside of `sys.modules`. The code it imports (the run
        types) is not archived with a study: the commit and the patch of uncommitted changes in the
        recorded environment cover it.

        Args:
            module_path (Path): Python file defining `STUDY`.

        Returns:
            Self: The study.

        Raises:
            ValueError: If the file does not define a `StudySetup` named `STUDY`.
        """
        spec = importlib.util.spec_from_file_location(f"study_{module_path.stem}", module_path)
        if spec is None or spec.loader is None:
            raise ValueError(f"Cannot load a study from {module_path}.")
        module = importlib.util.module_from_spec(spec)
        # Compiled from the source text, not loaded through the bytecode cache, which is validated
        # by modification time (seconds) and size and can serve a module that was just edited.
        exec(
            compile(module_path.read_text(encoding="utf-8"), str(module_path), "exec"),
            module.__dict__,
        )
        study = getattr(module, "STUDY", None)
        if not isinstance(study, cls):
            raise ValueError(f"{module_path} must define STUDY as a {cls.__name__}.")
        return study

    # ----------------------------------------------------------------------------------------------
    def resolve_runs(self) -> list[ResolvedRun]:
        """Expand the sweep into the ordered run list.

        The expansion is computed once per setup, which is frozen, so looking up many runs (see
        `run_directory`) does not expand the sweep and hash every configuration each time.

        Returns:
            list[ResolvedRun]: One entry per run.

        Raises:
            ValueError: If two runs resolve to the same configuration, or an override path is
                invalid.
            TypeError: If an override value does not fit the type of its field.
        """
        return list(self._resolved_runs)

    # ----------------------------------------------------------------------------------------------
    @cached_property
    def _resolved_runs(self) -> tuple[ResolvedRun, ...]:
        """The expansion of the sweep; see `resolve_runs`."""
        runs: list[ResolvedRun] = []
        seen: dict[str, int] = {}
        for index, overrides in enumerate(self.sweep.expand_overrides()):
            config = self.base.with_overrides(overrides)
            run_id = config.run_id
            if run_id in seen:
                raise ValueError(
                    f"Runs {seen[run_id]} and {index} have the same run id {run_id}: identical "
                    "configurations (or, very unlikely, a hash collision)."
                )
            seen[run_id] = index
            runs.append(ResolvedRun(index, run_id, config, overrides))
        return tuple(runs)

    # ----------------------------------------------------------------------------------------------
    def run_directories(self) -> list[Path]:
        """The run directories of all runs, in order, as they exist once the study is created.

        This lets a study refer to the results of another one, e.g. an analysis study to the
        runs that produced its data. The paths are relative if `root` is.

        Returns:
            list[Path]: One run directory per run.
        """
        study_directory = StudyDirectory(self.root)
        return [study_directory.run_directory(run.run_id).path for run in self.resolve_runs()]

    # ----------------------------------------------------------------------------------------------
    def results_directories(self) -> list[Path]:
        """The result directories of all runs, in order (see `run_directories`).

        A study that reads the output files of another one points at these.
        """
        return [run_directory / RESULTS_DIR_NAME for run_directory in self.run_directories()]

    # ----------------------------------------------------------------------------------------------
    def run_directory(self, config: RunConfig) -> Path:
        """The run directory of the run with this configuration (see `run_directories`).

        Raises:
            ValueError: If the study has no run with this configuration.
        """
        if config.run_id not in {run.run_id for run in self._resolved_runs}:
            raise ValueError(
                f"Study {self.name!r} has no run with the configuration {config.run_id}."
            )
        return StudyDirectory(self.root).run_directory(config.run_id).path

    # ----------------------------------------------------------------------------------------------
    def results_directory(self, config: RunConfig) -> Path:
        """The result directory of the run with this configuration.

        Raises:
            ValueError: If the study has no run with this configuration.
        """
        return self.run_directory(config) / RESULTS_DIR_NAME

    # ----------------------------------------------------------------------------------------------
    def _describe_executor(self) -> str:
        """The executor settings as `SlurmSettings(name = value, ...)`, or `local`."""
        if self.executor is None:
            return "local"
        settings = ConfigCodec.encode(self.executor)
        entries = ", ".join(
            f"{key} = {value}" for key, value in settings.items() if key != TYPE_KEY
        )
        return f"{settings[TYPE_KEY]}({entries})"

    # ----------------------------------------------------------------------------------------------
    def describe(self) -> str:
        """Text overview: description, run type, number of runs, base configuration and sweep."""
        return "\n".join(
            [
                f"Study {self.name}",
                self.description,
                "",
                f"run type  : {self.run_type_path}",
                f"num runs  : {len(self.resolve_runs())}",
                f"executor  : {self._describe_executor()}",
                "",
                "Base configuration",
                format_config_tree(self.base.to_json_dict()),
                "",
                "Sweep",
                self.sweep.describe(level=1),
            ]
        )


# ==================================================================================================
class Study:
    """A study directory together with the study definition it was created from.

    The runs are those recorded at creation and extension, not those the module resolves to now (see
    `execute_runs` and `extend`). The setup is read from the module once, when the study is created
    or loaded; to pick up later edits of the module, load the study again.

    Attributes:
        project (Project): The project the study belongs to.
        directory (StudyDirectory): The directory of the study.
        setup (StudySetup): The study as defined by its module when the `Study` was created or
            loaded.
        runs (list[RecordedRun]): The runs of the study as recorded.
    """

    _OUTCOME_OF_EXECUTED_STATE: ClassVar[dict[RunState, RunOutcome]] = {
        RunState.DONE: RunOutcome.DONE,
        RunState.FAILED: RunOutcome.FAILED,
        RunState.SUBMITTED: RunOutcome.SUBMITTED,
    }

    def __init__(
        self,
        project: Project,
        directory: StudyDirectory,
        setup: StudySetup,
        runs: list[RecordedRun],
    ) -> None:
        """Bind a study definition to the directory created for it."""
        self.project = project
        self.directory = directory
        self.setup = setup
        self.runs = runs

    # ----------------------------------------------------------------------------------------------
    @classmethod
    def create(cls, module_path: Path, project: Project) -> Self:
        """Resolve a study module and write its study record, before any run starts.

        The study directory (`root`) may already exist, e.g. as the folder holding the study
        module; the record `<root>/study/` is built under a temporary name inside it and moved into
        place at the end, so a failure or an interruption never leaves a half-written study behind.

        Args:
            module_path (Path): Python file defining `STUDY`.
            project (Project): The project the study belongs to.

        Returns:
            Self: The new study.

        Raises:
            FileExistsError: If the study has already been created, i.e. `<root>/study/` exists.
            FileNotFoundError: If input files of a run are missing, e.g. because the study it reads
                from has not been run.
            ValueError: If a configuration does not survive its JSON form.
        """
        setup = StudySetup.load_from_module_file(module_path)
        directory = StudyDirectory(project.resolve_path(setup.root))
        if directory.study_record_dir.exists():
            raise FileExistsError(f"Study already created, {directory.study_record_dir} exists.")
        resolved_runs = setup.resolve_runs()
        cls._check_runs_can_start(setup, project, resolved_runs)
        runs = cls._record_runs(resolved_runs, first_index=0)
        temporary_directory = StudyDirectory(directory.path / ".creating")
        shutil.rmtree(temporary_directory.path, ignore_errors=True)
        try:
            cls._write_description(temporary_directory, setup, runs, module_path, project)
            temporary_directory.study_record_dir.rename(directory.study_record_dir)
        finally:
            shutil.rmtree(temporary_directory.path, ignore_errors=True)
        return cls(project, directory, setup, runs)

    # ----------------------------------------------------------------------------------------------
    @classmethod
    def load(cls, module_path: Path, project: Project) -> Self:
        """Load a study from its module and its record.

        Only the run type and the settings are taken from the module; the runs are those recorded
        at creation. A study module that no longer resolves to them (the code changed) therefore
        does not prevent reading the study.

        Args:
            module_path (Path): Python file defining `STUDY`.
            project (Project): The project the study belongs to.

        Raises:
            FileNotFoundError: If the study has not been created in the root of its module.
        """
        setup = StudySetup.load_from_module_file(module_path)
        directory = StudyDirectory(project.resolve_path(setup.root))
        if not directory.study_record_path.exists():
            raise FileNotFoundError(f"Study {setup.name!r} has not been created in {setup.root}.")
        record = json.loads(directory.study_record_path.read_text())
        runs = [
            RecordedRun(index, entry["run_id"], entry["overrides"])
            for index, entry in enumerate(record["runs"])
        ]
        return cls(project, directory, setup, runs)

    # ----------------------------------------------------------------------------------------------
    def extend(self) -> list[RecordedRun]:
        """Add the runs the setup of this study resolves to that the study does not have yet.

        This is how a study grows, e.g. after a value is added to a sweep. Runs are added by id: a
        run keeps its identity, its results and its index, and the new ones get the next indices,
        whatever their position in the resolved list. Runs of the study that the module no longer
        resolves to stay in the study; they cannot be executed (see `execute_runs`). The record
        keeps the description, sweep and base configuration of the setup as it is now, and notes
        the extension. The environment recorded at creation stays; every run records its own.

        Returns:
            list[RecordedRun]: The added runs; empty if the study has them all.

        Raises:
            FileNotFoundError: If input files of a new run are missing.
            ValueError: If the configuration of a new run does not survive its JSON form.
        """
        recorded_ids = {run.run_id for run in self.runs}
        new_runs = [run for run in self.setup.resolve_runs() if run.run_id not in recorded_ids]
        if not new_runs:
            return []
        self._check_runs_can_start(self.setup, self.project, new_runs)
        added = self._record_runs(new_runs, first_index=len(self.runs))
        record = json.loads(self.directory.study_record_path.read_text())
        record["description"] = self.setup.description
        record["runs"] += [{"run_id": run.run_id, "overrides": run.overrides} for run in added]
        record["sweep"] = self.setup.sweep.to_json_dict()
        record["base_config"] = self.setup.base.to_json_dict()
        record.setdefault("extensions", []).append(
            {"time": format_current_time(), "run_ids": [run.run_id for run in added]}
        )
        write_json_record(self.directory.study_record_path, record)
        self.runs = [*self.runs, *added]
        return added

    # ----------------------------------------------------------------------------------------------
    def read_states(self) -> dict[int, RunState]:
        """The state of every run, by run index."""
        return {
            run.index: self.directory.run_directory(run.run_id).read_state() for run in self.runs
        }

    # ----------------------------------------------------------------------------------------------
    def execute_runs(
        self,
        indices: list[int] | None = None,
        force: bool = False,
        include_active: bool = False,
        wait: bool = True,
    ) -> dict[int, RunOutcome]:
        """Execute the unfinished runs.

        Finished runs are skipped unless forced, so executing again after failures only repeats
        the others. Runs that are submitted or running are skipped as well, because a second job
        would delete the files of the first; if their jobs have died (killed, node failure,
        interrupted submission), `include_active` restarts them.

        If the code or the environment differs from the one recorded at creation (commit,
        uncommitted changes, environment files, editable packages), a warning lists the differences
        before any run starts; every run records the environment it actually executed in.

        Args:
            indices (list[int] | None): Runs to consider (repeated indices count once); all runs if
                `None`.
            force (bool): Whether to also rerun finished runs. Defaults to `False`.
            include_active (bool): Whether to also restart submitted or running runs. Defaults to
                `False`.
            wait (bool): Whether to wait for the runs to finish; see `Executor.run`. Defaults to
                `True`.

        Returns:
            dict[int, RunOutcome]: Outcome by run index.

        Raises:
            ValueError: If an index is out of range, or if a run to execute is not among the runs
                the setup resolves to now (the module or the configuration classes changed). The
                run id is the identity of its results, so a run executes with exactly the
                configuration that has its id, however the rest of the module changed. Runs the
                module resolves to that are not in the study are not executed; see `extend`.
        """
        resolved_by_id = {run.run_id: run for run in self.setup.resolve_runs()}
        unrecorded = resolved_by_id.keys() - {run.run_id for run in self.runs}
        if unrecorded:
            warnings.warn(
                f"The study module resolves to {len(unrecorded)} runs that are not in the study; "
                "`Study.extend` adds them.",
                stacklevel=2,
            )
        selected = self._select_indices(indices)
        outcomes, pending = self._classify_runs(selected, force, include_active)
        unresolvable = [
            self.runs[index].run_id
            for index in pending
            if self.runs[index].run_id not in resolved_by_id
        ]
        if unresolvable:
            raise ValueError(
                f"The study module no longer resolves to the runs {unresolvable} of "
                f"{self.directory.path}: the module or the configuration classes changed. A run "
                "can only be executed with a configuration that has its id."
            )
        if pending:
            environment = Environment.collect_from_current_process(self.project)
            self._warn_if_environment_changed(environment)
            executor = Executor(self.setup.executor, self.directory.job_dir, self.setup.name)
            states = executor.run(
                [
                    self.setup.run_type(
                        resolved_by_id[self.runs[index].run_id].config, self.project
                    )
                    for index in pending
                ],
                [self.directory.run_directory(self.runs[index].run_id) for index in pending],
                environment,
                wait,
            )
            outcomes.update(
                (index, self._OUTCOME_OF_EXECUTED_STATE[state])
                for index, state in zip(pending, states, strict=True)
            )
        return dict(sorted(outcomes.items()))

    # ----------------------------------------------------------------------------------------------
    def plot_finished_runs(self, index: int | None = None) -> list[int]:
        """Plot the finished runs; unfinished ones are skipped.

        The configuration of a run is the one recorded in its run directory. A run whose plotting
        fails is reported and does not stop the others.

        Args:
            index (int | None): Only this run; all runs if `None`.

        Returns:
            list[int]: The indices of the runs that were plotted.

        Raises:
            ValueError: If `index` is out of range.
        """
        selected = self._select_indices(None if index is None else [index])
        plotted = []
        for run in (self.runs[position] for position in selected):
            directory = self.directory.run_directory(run.run_id)
            if directory.read_state() != RunState.DONE:
                continue
            LOGGER.info(f"Plotting run {run.index} ({run.run_id})")
            try:
                config = self.setup.run_type.config_type.from_json_dict(
                    directory.read_config(), ignore_unknown_fields=True
                )
                directory.plots_path.mkdir(parents=True, exist_ok=True)
                self.setup.run_type(config, self.project).report(directory)
            except Exception:
                LOGGER.exception(f"Plotting run {run.index} failed")
                continue
            plotted.append(run.index)
        return plotted

    # ----------------------------------------------------------------------------------------------
    def build_run_table(self) -> list[dict[str, Any]]:
        """The cross-run table, one row per run.

        A row has `index`, `run_id`, `state`, the swept parameters and the metrics. Swept parameters
        are entries named by their dotted path (config objects by class name), metrics are entries
        of their own. Runs that are not `done` have no metrics. The table is regenerated from the
        run directories whenever it is wanted.

        Raises:
            ValueError: If a metric has the name of another entry.
        """
        states = self.read_states()
        rows = []
        for run in self.runs:
            row: dict[str, Any] = {
                "index": run.index,
                "run_id": run.run_id,
                "state": states[run.index].value,
            }
            for path, value in run.overrides.items():
                row[path] = self._to_table_value(value)
            metrics = self.directory.run_directory(run.run_id).read_metrics()
            clashes = row.keys() & metrics.keys()
            if clashes:
                raise ValueError(
                    f"Metrics of run {run.index} clash with columns: {sorted(clashes)}."
                )
            row.update(metrics)
            rows.append(row)
        return rows

    # ----------------------------------------------------------------------------------------------
    def write_run_table(self) -> Path:
        """Write the run table to `<study>/summary/run_table.csv` and return its path.

        The columns are the keys of all rows in order of first appearance; a run without a
        metric has an empty cell.
        """
        rows = self.build_run_table()
        columns = list(dict.fromkeys(key for row in rows for key in row))
        self.directory.summary_dir.mkdir(exist_ok=True)
        table_path = self.directory.summary_dir / RUN_TABLE_FILE_NAME
        with table_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        return table_path

    # ----------------------------------------------------------------------------------------------
    def _select_indices(self, indices: list[int] | None) -> list[int]:
        """The run indices to consider, without repeats; all runs if `indices` is `None`.

        Raises:
            ValueError: If an index is out of range.
        """
        if indices is None:
            return list(range(len(self.runs)))
        for index in indices:
            if not 0 <= index < len(self.runs):
                raise ValueError(f"Run index {index} is out of range for {len(self.runs)} runs.")
        return list(dict.fromkeys(indices))

    # ----------------------------------------------------------------------------------------------
    def _classify_runs(
        self, selected: list[int], force: bool, include_active: bool
    ) -> tuple[dict[int, RunOutcome], list[int]]:
        """Split the selected runs into those that are not started and those to execute.

        Returns:
            tuple[dict[int, RunOutcome], list[int]]: The outcomes of the runs that are not started
                (`SKIPPED`, `ACTIVE`), and the indices of the runs to execute.
        """
        outcomes: dict[int, RunOutcome] = {}
        pending: list[int] = []
        for index in selected:
            state = self.directory.run_directory(self.runs[index].run_id).read_state()
            if state == RunState.DONE and not force:
                outcomes[index] = RunOutcome.SKIPPED
            elif state.is_active and not include_active:
                outcomes[index] = RunOutcome.ACTIVE
            else:
                pending.append(index)
        return outcomes, pending

    # ----------------------------------------------------------------------------------------------
    @staticmethod
    def _to_table_value(value: JsonValue) -> Any:
        """Convert a swept value to a table cell; config objects become their class name."""
        if isinstance(value, dict) and TYPE_KEY in value:
            return value[TYPE_KEY]
        if value is None or isinstance(value, bool | int | float | str):
            return value
        return str(value)

    # ----------------------------------------------------------------------------------------------
    @staticmethod
    def _check_runs_can_start(setup: StudySetup, project: Project, runs: list[ResolvedRun]) -> None:
        """Check that the configurations survive their JSON form and that the inputs exist.

        Raises:
            FileNotFoundError: If input files of the runs are missing, e.g. because the study it
                reads from has not been run.
            ValueError: If a configuration does not survive its JSON form.
        """
        missing_files: set[Path] = set()
        for run in runs:
            if setup.run_type.config_type.from_json_dict(run.config.to_json_dict()) != run.config:
                raise ValueError(f"The configuration of run {run.run_id} does not survive JSON.")
            input_files = setup.run_type(run.config, project).input_files()
            missing_files.update(
                path for path in map(project.resolve_path, input_files) if not path.exists()
            )
        if missing_files:
            listed = "\n  ".join(str(path) for path in sorted(missing_files))
            raise FileNotFoundError(f"Input files of the runs are missing:\n  {listed}")

    # ----------------------------------------------------------------------------------------------
    @staticmethod
    def _record_runs(runs: list[ResolvedRun], first_index: int) -> list[RecordedRun]:
        """The records of resolved runs, numbered from `first_index` in the given order."""
        return [
            RecordedRun(
                first_index + position,
                run.run_id,
                {path: ConfigCodec.encode(value) for path, value in run.overrides.items()},
            )
            for position, run in enumerate(runs)
        ]

    # ----------------------------------------------------------------------------------------------
    def _warn_if_environment_changed(self, environment: Environment) -> None:
        """Warn if the code or the environment differs from the state at creation.

        A study can be continued long after it was created, so its runs may stem from different
        code states; every run records the environment it executed in.
        """
        recorded = json.loads(self.directory.environment_path.read_text())
        differences = environment.find_differences(recorded)
        if differences:
            lines = "\n  ".join(differences)
            warnings.warn(
                f"The code differs from the state recorded when the study was created:\n  {lines}",
                stacklevel=3,
            )

    # ----------------------------------------------------------------------------------------------
    @staticmethod
    def _write_description(
        directory: StudyDirectory,
        setup: StudySetup,
        runs: list[RecordedRun],
        module_path: Path,
        project: Project,
    ) -> None:
        """Write the study description and the environment into `directory`."""
        environment = Environment.collect_from_current_process(project)
        environment_files = archive_environment(environment, project, directory.environment_dir)
        write_json_record(
            directory.study_record_path,
            {
                "name": setup.name,
                "description": setup.description,
                "created": format_current_time(),
                "module": str(project.relative_path_if_inside(module_path)),
                "executor": ConfigCodec.encode(setup.executor),
                "run_type": setup.run_type_path,
                "runs": [{"run_id": run.run_id, "overrides": run.overrides} for run in runs],
                "sweep": setup.sweep.to_json_dict(),
                "base_config": setup.base.to_json_dict(),
                "outputs": setup.run_type.outputs,
                "environment_files": environment_files,
            },
        )
        write_json_record(directory.environment_path, asdict(environment))
