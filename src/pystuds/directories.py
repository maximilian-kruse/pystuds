"""The directories of runs and studies on disk, and the state of a run.

::

    <study root>/                 StudyDirectory
      study/       study.json, environment.json,
                   environment/ (the archived files that specify the environment, source.patch)
      runs/<id>/                  RunDirectory: config.json, metadata.json, status.json, run.log,
                                  metrics.json, results/ (the files of the run), plots/
      summary/     written by `Study.write_run_table`
      jobs/        submitit job folders and logs

A run that was never submitted or started has no directory and counts as pending.

This module owns the layout above, the atomic writing of the JSON records and the format of
recorded times.

Functions:
    format_current_time: The current time as an ISO 8601 string with time zone.
    write_json_record: Write a JSON file atomically.

Classes:
    RunState: The states of a run.
    RunDirectory: One run's directory: its log, its JSON records, its configuration and state.
    StudyDirectory: A study's directory: its description and its run directories.
"""

import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pystuds.config import JsonValue, RunConfig

CONFIG_RECORD = "config.json"
METADATA_RECORD = "metadata.json"
METRICS_RECORD = "metrics.json"
STATUS_RECORD = "status.json"
LOG_FILE_NAME = "run.log"
RESULTS_DIR_NAME = "results"
PLOTS_DIR_NAME = "plots"

RUNS_DIR_NAME = "runs"
STUDY_RECORD_DIR_NAME = "study"
STUDY_RECORD = "study.json"
ENVIRONMENT_RECORD = "environment.json"
ENVIRONMENT_DIR_NAME = "environment"
SUMMARY_DIR_NAME = "summary"
JOB_DIR_NAME = "jobs"


# ==================================================================================================
def format_current_time() -> str:
    """The current time, ISO 8601 with time zone and second resolution."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


# --------------------------------------------------------------------------------------------------
def write_json_record(path: Path, data: JsonValue) -> None:
    """Write `data` as JSON via a temporary file and a rename, so readers never see a partial file.

    Missing parent folders are created. The temporary file is named after the process, so that
    concurrent writers of the same record do not clobber each other's temporary file.

    Args:
        path (Path): Target file.
        data (JsonValue): Plain JSON data; numpy scalars and the like are not accepted.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(temporary, path)


# ==================================================================================================
class RunState(StrEnum):
    """The state of a run; also its value in `status.json`.

    `SUBMITTED` is written by the submitter before a job may start, so that a queued run is told
    apart from one that was never submitted. `RUNNING` and `SUBMITTED` are the *active* states.
    """

    PENDING = "pending"
    SUBMITTED = "submitted"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"

    @property
    def is_active(self) -> bool:
        """Whether a job may currently be working on the run (or has died while doing so)."""
        return self in (RunState.SUBMITTED, RunState.RUNNING)


# ==================================================================================================
@dataclass(frozen=True)
class RunDirectory:
    """The directory of one run.

    The records (`config.json`, `metadata.json`, `metrics.json`, `status.json`, `run.log`) are
    directly in it. The run writes its result files into `results/` and its plots into `plots/`.

    Attributes:
        path (Path): The directory; it need not exist yet.
    """

    path: Path

    @property
    def results_path(self) -> Path:
        """The directory of the result files."""
        return self.path / RESULTS_DIR_NAME

    # ----------------------------------------------------------------------------------------------
    @property
    def plots_path(self) -> Path:
        """The directory of the plots."""
        return self.path / PLOTS_DIR_NAME

    # ----------------------------------------------------------------------------------------------
    @property
    def log_path(self) -> Path:
        """The log file of the run."""
        return self.path / LOG_FILE_NAME

    # ----------------------------------------------------------------------------------------------
    def clear_for_new_attempt(self) -> None:
        """Remove everything of a previous attempt, and its status unless the run is active.

        The status of an active run (`SUBMITTED` or `RUNNING`) is kept, so that a submitted run
        stays recognizable as active until its job records the start. Any other status is removed
        with the results it described: a `DONE` status must never outlive the files of its run,
        or a run that is stopped before it records its start would count as finished.
        """
        if not self.path.exists():
            return
        kept = STATUS_RECORD if self.read_state().is_active else None
        for entry in self.path.iterdir():
            if entry.name == kept:
                continue
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)
            else:
                entry.unlink()

    # ----------------------------------------------------------------------------------------------
    def record_submitted(self) -> None:
        """Record that a job for the run is queued and may start any time, as `SUBMITTED`."""
        self._write_state(RunState.SUBMITTED)

    # ----------------------------------------------------------------------------------------------
    def record_start(self, config: RunConfig, metadata: dict[str, Any]) -> None:
        """Record the configuration and metadata of a run that starts now, as `RUNNING`.

        The status starts afresh, and the metrics of any earlier attempt are removed, so that
        nothing of an earlier attempt can be mistaken for the result of this one.
        """
        (self.path / METRICS_RECORD).unlink(missing_ok=True)
        write_json_record(self.path / CONFIG_RECORD, config.to_json_dict())
        write_json_record(self.path / METADATA_RECORD, metadata)
        self._write_state(RunState.RUNNING, started=format_current_time())

    # ----------------------------------------------------------------------------------------------
    def record_success(self, metrics: dict[str, Any]) -> None:
        """Record the metrics and the end of a run that finished, as `DONE`."""
        write_json_record(self.path / METRICS_RECORD, metrics)
        self._write_state(
            RunState.DONE,
            started=self._read_status().get("started"),
            finished=format_current_time(),
        )

    # ----------------------------------------------------------------------------------------------
    def record_failure(self, error: BaseException, formatted_traceback: str) -> None:
        """Record that, and why, a run failed or was interrupted, as `FAILED`."""
        self._write_state(
            RunState.FAILED,
            started=self._read_status().get("started"),
            finished=format_current_time(),
            error=f"{type(error).__name__}: {error}",
            traceback=formatted_traceback,
        )

    # ----------------------------------------------------------------------------------------------
    def read_state(self) -> RunState:
        """The state of the run; `PENDING` if it has no status file."""
        status = self._read_status()
        return RunState(status["state"]) if status else RunState.PENDING

    # ----------------------------------------------------------------------------------------------
    def read_metrics(self) -> dict[str, Any]:
        """The recorded metrics; empty unless the run is `DONE`."""
        if self.read_state() != RunState.DONE:
            return {}
        return json.loads((self.path / METRICS_RECORD).read_text())

    # ----------------------------------------------------------------------------------------------
    def read_config(self) -> dict[str, Any]:
        """The recorded configuration in its JSON form (`RunConfig.to_json_dict`).

        Raises:
            FileNotFoundError: If the run never started.
        """
        return json.loads((self.path / CONFIG_RECORD).read_text())

    # ----------------------------------------------------------------------------------------------
    def _read_status(self) -> dict[str, Any]:
        """The content of `status.json`; empty if there is none."""
        path = self.path / STATUS_RECORD
        return json.loads(path.read_text()) if path.exists() else {}

    # ----------------------------------------------------------------------------------------------
    def _write_state(self, state: RunState, **entries: Any) -> None:
        """Replace `status.json` by `state` and the entries that are set."""
        status = {"state": state.value}
        status.update({name: value for name, value in entries.items() if value is not None})
        write_json_record(self.path / STATUS_RECORD, status)


# ==================================================================================================
@dataclass(frozen=True)
class StudyDirectory:
    """The directory of one study.

    Attributes:
        path (Path): The directory. It may hold other files, e.g. the study module.
    """

    path: Path

    @property
    def study_record_dir(self) -> Path:
        """The record written at creation (`study/`); its existence marks the study as created."""
        return self.path / STUDY_RECORD_DIR_NAME

    # ----------------------------------------------------------------------------------------------
    @property
    def study_record_path(self) -> Path:
        """Description of the study and its run ids (`study/study.json`)."""
        return self.study_record_dir / STUDY_RECORD

    # ----------------------------------------------------------------------------------------------
    @property
    def environment_path(self) -> Path:
        """The environment recorded at creation (`study/environment.json`)."""
        return self.study_record_dir / ENVIRONMENT_RECORD

    # ----------------------------------------------------------------------------------------------
    @property
    def environment_dir(self) -> Path:
        """The archived environment specification (`study/environment/`)."""
        return self.study_record_dir / ENVIRONMENT_DIR_NAME

    # ----------------------------------------------------------------------------------------------
    @property
    def summary_dir(self) -> Path:
        """Where the cross-run summary is written."""
        return self.path / SUMMARY_DIR_NAME

    # ----------------------------------------------------------------------------------------------
    @property
    def job_dir(self) -> Path:
        """Where submitit writes its job folders and logs."""
        return self.path / JOB_DIR_NAME

    # ----------------------------------------------------------------------------------------------
    def run_directory(self, run_id: str) -> RunDirectory:
        """The directory of the run with this id."""
        return RunDirectory(self.path / RUNS_DIR_NAME / run_id)
