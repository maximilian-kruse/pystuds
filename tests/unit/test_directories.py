"""Unit tests of the run and study directories and their records."""

import json
import os
import traceback
from pathlib import Path

import pytest

from pystuds import RunDirectory, RunState, directories
from pystuds.directories import StudyDirectory
from tests.helpers import ToyConfig


@pytest.fixture
def run_directory(tmp_path: Path) -> RunDirectory:
    return RunDirectory(tmp_path / "run")


def start_run(run_directory: RunDirectory) -> None:
    run_directory.record_start(ToyConfig(), {"host": "machine"})


# ==================================================================================================
def test_write_json_record_creates_missing_parent_directories(tmp_path: Path) -> None:
    path = tmp_path / "a" / "b" / "record.json"

    directories.write_json_record(path, {"x": 1})

    assert json.loads(path.read_text()) == {"x": 1}


# --------------------------------------------------------------------------------------------------
def test_write_json_record_replaces_an_existing_record_and_leaves_no_temporary_file(
    tmp_path: Path,
) -> None:
    path = tmp_path / "record.json"
    directories.write_json_record(path, {"x": 1})

    directories.write_json_record(path, {"x": 2})

    assert json.loads(path.read_text()) == {"x": 2}
    assert [entry.name for entry in tmp_path.iterdir()] == ["record.json"]


# --------------------------------------------------------------------------------------------------
def test_write_json_record_keeps_the_old_record_if_the_replacement_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "record.json"
    directories.write_json_record(path, {"x": 1})

    def failing_replace(source: object, target: object) -> None:
        raise OSError("disk error")

    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(OSError, match="disk error"):
        directories.write_json_record(path, {"x": 2})

    assert json.loads(path.read_text()) == {"x": 1}


# --------------------------------------------------------------------------------------------------
def test_write_json_record_names_its_temporary_file_after_the_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []
    original_replace = os.replace
    monkeypatch.setattr(
        os,
        "replace",
        lambda source, target: (seen.append(Path(source).name), original_replace(source, target)),
    )

    directories.write_json_record(tmp_path / "record.json", {})

    assert seen == [f".record.json.{os.getpid()}.tmp"]


# --------------------------------------------------------------------------------------------------
def test_format_current_time_is_iso_8601_with_a_time_zone() -> None:
    formatted = directories.format_current_time()

    assert formatted[10] == "T"
    assert formatted[-6] in "+-"


# ==================================================================================================
@pytest.mark.parametrize(
    ("state", "is_active"),
    [
        (RunState.PENDING, False),
        (RunState.SUBMITTED, True),
        (RunState.RUNNING, True),
        (RunState.DONE, False),
        (RunState.FAILED, False),
    ],
)
def test_only_submitted_and_running_runs_are_active(state: RunState, is_active: bool) -> None:
    assert state.is_active is is_active


# --------------------------------------------------------------------------------------------------
def test_run_states_are_written_as_lowercase_words() -> None:
    assert [state.value for state in RunState] == [
        "pending",
        "submitted",
        "running",
        "done",
        "failed",
    ]


# ==================================================================================================
def test_run_directory_names_its_record_locations(run_directory: RunDirectory) -> None:
    assert run_directory.results_path == run_directory.path / "results"
    assert run_directory.plots_path == run_directory.path / "plots"
    assert run_directory.log_path == run_directory.path / "run.log"


# --------------------------------------------------------------------------------------------------
def test_run_without_a_status_is_pending_and_has_no_metrics(run_directory: RunDirectory) -> None:
    assert run_directory.read_state() is RunState.PENDING
    assert run_directory.read_metrics() == {}


# --------------------------------------------------------------------------------------------------
def test_record_submitted_makes_the_run_submitted(run_directory: RunDirectory) -> None:
    run_directory.record_submitted()

    assert run_directory.read_state() is RunState.SUBMITTED


# --------------------------------------------------------------------------------------------------
def test_record_start_writes_config_metadata_and_the_running_state(
    run_directory: RunDirectory,
) -> None:
    start_run(run_directory)

    assert run_directory.read_state() is RunState.RUNNING
    assert run_directory.read_config() == ToyConfig().to_json_dict()
    assert json.loads((run_directory.path / "metadata.json").read_text()) == {"host": "machine"}
    assert "started" in json.loads((run_directory.path / "status.json").read_text())


# --------------------------------------------------------------------------------------------------
def test_record_start_removes_the_metrics_of_an_earlier_attempt(
    run_directory: RunDirectory,
) -> None:
    start_run(run_directory)
    run_directory.record_success({"value": 1.0})

    start_run(run_directory)

    assert not (run_directory.path / "metrics.json").exists()
    assert run_directory.read_metrics() == {}


# --------------------------------------------------------------------------------------------------
def test_record_success_stores_metrics_and_keeps_the_start_time(
    run_directory: RunDirectory,
) -> None:
    start_run(run_directory)
    started = json.loads((run_directory.path / "status.json").read_text())["started"]

    run_directory.record_success({"value": 1.0})

    status = json.loads((run_directory.path / "status.json").read_text())
    assert run_directory.read_state() is RunState.DONE
    assert run_directory.read_metrics() == {"value": 1.0}
    assert status["started"] == started
    assert "finished" in status


# --------------------------------------------------------------------------------------------------
def test_record_failure_stores_the_error_and_the_traceback(run_directory: RunDirectory) -> None:
    start_run(run_directory)
    try:
        raise ValueError("bad value")
    except ValueError as error:
        run_directory.record_failure(error, traceback.format_exc())

    status = json.loads((run_directory.path / "status.json").read_text())
    assert run_directory.read_state() is RunState.FAILED
    assert status["error"] == "ValueError: bad value"
    assert "Traceback" in status["traceback"]
    assert run_directory.read_metrics() == {}


# --------------------------------------------------------------------------------------------------
def test_record_failure_works_for_a_run_that_never_started(run_directory: RunDirectory) -> None:
    run_directory.record_failure(RuntimeError("no job"), "traceback text")

    assert run_directory.read_state() is RunState.FAILED
    assert "started" not in json.loads((run_directory.path / "status.json").read_text())


# --------------------------------------------------------------------------------------------------
def test_read_config_raises_for_a_run_that_never_started(run_directory: RunDirectory) -> None:
    with pytest.raises(FileNotFoundError):
        run_directory.read_config()


# ==================================================================================================
def test_clear_for_new_attempt_ignores_a_directory_that_does_not_exist(
    run_directory: RunDirectory,
) -> None:
    run_directory.clear_for_new_attempt()

    assert not run_directory.path.exists()


# --------------------------------------------------------------------------------------------------
def test_clear_for_new_attempt_removes_results_plots_and_records(
    run_directory: RunDirectory,
) -> None:
    start_run(run_directory)
    run_directory.results_path.mkdir()
    (run_directory.results_path / "value.npy").write_text("data")
    run_directory.plots_path.mkdir()
    run_directory.log_path.write_text("log")
    run_directory.record_success({"value": 1.0})

    run_directory.clear_for_new_attempt()

    assert list(run_directory.path.iterdir()) == []


# --------------------------------------------------------------------------------------------------
def test_clear_for_new_attempt_makes_a_done_run_pending_so_it_cannot_outlive_its_files(
    run_directory: RunDirectory,
) -> None:
    start_run(run_directory)
    run_directory.record_success({"value": 1.0})

    run_directory.clear_for_new_attempt()

    assert run_directory.read_state() is RunState.PENDING


# --------------------------------------------------------------------------------------------------
def test_clear_for_new_attempt_makes_a_failed_run_pending(run_directory: RunDirectory) -> None:
    run_directory.record_failure(RuntimeError("no job"), "traceback text")

    run_directory.clear_for_new_attempt()

    assert run_directory.read_state() is RunState.PENDING


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("keep_state", [RunState.SUBMITTED, RunState.RUNNING])
def test_clear_for_new_attempt_keeps_the_status_of_an_active_run(
    run_directory: RunDirectory, keep_state: RunState
) -> None:
    if keep_state is RunState.SUBMITTED:
        run_directory.record_submitted()
    else:
        start_run(run_directory)
    (run_directory.path / "other.txt").write_text("leftover")

    run_directory.clear_for_new_attempt()

    assert run_directory.read_state() is keep_state
    assert [entry.name for entry in run_directory.path.iterdir()] == ["status.json"]


# --------------------------------------------------------------------------------------------------
def test_clear_for_new_attempt_does_not_follow_symbolic_links(
    run_directory: RunDirectory, tmp_path: Path
) -> None:
    target = tmp_path / "elsewhere"
    target.mkdir()
    (target / "kept.txt").write_text("data")
    run_directory.path.mkdir()
    (run_directory.path / "link").symlink_to(target, target_is_directory=True)

    run_directory.clear_for_new_attempt()

    assert (target / "kept.txt").read_text() == "data"
    assert not (run_directory.path / "link").exists()


# ==================================================================================================
def test_study_directory_places_its_records_and_run_directories(tmp_path: Path) -> None:
    study_directory = StudyDirectory(tmp_path / "study_root")

    assert study_directory.study_record_dir == tmp_path / "study_root" / "study"
    assert study_directory.study_record_path == tmp_path / "study_root" / "study" / "study.json"
    assert (
        study_directory.environment_path == tmp_path / "study_root" / "study" / "environment.json"
    )
    assert study_directory.environment_dir == tmp_path / "study_root" / "study" / "environment"
    assert study_directory.summary_dir == tmp_path / "study_root" / "summary"
    assert study_directory.job_dir == tmp_path / "study_root" / "jobs"
    assert study_directory.run_directory("abcd1234").path == (
        tmp_path / "study_root" / "runs" / "abcd1234"
    )
