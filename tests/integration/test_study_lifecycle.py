"""Integration tests of creating, loading and executing a study on disk."""

import json
import warnings
from pathlib import Path

import pytest

from pystuds import Project, RunOutcome, RunState, Study
from pystuds.directories import StudyDirectory
from tests.helpers import SELF_CONTAINED_STUDY_MODULE, write_study_module


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def study_root(project: Project, name: str = "toy") -> Path:
    return project.path / "work" / name


# ==================================================================================================
def test_create_writes_the_study_record(study: Study, project: Project) -> None:
    record = read_json(study_root(project) / "study" / "study.json")

    assert record["name"] == "toy"
    assert record["description"] == "A toy study."
    assert record["module"] == "studies/toy.py"
    assert record["executor"] is None
    assert record["run_type"] == "tests.helpers:ToyRun"
    assert record["outputs"] == {"value.npy": "The value."}
    assert record["environment_files"] == []
    assert record["sweep"]["kind"] == "axis"
    assert record["base_config"]["__type__"] == "ToyConfig"
    assert "created" in record


# --------------------------------------------------------------------------------------------------
def test_create_records_the_runs_with_their_ids_and_overrides(study: Study) -> None:
    record = read_json(study.directory.study_record_path)

    assert record["runs"] == [
        {"run_id": run.run_id, "overrides": {"value": value}}
        for run, value in zip(study.setup.resolve_runs(), [1.0, 2.0, 3.0], strict=True)
    ]
    assert [(run.index, run.run_id) for run in study.runs] == [
        (run.index, run.run_id) for run in study.setup.resolve_runs()
    ]


# --------------------------------------------------------------------------------------------------
def test_create_records_the_environment_of_the_study(study: Study) -> None:
    environment = read_json(study.directory.environment_path)

    assert set(environment) == {"python", "environment_files_sha256", "git", "editable_packages"}


# --------------------------------------------------------------------------------------------------
def test_create_archives_the_environment_files_of_the_project(
    module_path: Path, tmp_path: Path
) -> None:
    root = tmp_path / "locked"
    (root / "studies").mkdir(parents=True)
    (root / "pixi.lock").write_text("lock\n")
    project = Project(root, environment_files=(Path("pixi.lock"),))
    module = write_study_module(root)

    study = Study.create(module, project)

    assert (study.directory.environment_dir / "pixi.lock").read_text() == "lock\n"
    assert read_json(study.directory.study_record_path)["environment_files"] == ["pixi.lock"]
    assert list(read_json(study.directory.environment_path)["environment_files_sha256"]) == [
        "pixi.lock"
    ]


# --------------------------------------------------------------------------------------------------
def test_create_does_not_start_any_run(study: Study) -> None:
    assert set(study.read_states().values()) == {RunState.PENDING}
    assert not (study.directory.path / "runs").exists()


# --------------------------------------------------------------------------------------------------
def test_create_refuses_a_study_that_exists_already(
    study: Study, module_path: Path, project: Project
) -> None:
    with pytest.raises(FileExistsError, match="already created"):
        Study.create(module_path, project)


# --------------------------------------------------------------------------------------------------
def test_create_leaves_no_trace_if_it_fails_halfway(
    module_path: Path, project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing_archive(*arguments: object) -> list[str]:
        raise RuntimeError("disk full")

    monkeypatch.setattr("pystuds.study.archive_environment", failing_archive)

    with pytest.raises(RuntimeError, match="disk full"):
        Study.create(module_path, project)

    leftovers = list(study_root(project).iterdir()) if study_root(project).exists() else []
    assert leftovers == []


# --------------------------------------------------------------------------------------------------
def test_a_failed_create_can_be_repeated(
    module_path: Path, project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as patch:
        patch.setattr(
            "pystuds.study.archive_environment", lambda *arguments: (_ for _ in ()).throw(OSError)
        )
        with pytest.raises(OSError):
            Study.create(module_path, project)

    study = Study.create(module_path, project)

    assert len(study.runs) == 3


# --------------------------------------------------------------------------------------------------
def test_create_reports_missing_input_files_before_anything_is_written(
    project: Project,
) -> None:
    module = write_study_module(project.path, base='ToyConfig(data_file=Path("data/in.txt"))')

    with pytest.raises(FileNotFoundError, match=r"data/in\.txt"):
        Study.create(module, project)

    assert not study_root(project).exists()


# --------------------------------------------------------------------------------------------------
def test_create_accepts_input_files_that_exist(project: Project) -> None:
    (project.path / "data").mkdir()
    (project.path / "data" / "in.txt").write_text("input")
    module = write_study_module(project.path, base='ToyConfig(data_file=Path("data/in.txt"))')

    study = Study.create(module, project)

    assert len(study.runs) == 3


# --------------------------------------------------------------------------------------------------
def test_create_records_the_executor_settings(project: Project) -> None:
    module = write_study_module(
        project.path, executor='SlurmSettings(time_min=90, setup_commands=("module load x",))'
    )

    study = Study.create(module, project)

    executor = read_json(study.directory.study_record_path)["executor"]
    assert executor["__type__"] == "SlurmSettings"
    assert executor["time_min"] == 90
    assert executor["setup_commands"] == ["module load x"]


# ==================================================================================================
def test_load_gives_the_runs_that_were_recorded(
    study: Study, module_path: Path, project: Project
) -> None:
    loaded = Study.load(module_path, project)

    assert loaded.runs == study.runs
    assert loaded.directory == study.directory
    assert loaded.setup.name == "toy"


# --------------------------------------------------------------------------------------------------
def test_load_requires_a_created_study(module_path: Path, project: Project) -> None:
    with pytest.raises(FileNotFoundError, match="has not been created"):
        Study.load(module_path, project)


# --------------------------------------------------------------------------------------------------
def test_load_reads_the_record_even_if_the_module_resolves_to_other_runs_now(
    study: Study, project: Project
) -> None:
    changed_module = write_study_module(project.path, values=[7.0, 8.0])

    loaded = Study.load(changed_module, project)

    assert loaded.runs == study.runs
    assert loaded.read_states() == study.read_states()


# --------------------------------------------------------------------------------------------------
def test_load_takes_the_executor_from_the_module_not_from_the_record(
    study: Study, project: Project
) -> None:
    changed_module = write_study_module(project.path, executor="SlurmSettings(time_min=5)")

    loaded = Study.load(changed_module, project)

    assert loaded.setup.executor is not None
    assert loaded.setup.executor.time_min == 5


# ==================================================================================================
def test_execute_runs_runs_everything_and_returns_the_outcomes(study: Study) -> None:
    outcomes = study.execute_runs()

    assert outcomes == {0: RunOutcome.DONE, 1: RunOutcome.DONE, 2: RunOutcome.DONE}
    assert set(study.read_states().values()) == {RunState.DONE}


# --------------------------------------------------------------------------------------------------
def test_execute_runs_writes_the_run_directories_into_the_study(study: Study) -> None:
    study.execute_runs()

    for run in study.runs:
        directory = study.directory.run_directory(run.run_id)
        assert directory.path == study.directory.path / "runs" / run.run_id
        assert (directory.results_path / "value.npy").exists()
        assert directory.read_config()["value"] == run.overrides["value"]


# --------------------------------------------------------------------------------------------------
def test_every_run_records_the_environment_it_executed_in(study: Study) -> None:
    study.execute_runs()

    metadata = read_json(study.directory.run_directory(study.runs[0].run_id).path / "metadata.json")

    assert metadata["environment"]["python"].count(".") == 2
    assert set(metadata["environment"]) == {
        "python",
        "environment_files_sha256",
        "git",
        "editable_packages",
    }


# --------------------------------------------------------------------------------------------------
def test_execute_runs_skips_finished_runs(study: Study) -> None:
    study.execute_runs()

    outcomes = study.execute_runs()

    assert set(outcomes.values()) == {RunOutcome.SKIPPED}


# --------------------------------------------------------------------------------------------------
def test_execute_runs_records_failures_and_retries_only_the_failed_runs(project: Project) -> None:
    module = write_study_module(project.path, values=[1.0, -1.0, 3.0])
    study = Study.create(module, project)

    first = study.execute_runs()
    second = study.execute_runs()

    assert first == {0: RunOutcome.DONE, 1: RunOutcome.FAILED, 2: RunOutcome.DONE}
    assert second == {0: RunOutcome.SKIPPED, 1: RunOutcome.FAILED, 2: RunOutcome.SKIPPED}
    assert study.read_states()[1] is RunState.FAILED


# --------------------------------------------------------------------------------------------------
def test_execute_runs_with_force_runs_finished_runs_again(study: Study) -> None:
    study.execute_runs()
    run_directory = study.directory.run_directory(study.runs[0].run_id)
    marker = run_directory.results_path / "marker.txt"
    marker.write_text("from the first attempt")

    outcomes = study.execute_runs(indices=[0], force=True)

    assert outcomes == {0: RunOutcome.DONE}
    assert not marker.exists()


# --------------------------------------------------------------------------------------------------
def test_execute_runs_considers_only_the_given_indices_once_each(study: Study) -> None:
    outcomes = study.execute_runs(indices=[2, 0, 2])

    assert outcomes == {0: RunOutcome.DONE, 2: RunOutcome.DONE}
    assert study.read_states()[1] is RunState.PENDING


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("index", [3, -1, 100])
def test_execute_runs_rejects_indices_out_of_range(study: Study, index: int) -> None:
    with pytest.raises(ValueError, match=f"Run index {index} is out of range for 3 runs"):
        study.execute_runs(indices=[0, index])

    assert set(study.read_states().values()) == {RunState.PENDING}


# --------------------------------------------------------------------------------------------------
def test_execute_runs_does_not_start_an_active_run_unless_asked(study: Study) -> None:
    active = study.directory.run_directory(study.runs[1].run_id)
    active.record_submitted()

    outcomes = study.execute_runs()

    assert outcomes == {0: RunOutcome.DONE, 1: RunOutcome.ACTIVE, 2: RunOutcome.DONE}
    assert active.read_state() is RunState.SUBMITTED


# --------------------------------------------------------------------------------------------------
def test_execute_runs_can_restart_active_runs_whose_jobs_died(study: Study) -> None:
    study.directory.run_directory(study.runs[1].run_id).record_submitted()

    outcomes = study.execute_runs(include_active=True)

    assert outcomes == {0: RunOutcome.DONE, 1: RunOutcome.DONE, 2: RunOutcome.DONE}


# --------------------------------------------------------------------------------------------------
def test_execute_runs_refuses_to_run_a_run_that_the_module_no_longer_resolves_to(
    study: Study, module_path: Path, project: Project
) -> None:
    write_study_module(project.path, values=[1.0, 2.0])
    reloaded = Study.load(module_path, project)

    with pytest.raises(ValueError, match="no longer resolves"):
        reloaded.execute_runs()

    assert set(reloaded.read_states().values()) == {RunState.PENDING}


# --------------------------------------------------------------------------------------------------
def test_execute_runs_names_the_runs_it_cannot_resolve(
    study: Study, module_path: Path, project: Project
) -> None:
    write_study_module(project.path, values=[1.0, 2.0])
    reloaded = Study.load(module_path, project)

    with pytest.raises(ValueError) as error:
        reloaded.execute_runs(indices=[2])

    assert study.runs[2].run_id in str(error.value)


# --------------------------------------------------------------------------------------------------
def test_execute_runs_still_runs_what_the_module_resolves_to_after_the_sweep_narrowed(
    study: Study, module_path: Path, project: Project
) -> None:
    write_study_module(project.path, values=[1.0, 2.0])
    reloaded = Study.load(module_path, project)

    outcomes = reloaded.execute_runs(indices=[0, 1])

    assert outcomes == {0: RunOutcome.DONE, 1: RunOutcome.DONE}


# --------------------------------------------------------------------------------------------------
def test_execute_runs_ignores_a_run_it_cannot_resolve_if_that_run_is_done_anyway(
    study: Study, module_path: Path, project: Project
) -> None:
    study.execute_runs()
    write_study_module(project.path, values=[1.0])
    reloaded = Study.load(module_path, project)

    outcomes = reloaded.execute_runs()

    assert set(outcomes.values()) == {RunOutcome.SKIPPED}


# --------------------------------------------------------------------------------------------------
def test_execute_runs_warns_about_runs_of_the_module_that_are_not_in_the_study(
    study: Study, module_path: Path, project: Project
) -> None:
    write_study_module(project.path, values=[1.0, 2.0, 3.0, 4.0])
    reloaded = Study.load(module_path, project)

    with pytest.warns(UserWarning, match=r"1 runs that are not in the study.*extend"):
        outcomes = reloaded.execute_runs()

    assert set(outcomes) == {0, 1, 2}


# --------------------------------------------------------------------------------------------------
def test_execute_runs_warns_if_the_environment_differs_from_the_one_at_creation(
    study: Study,
) -> None:
    recorded = read_json(study.directory.environment_path)
    recorded["python"] = "2.7.18"
    study.directory.environment_path.write_text(json.dumps(recorded))

    with pytest.warns(UserWarning, match=r"python: recorded '2\.7\.18'"):
        study.execute_runs()


# --------------------------------------------------------------------------------------------------
def test_execute_runs_does_not_warn_if_nothing_changed(study: Study) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        study.execute_runs()


# --------------------------------------------------------------------------------------------------
def test_execute_runs_does_not_examine_the_environment_if_there_is_nothing_to_run(
    study: Study,
) -> None:
    study.execute_runs()
    study.directory.environment_path.write_text(json.dumps({"python": "2.7.18"}))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        study.execute_runs()


# --------------------------------------------------------------------------------------------------
def test_execute_runs_works_for_a_study_that_was_created_in_an_existing_directory(
    module_path: Path, project: Project
) -> None:
    study_root(project).mkdir(parents=True)
    (study_root(project) / "notes.txt").write_text("existing")

    study = Study.create(module_path, project)

    assert study.execute_runs() == {0: RunOutcome.DONE, 1: RunOutcome.DONE, 2: RunOutcome.DONE}
    assert (study_root(project) / "notes.txt").read_text() == "existing"


# ==================================================================================================
def test_read_states_maps_the_run_indices_to_their_states(project: Project) -> None:
    module = write_study_module(project.path, values=[1.0, -1.0, 3.0])
    study = Study.create(module, project)
    study.execute_runs(indices=[0, 1])

    assert study.read_states() == {
        0: RunState.DONE,
        1: RunState.FAILED,
        2: RunState.PENDING,
    }


# --------------------------------------------------------------------------------------------------
def test_the_study_directory_is_the_resolved_root_of_the_module(
    study: Study, project: Project
) -> None:
    assert study.directory == StudyDirectory(project.path / "work" / "toy")


# --------------------------------------------------------------------------------------------------
def test_create_rejects_a_configuration_that_does_not_survive_its_json_form(
    project: Project,
) -> None:
    source = SELF_CONTAINED_STUDY_MODULE.replace(
        "    value: float = 1.0\n", "    value: float = 1.0\n    sequence: tuple[int, ...] = ()\n"
    ).replace("base=LoneConfig()", "base=LoneConfig(sequence=[1, 2])")
    module_path = project.path / "studies" / "lone.py"
    module_path.parent.mkdir()
    module_path.write_text(source)

    with pytest.raises(ValueError, match="does not survive JSON"):
        Study.create(module_path, project)

    assert not (project.path / "work").exists()
