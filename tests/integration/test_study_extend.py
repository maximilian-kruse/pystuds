"""Integration tests of `Study.extend`: a study that grows with its sweep."""

import json
from pathlib import Path

import pytest

from pystuds import Project, RunOutcome, RunState, Study
from tests.helpers import write_study_module


def widen(project: Project, values: list[float], module_path: Path) -> Study:
    """Change the sweep of the module and load the study again."""
    write_study_module(project.path, values=values)
    return Study.load(module_path, project)


# ==================================================================================================
def test_extend_adds_the_new_runs_after_the_existing_ones(
    study: Study, module_path: Path, project: Project
) -> None:
    widened = widen(project, [4.0, 1.0, 2.0, 3.0, 5.0], module_path)

    added = widened.extend()

    assert [(run.index, run.overrides["value"]) for run in added] == [(3, 4.0), (4, 5.0)]
    assert [run.overrides["value"] for run in widened.runs] == [1.0, 2.0, 3.0, 4.0, 5.0]


# --------------------------------------------------------------------------------------------------
def test_extend_keeps_the_ids_indices_and_results_of_the_existing_runs(
    study: Study, module_path: Path, project: Project
) -> None:
    study.execute_runs()
    original_runs = list(study.runs)
    widened = widen(project, [0.5, 1.0, 2.0, 3.0], module_path)

    widened.extend()

    assert widened.runs[:3] == original_runs
    assert [widened.read_states()[index] for index in range(3)] == [RunState.DONE] * 3
    assert widened.read_states()[3] is RunState.PENDING


# --------------------------------------------------------------------------------------------------
def test_extend_gives_the_new_runs_the_ids_their_configurations_have(
    study: Study, module_path: Path, project: Project
) -> None:
    widened = widen(project, [1.0, 2.0, 3.0, 4.0], module_path)

    (added,) = widened.extend()

    assert added.run_id == widened.setup.resolve_runs()[3].run_id


# --------------------------------------------------------------------------------------------------
def test_extend_writes_the_new_runs_the_sweep_and_a_note_into_the_record(
    study: Study, module_path: Path, project: Project
) -> None:
    write_study_module(project.path, values=[1.0, 2.0, 3.0, 4.0], description="Now with four.")
    widened = Study.load(module_path, project)

    (added,) = widened.extend()

    record = json.loads(widened.directory.study_record_path.read_text())
    assert record["description"] == "Now with four."
    assert record["runs"][-1] == {"run_id": added.run_id, "overrides": {"value": 4.0}}
    assert len(record["runs"]) == 4
    assert record["sweep"]["values"] == [1.0, 2.0, 3.0, 4.0]
    (extension,) = record["extensions"]
    assert extension["run_ids"] == [added.run_id]
    assert "time" in extension


# --------------------------------------------------------------------------------------------------
def test_extend_keeps_the_environment_recorded_at_creation(
    study: Study, module_path: Path, project: Project
) -> None:
    before = study.directory.environment_path.read_text()
    widened = widen(project, [1.0, 2.0, 3.0, 4.0], module_path)

    widened.extend()

    assert widened.directory.environment_path.read_text() == before


# --------------------------------------------------------------------------------------------------
def test_extend_returns_nothing_if_the_study_has_all_runs_of_the_module(study: Study) -> None:
    assert study.extend() == []
    assert "extensions" not in json.loads(study.directory.study_record_path.read_text())


# --------------------------------------------------------------------------------------------------
def test_extend_twice_adds_the_runs_only_once(
    study: Study, module_path: Path, project: Project
) -> None:
    widened = widen(project, [1.0, 2.0, 3.0, 4.0], module_path)

    first = widened.extend()
    second = widened.extend()

    assert len(first) == 1
    assert second == []
    assert len(json.loads(widened.directory.study_record_path.read_text())["extensions"]) == 1


# --------------------------------------------------------------------------------------------------
def test_the_extended_study_is_what_a_later_load_sees(
    study: Study, module_path: Path, project: Project
) -> None:
    widened = widen(project, [1.0, 2.0, 3.0, 4.0], module_path)
    widened.extend()

    loaded = Study.load(module_path, project)

    assert loaded.runs == widened.runs


# --------------------------------------------------------------------------------------------------
def test_executing_after_extend_runs_only_what_is_not_done(
    study: Study, module_path: Path, project: Project
) -> None:
    study.execute_runs()
    widened = widen(project, [1.0, 2.0, 3.0, 4.0], module_path)
    widened.extend()

    outcomes = widened.execute_runs()

    assert outcomes == {
        0: RunOutcome.SKIPPED,
        1: RunOutcome.SKIPPED,
        2: RunOutcome.SKIPPED,
        3: RunOutcome.DONE,
    }


# --------------------------------------------------------------------------------------------------
def test_extend_keeps_runs_the_module_no_longer_resolves_to(
    study: Study, module_path: Path, project: Project
) -> None:
    narrowed = widen(project, [1.0, 2.0], module_path)

    added = narrowed.extend()

    assert added == []
    assert len(narrowed.runs) == 3


# --------------------------------------------------------------------------------------------------
def test_extend_reports_missing_input_files_and_leaves_the_record_unchanged(
    study: Study, module_path: Path, project: Project
) -> None:
    record_before = study.directory.study_record_path.read_text()
    write_study_module(
        project.path,
        values=[1.0, 2.0, 3.0],
        sweep="Axis('data_file', [None, Path('data/in.txt')])",
    )
    changed = Study.load(module_path, project)

    with pytest.raises(FileNotFoundError, match=r"data/in\.txt"):
        changed.extend()

    assert study.directory.study_record_path.read_text() == record_before
    assert len(changed.runs) == 3


# --------------------------------------------------------------------------------------------------
def test_extend_adds_runs_of_a_changed_sweep_over_another_parameter(
    study: Study, module_path: Path, project: Project
) -> None:
    write_study_module(
        project.path,
        sweep="Axis('value', [1.0, 2.0, 3.0])",
        base="ToyConfig(grid=GridConfig(size=9))",
    )
    changed = Study.load(module_path, project)

    added = changed.extend()

    assert len(added) == 3
    assert len(changed.runs) == 6
