"""Integration tests that a study does not depend on where its project is checked out."""

import json
from pathlib import Path

from pystuds import Project, Study
from tests.helpers import write_study_module


def create_study_in(root: Path) -> Study:
    root.mkdir(parents=True)
    project = Project(root)
    module = write_study_module(root, values=[1.0, 2.0])
    return Study.create(module, project)


# ==================================================================================================
def test_the_same_project_in_two_places_has_the_same_run_ids(tmp_path: Path) -> None:
    first = create_study_in(tmp_path / "first" / "project")
    second = create_study_in(tmp_path / "somewhere" / "deeper" / "copy")

    assert [run.run_id for run in first.runs] == [run.run_id for run in second.runs]
    assert first.directory.path != second.directory.path


# --------------------------------------------------------------------------------------------------
def test_the_study_records_of_two_places_agree_except_for_the_creation_time(
    tmp_path: Path,
) -> None:
    first = create_study_in(tmp_path / "first")
    second = create_study_in(tmp_path / "second")

    records = [
        json.loads(study.directory.study_record_path.read_text()) for study in (first, second)
    ]
    for record in records:
        del record["created"]

    assert records[0] == records[1]


# --------------------------------------------------------------------------------------------------
def test_no_record_of_the_study_holds_the_location_of_the_project(tmp_path: Path) -> None:
    study = create_study_in(tmp_path / "unique_checkout_location")
    study.execute_runs()

    run_directory = study.directory.run_directory(study.runs[0].run_id)
    ids_and_configs = [
        study.directory.study_record_path.read_text(),
        (run_directory.path / "config.json").read_text(),
    ]

    assert all("unique_checkout_location" not in text for text in ids_and_configs)
