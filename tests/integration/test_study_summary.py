"""Integration tests of what a study reports: plots and the run table."""

import csv
import json
from pathlib import Path

import pytest

from pystuds import Project, RunDirectory, RunState, Study
from tests.helpers import ToyRun, write_self_contained_study_module, write_study_module


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


@pytest.fixture
def mixed_study(project: Project) -> Study:
    """A study with a finished, a failed and a pending run."""
    module = write_study_module(project.path, values=[1.0, -1.0, 3.0])
    created = Study.create(module, project)
    created.execute_runs(indices=[0, 1])
    return created


# ==================================================================================================
def test_plot_finished_runs_plots_only_the_runs_that_are_done(mixed_study: Study) -> None:
    plotted = mixed_study.plot_finished_runs()

    assert plotted == [0]
    plot = mixed_study.directory.run_directory(mixed_study.runs[0].run_id).plots_path / "plot.txt"
    assert plot.read_text() == "value 1.0"
    failed = mixed_study.directory.run_directory(mixed_study.runs[1].run_id)
    assert not failed.plots_path.exists()


# --------------------------------------------------------------------------------------------------
def test_plot_finished_runs_can_be_limited_to_one_run(study: Study) -> None:
    study.execute_runs()

    assert study.plot_finished_runs(index=2) == [2]
    assert not study.directory.run_directory(study.runs[0].run_id).plots_path.exists()


# --------------------------------------------------------------------------------------------------
def test_plot_finished_runs_rejects_an_index_out_of_range(study: Study) -> None:
    with pytest.raises(ValueError, match="out of range"):
        study.plot_finished_runs(index=3)


# --------------------------------------------------------------------------------------------------
def test_plot_finished_runs_reports_a_failing_plot_and_goes_on(
    study: Study, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    study.execute_runs()
    original_report = ToyRun.report

    def failing_report(self: ToyRun, directory: RunDirectory) -> None:
        if self.config.value == 2.0:
            raise RuntimeError("no display")
        original_report(self, directory)

    monkeypatch.setattr(ToyRun, "report", failing_report)

    plotted = study.plot_finished_runs()

    assert plotted == [0, 2]
    assert "Plotting run 1 failed" in caplog.text


# --------------------------------------------------------------------------------------------------
def test_plot_finished_runs_reads_the_configuration_recorded_with_the_run(study: Study) -> None:
    study.execute_runs()
    directory = study.directory.run_directory(study.runs[0].run_id)
    config_path = directory.path / "config.json"
    record = json.loads(config_path.read_text())
    record["setting_of_an_earlier_version"] = 1
    config_path.write_text(json.dumps(record))

    plotted = study.plot_finished_runs(index=0)

    assert plotted == [0]
    assert (directory.plots_path / "plot.txt").exists()


# --------------------------------------------------------------------------------------------------
def test_plot_finished_runs_does_not_change_a_run_into_anything_but_done(study: Study) -> None:
    study.execute_runs()

    study.plot_finished_runs()

    assert set(study.read_states().values()) == {RunState.DONE}


# ==================================================================================================
def test_run_table_has_a_row_per_run_with_state_parameters_and_metrics(
    mixed_study: Study,
) -> None:
    table = mixed_study.build_run_table()

    assert [row["index"] for row in table] == [0, 1, 2]
    assert [row["state"] for row in table] == ["done", "failed", "pending"]
    assert [row["value"] for row in table] == [1.0, -1.0, 3.0]
    assert table[0]["stored_value"] == 1.0
    assert table[0]["squared"] == 1.0
    assert table[0]["run_id"] == mixed_study.runs[0].run_id


# --------------------------------------------------------------------------------------------------
def test_run_table_has_no_metrics_for_runs_that_are_not_done(mixed_study: Study) -> None:
    table = mixed_study.build_run_table()

    assert "squared" not in table[1]
    assert "squared" not in table[2]


# --------------------------------------------------------------------------------------------------
def test_run_table_names_configuration_objects_by_their_class(project: Project) -> None:
    module = write_study_module(
        project.path, sweep="Axis('grid', [GridConfig(size=2), GridConfig(size=3)])"
    )
    study = Study.create(module, project)

    table = study.build_run_table()

    assert [row["grid"] for row in table] == ["GridConfig", "GridConfig"]


# --------------------------------------------------------------------------------------------------
def test_run_table_shows_zipped_and_nested_parameters_as_columns_by_dotted_path(
    project: Project,
) -> None:
    module = write_study_module(
        project.path,
        sweep=(
            "Product(Axis('value', [1.0, 2.0]), "
            "Zip(Axis('grid.size', [3, 4]), Axis('grid.spacing', [0.5, 1.5])))"
        ),
    )
    study = Study.create(module, project)

    table = study.build_run_table()

    assert len(table) == 4
    assert {"value", "grid.size", "grid.spacing"} <= table[0].keys()
    assert table[1]["grid.size"] == 4
    assert table[1]["grid.spacing"] == 1.5


# --------------------------------------------------------------------------------------------------
def test_run_table_rejects_a_metric_with_the_name_of_a_parameter(project: Project) -> None:
    study = Study.create(write_self_contained_study_module(project.path), project)
    study.execute_runs()

    with pytest.raises(ValueError, match="clash with columns"):
        study.build_run_table()


# --------------------------------------------------------------------------------------------------
def test_write_run_table_leaves_the_cells_of_missing_metrics_empty(mixed_study: Study) -> None:
    rows = read_csv(mixed_study.write_run_table())

    assert rows[0]["squared"] == "1.0"
    assert rows[1]["squared"] == ""
    assert rows[2]["squared"] == ""
    assert rows[1]["state"] == "failed"


# --------------------------------------------------------------------------------------------------
def test_write_run_table_replaces_an_earlier_table(mixed_study: Study) -> None:
    mixed_study.write_run_table()
    mixed_study.execute_runs(indices=[2])

    rows = read_csv(mixed_study.write_run_table())

    assert [row["state"] for row in rows] == ["done", "failed", "done"]


# --------------------------------------------------------------------------------------------------
def test_write_run_table_of_a_study_that_has_not_run_has_only_the_parameters(
    study: Study,
) -> None:
    rows = read_csv(study.write_run_table())

    assert [row["state"] for row in rows] == ["pending"] * 3
    assert list(rows[0]) == ["index", "run_id", "state", "value"]


# --------------------------------------------------------------------------------------------------
def test_run_table_shows_swept_values_that_are_neither_scalars_nor_configurations_as_text(
    project: Project,
) -> None:
    module = write_study_module(
        project.path, sweep="Axis('data_file', [None, Path('a.txt'), Path('b.txt')])"
    )
    (project.path / "a.txt").write_text("a")
    (project.path / "b.txt").write_text("b")
    study = Study.create(module, project)

    table = study.build_run_table()

    assert [row["data_file"] for row in table] == [None, "a.txt", "b.txt"]
    assert Study._to_table_value([1, 2]) == "[1, 2]"
