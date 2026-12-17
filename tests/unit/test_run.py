"""Unit tests of `Run`: validation, the template method `execute`, and its records."""

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from pystuds import Metrics, Project, Run, RunConfig, RunDirectory, RunState
from pystuds.provenance import Environment
from tests.helpers import ToyConfig, ToyRun


@dataclass(frozen=True)
class OtherConfig(RunConfig):
    value: float = 1.0


class ImplementedMethods:
    """The abstract methods of `Run`, so that a test can leave out the class attributes only."""

    def input_files(self) -> list[Path]:
        return []

    def report(self, directory: RunDirectory) -> None:
        pass

    def _execute(self, directory: RunDirectory, logger: logging.Logger) -> Metrics:
        return {}


class WritingRun(Run[ToyConfig]):
    """A run that writes the files given in `files_to_write` and returns `metrics_to_return`."""

    config_type = ToyConfig
    outputs: ClassVar[dict[str, str]] = {"declared.txt": "declared", "folder/": "a folder"}
    optional_outputs = frozenset({"folder/"})
    files_to_write: ClassVar[tuple[str, ...]] = ("declared.txt",)
    metrics_to_return: ClassVar[dict[str, object]] = {"value": 1.0}

    def input_files(self) -> list[Path]:
        return []

    def report(self, directory: RunDirectory) -> None:
        pass

    def _execute(self, directory: RunDirectory, logger: logging.Logger) -> Metrics:
        for name in self.files_to_write:
            path = directory.results_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("content")
        return self.metrics_to_return  # type: ignore[return-value]


def make_writing_run(
    project: Project,
    files_to_write: tuple[str, ...] = ("declared.txt",),
    metrics_to_return: dict[str, object] | None = None,
) -> WritingRun:
    class ConfiguredRun(WritingRun):
        pass

    ConfiguredRun.files_to_write = files_to_write
    ConfiguredRun.metrics_to_return = (
        {"value": 1.0} if metrics_to_return is None else metrics_to_return
    )
    return ConfiguredRun(ToyConfig(), project, write_to_console=False)  # type: ignore[return-value]


@pytest.fixture
def run_directory(tmp_path: Path) -> RunDirectory:
    return RunDirectory(tmp_path / "run")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


# ==================================================================================================
def test_run_stores_its_configuration_and_project(project: Project) -> None:
    config = ToyConfig(value=2.0)

    run = ToyRun(config, project, write_to_console=False)

    assert run.config is config
    assert run.project is project
    assert run.write_to_console is False


# --------------------------------------------------------------------------------------------------
def test_run_requires_the_subclass_to_define_config_type_and_outputs(project: Project) -> None:
    class WithoutConfigType(ImplementedMethods, Run[ToyConfig]):
        outputs: ClassVar[dict[str, str]] = {}

    class WithoutOutputs(ImplementedMethods, Run[ToyConfig]):
        config_type = ToyConfig

    with pytest.raises(TypeError, match="must define config_type"):
        WithoutConfigType(ToyConfig(), project)
    with pytest.raises(TypeError, match="must define outputs"):
        WithoutOutputs(ToyConfig(), project)


# --------------------------------------------------------------------------------------------------
def test_run_rejects_optional_outputs_that_are_not_declared(project: Project) -> None:
    class UndeclaredOptional(ToyRun):
        optional_outputs = frozenset({"not_declared.txt"})

    with pytest.raises(ValueError, match="not_declared.txt"):
        UndeclaredOptional(ToyConfig(), project)


# --------------------------------------------------------------------------------------------------
def test_run_rejects_a_configuration_of_the_wrong_class(project: Project) -> None:
    with pytest.raises(TypeError, match="needs a ToyConfig, got OtherConfig"):
        ToyRun(OtherConfig(), project)  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------------------
def test_run_cannot_be_instantiated_without_its_abstract_methods(project: Project) -> None:
    class Incomplete(Run[ToyConfig]):
        config_type = ToyConfig
        outputs: ClassVar[dict[str, str]] = {}

    with pytest.raises(TypeError, match="abstract"):
        Incomplete(ToyConfig(), project)  # type: ignore[abstract]


# ==================================================================================================
def test_execute_returns_done_and_writes_all_records(
    project: Project, environment: Environment, run_directory: RunDirectory
) -> None:
    run = ToyRun(ToyConfig(value=3.0), project, write_to_console=False)

    state = run.execute(run_directory, environment)

    assert state is RunState.DONE
    assert run_directory.read_state() is RunState.DONE
    assert read_json(run_directory.path / "config.json") == ToyConfig(value=3.0).to_json_dict()
    assert read_json(run_directory.path / "metrics.json") == {"stored_value": 3.0, "squared": 9.0}
    np.testing.assert_array_equal(np.load(run_directory.results_path / "value.npy"), [3.0])
    assert run_directory.log_path.exists()


# --------------------------------------------------------------------------------------------------
def test_execute_records_the_environment_and_the_input_hashes_in_the_metadata(
    project: Project, environment: Environment, run_directory: RunDirectory
) -> None:
    (project.path / "in.txt").write_bytes(b"input")
    config = ToyConfig(data_file=Path("in.txt"))

    ToyRun(config, project, write_to_console=False).execute(run_directory, environment)

    metadata = read_json(run_directory.path / "metadata.json")
    assert metadata["environment"]["python"] == "3.14.0"
    assert list(metadata["input_sha256"]) == ["in.txt"]


# --------------------------------------------------------------------------------------------------
def test_execute_creates_the_results_directory_before_the_computation(
    project: Project, environment: Environment, run_directory: RunDirectory
) -> None:
    class RecordingRun(WritingRun):
        existed_before = False

        def _execute(self, directory: RunDirectory, logger: logging.Logger) -> Metrics:
            RecordingRun.existed_before = directory.results_path.is_dir()
            return {}

    RecordingRun(ToyConfig(), project, write_to_console=False).execute(run_directory, environment)

    assert RecordingRun.existed_before


# --------------------------------------------------------------------------------------------------
def test_execute_converts_numpy_scalars_in_the_metrics_to_python_numbers(
    project: Project, environment: Environment, run_directory: RunDirectory
) -> None:
    run = make_writing_run(
        project, metrics_to_return={"a": np.float32(0.5), "b": np.int64(2), "c": np.bool_(True)}
    )

    run.execute(run_directory, environment)

    assert read_json(run_directory.path / "metrics.json") == {"a": 0.5, "b": 2, "c": True}


# --------------------------------------------------------------------------------------------------
def test_execute_records_a_failing_run_and_does_not_raise(
    project: Project, environment: Environment, run_directory: RunDirectory
) -> None:
    run = ToyRun(ToyConfig(value=-1.0), project, write_to_console=False)

    state = run.execute(run_directory, environment)

    status = read_json(run_directory.path / "status.json")
    assert state is RunState.FAILED
    assert status["state"] == "failed"
    assert status["error"] == "ValueError: The value is negative."
    assert "Traceback" in status["traceback"]
    assert not (run_directory.path / "metrics.json").exists()


# --------------------------------------------------------------------------------------------------
def test_execute_logs_the_failure_of_a_run_in_its_log_file(
    project: Project, environment: Environment, run_directory: RunDirectory
) -> None:
    ToyRun(ToyConfig(value=-1.0), project, write_to_console=False).execute(
        run_directory, environment
    )

    log = run_directory.log_path.read_text()
    assert "Run failed: ValueError: The value is negative." in log
    assert "Traceback" in log


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("interruption", [KeyboardInterrupt, SystemExit])
def test_execute_records_an_interruption_and_raises_it_again(
    project: Project,
    environment: Environment,
    run_directory: RunDirectory,
    interruption: type[BaseException],
) -> None:
    class InterruptedRun(WritingRun):
        def _execute(self, directory: RunDirectory, logger: logging.Logger) -> Metrics:
            raise interruption

    run = InterruptedRun(ToyConfig(), project, write_to_console=False)

    with pytest.raises(interruption):
        run.execute(run_directory, environment)

    assert run_directory.read_state() is RunState.FAILED
    assert interruption.__name__ in read_json(run_directory.path / "status.json")["error"]


# --------------------------------------------------------------------------------------------------
def test_execute_records_an_error_in_input_files_as_a_failure(
    project: Project, environment: Environment, run_directory: RunDirectory
) -> None:
    class BrokenInputsRun(WritingRun):
        def input_files(self) -> list[Path]:
            raise RuntimeError("cannot name the inputs")

    state = BrokenInputsRun(ToyConfig(), project, write_to_console=False).execute(
        run_directory, environment
    )

    assert state is RunState.FAILED
    assert "cannot name the inputs" in read_json(run_directory.path / "status.json")["error"]


# --------------------------------------------------------------------------------------------------
def test_execute_fails_a_run_that_does_not_write_a_declared_output(
    project: Project, environment: Environment, run_directory: RunDirectory
) -> None:
    run = make_writing_run(project, files_to_write=())

    state = run.execute(run_directory, environment)

    assert state is RunState.FAILED
    assert "declared.txt" in read_json(run_directory.path / "status.json")["error"]


# --------------------------------------------------------------------------------------------------
def test_execute_accepts_a_missing_optional_output(
    project: Project, environment: Environment, run_directory: RunDirectory
) -> None:
    run = make_writing_run(project, files_to_write=("declared.txt",))

    assert run.execute(run_directory, environment) is RunState.DONE


# --------------------------------------------------------------------------------------------------
def test_execute_accepts_any_file_below_a_declared_directory(
    project: Project, environment: Environment, run_directory: RunDirectory
) -> None:
    run = make_writing_run(project, files_to_write=("declared.txt", "folder/a/b.txt"))

    state = run.execute(run_directory, environment)

    assert state is RunState.DONE
    assert "not listed in outputs" not in run_directory.log_path.read_text()


# --------------------------------------------------------------------------------------------------
def test_execute_warns_in_the_log_about_files_that_are_not_declared(
    project: Project, environment: Environment, run_directory: RunDirectory
) -> None:
    run = make_writing_run(project, files_to_write=("declared.txt", "extra.txt"))

    state = run.execute(run_directory, environment)

    assert state is RunState.DONE
    assert "Files written but not listed in outputs: ['extra.txt']" in (
        run_directory.log_path.read_text()
    )


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("bad_value", [[1.0], None, {"x": 1}, (1, 2)])
def test_execute_fails_a_run_with_a_metric_that_is_not_a_scalar(
    project: Project, environment: Environment, run_directory: RunDirectory, bad_value: object
) -> None:
    run = make_writing_run(project, metrics_to_return={"bad": bad_value})

    state = run.execute(run_directory, environment)

    assert state is RunState.FAILED
    assert "Metric 'bad' must be a scalar" in read_json(run_directory.path / "status.json")["error"]
    assert not (run_directory.path / "metrics.json").exists()


# --------------------------------------------------------------------------------------------------
def test_execute_replaces_the_status_and_metrics_of_an_earlier_attempt(
    project: Project, environment: Environment, run_directory: RunDirectory
) -> None:
    ToyRun(ToyConfig(value=2.0), project, write_to_console=False).execute(
        run_directory, environment
    )

    state = ToyRun(ToyConfig(value=-1.0), project, write_to_console=False).execute(
        run_directory, environment
    )

    assert state is RunState.FAILED
    assert run_directory.read_metrics() == {}


# --------------------------------------------------------------------------------------------------
def test_execute_overwrites_the_log_of_an_earlier_attempt(
    project: Project, environment: Environment, run_directory: RunDirectory
) -> None:
    run = ToyRun(ToyConfig(), project, write_to_console=False)

    run.execute(run_directory, environment)
    run.execute(run_directory, environment)

    assert run_directory.log_path.read_text().count("Run started") == 1


# ==================================================================================================
def test_execute_prints_progress_to_the_console_on_request(
    project: Project,
    environment: Environment,
    run_directory: RunDirectory,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ToyRun(ToyConfig(), project, write_to_console=True).execute(run_directory, environment)

    output = capsys.readouterr().out
    assert "Writing the value 1.0" in output
    assert f"ToyRun {ToyConfig().run_id}" in output


# --------------------------------------------------------------------------------------------------
def test_execute_prints_nothing_if_the_console_is_switched_off(
    project: Project,
    environment: Environment,
    run_directory: RunDirectory,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ToyRun(ToyConfig(), project, write_to_console=False).execute(run_directory, environment)

    assert capsys.readouterr().out == ""


# --------------------------------------------------------------------------------------------------
def test_the_log_file_names_the_run_its_configuration_and_the_messages_of_the_run(
    project: Project, environment: Environment, run_directory: RunDirectory
) -> None:
    ToyRun(ToyConfig(value=2.0), project, write_to_console=False).execute(
        run_directory, environment
    )

    log = run_directory.log_path.read_text()
    assert f"ToyRun {ToyConfig(value=2.0).run_id}" in log
    assert re.search(r"value\s+: 2\.0", log)
    assert "Writing the value 2.0" in log


# --------------------------------------------------------------------------------------------------
def test_the_logger_of_a_run_does_not_reach_the_logging_of_the_application(
    project: Project,
    environment: Environment,
    run_directory: RunDirectory,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.DEBUG):
        ToyRun(ToyConfig(), project, write_to_console=False).execute(run_directory, environment)

    assert "Writing the value" not in caplog.text


# --------------------------------------------------------------------------------------------------
def test_the_run_logger_closes_its_handlers_also_after_an_error(
    project: Project, run_directory: RunDirectory
) -> None:
    run = ToyRun(ToyConfig(), project, write_to_console=True)
    caught_loggers: list[logging.Logger] = []

    with pytest.raises(RuntimeError), run._run_logger(run_directory) as logger:
        caught_loggers.append(logger)
        raise RuntimeError("inside")

    assert caught_loggers[0].handlers == []


# --------------------------------------------------------------------------------------------------
def test_the_run_logger_creates_the_missing_parent_directories_of_the_log(
    project: Project, tmp_path: Path
) -> None:
    run = ToyRun(ToyConfig(), project, write_to_console=False)
    directory = RunDirectory(tmp_path / "not" / "yet" / "there")

    with run._run_logger(directory) as logger:
        logger.info("hello")

    assert "hello" in directory.log_path.read_text()
