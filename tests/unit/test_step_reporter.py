"""Unit tests of `StepReporter`."""

import logging

import pytest

from pystuds import StepReporter


@pytest.fixture
def reporter_logger(caplog: pytest.LogCaptureFixture) -> logging.Logger:
    caplog.set_level(logging.INFO, logger="step_reporter_test")
    return logging.getLogger("step_reporter_test")


# ==================================================================================================
def test_step_numbers_the_steps_and_reports_their_duration(
    reporter_logger: logging.Logger, caplog: pytest.LogCaptureFixture
) -> None:
    steps = StepReporter(reporter_logger)

    with steps.step("Loading data"):
        pass
    with steps.step("Computing"):
        pass

    messages = [record.getMessage() for record in caplog.records]
    assert messages[0] == "[1] Loading data ..."
    assert messages[1].startswith("      done in ")
    assert messages[2] == "[2] Computing ..."
    assert messages[3].endswith(" s")


# --------------------------------------------------------------------------------------------------
def test_step_does_not_report_completion_if_its_body_raises(
    reporter_logger: logging.Logger, caplog: pytest.LogCaptureFixture
) -> None:
    steps = StepReporter(reporter_logger)

    with pytest.raises(RuntimeError, match="inside"), steps.step("Failing"):
        raise RuntimeError("inside")

    assert [record.getMessage() for record in caplog.records] == ["[1] Failing ..."]


# --------------------------------------------------------------------------------------------------
def test_step_counts_a_failed_step_too(
    reporter_logger: logging.Logger, caplog: pytest.LogCaptureFixture
) -> None:
    steps = StepReporter(reporter_logger)

    with pytest.raises(RuntimeError), steps.step("Failing"):
        raise RuntimeError

    with steps.step("Next"):
        pass

    assert "[2] Next ..." in [record.getMessage() for record in caplog.records]
