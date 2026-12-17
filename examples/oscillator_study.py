"""Example study: the free vibration of a damped oscillator.

The run type solves x'' + 2 zeta omega x' + omega^2 x = 0 with x(0) = 1 and x'(0) = 0 in closed
form, writes the trajectory and records a few metrics. The study sweeps the damping ratio against
the pairs (frequency, number of samples) that vary together. The solution is implemented for the
underdamped case only, so a damping ratio of 1 or more makes a run fail, which shows how a study
deals with failures.

A study module defines the configuration, the run type and `STUDY`. It is executed from its file
(`StudySetup.load_from_module_file`), not imported.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from pystuds import (
    Axis,
    Metrics,
    Product,
    Project,
    Run,
    RunConfig,
    RunDirectory,
    StudySetup,
    Zip,
    field_outside_identity,
)

# The project of the study: the directory that paths in configurations are relative to, and the
# files that specify its software environment. The notebook states the same project.
PROJECT = Project(
    Path(__file__).parent.parent,
    environment_files=(Path("pyproject.toml"), Path("pixi.lock")),
)


# ==================================================================================================
@dataclass(frozen=True)
class TimeGrid:
    """Uniform time grid.

    Attributes:
        duration (float): End time; the grid starts at 0.
        num_samples (int): Number of grid points.
    """

    duration: float
    num_samples: int


# ==================================================================================================
@dataclass(frozen=True)
class OscillatorConfig(RunConfig):
    """Configuration of one oscillator run.

    Attributes:
        frequency (float): Undamped angular frequency omega.
        damping_ratio (float): Damping ratio zeta; the solution needs `0 <= zeta < 1`.
        time_grid (TimeGrid): The times at which the solution is evaluated.
        note (str): Free text for the reader. Not part of the run identity: changing it does not
            change the run id, so the results of a run stay valid.
    """

    frequency: float
    damping_ratio: float
    time_grid: TimeGrid
    note: str = field_outside_identity(default="")


# ==================================================================================================
class OscillatorRun(Run[OscillatorConfig]):
    """Evaluate the closed-form solution of the damped oscillator."""

    config_type = OscillatorConfig
    outputs = {"trajectory.npy": "Times (row 0) and displacements (row 1), shape (2, num_samples)."}
    plot_name = "trajectory.png"

    def input_files(self) -> list[Path]:
        return []  # the run reads no files; otherwise their content hashes go to the metadata

    def _execute(self, directory: RunDirectory, logger: logging.Logger) -> Metrics:
        config = self.config
        if not 0.0 <= config.damping_ratio < 1.0:
            raise ValueError(f"Only underdamped motion is implemented, got {config.damping_ratio}.")
        damped_frequency = config.frequency * np.sqrt(1.0 - config.damping_ratio**2)
        decay_rate = config.damping_ratio * config.frequency
        times = np.linspace(0.0, config.time_grid.duration, config.time_grid.num_samples)
        displacement = np.exp(-decay_rate * times) * (
            np.cos(damped_frequency * times)
            + decay_rate / damped_frequency * np.sin(damped_frequency * times)
        )
        logger.info(f"Damped frequency {damped_frequency:.4f}")
        np.save(directory.results_path / "trajectory.npy", np.stack([times, displacement]))
        return {
            "damped_frequency": damped_frequency,  # numpy scalars are fine, they become floats
            "final_amplitude": abs(displacement[-1]),
            "num_zero_crossings": int(np.sum(np.diff(np.sign(displacement)) != 0)),
        }

    def report(self, directory: RunDirectory) -> None:
        times, displacement = np.load(directory.results_path / "trajectory.npy")
        figure = Figure(figsize=(5, 3), layout="tight")  # no pyplot: no backend, no global state
        axes = figure.subplots()
        axes.plot(times, displacement)
        axes.set(xlabel="time", ylabel="displacement", title=f"zeta = {self.config.damping_ratio}")
        figure.savefig(directory.plots_path / self.plot_name, dpi=100)


# ==================================================================================================
STUDY = StudySetup(
    name="oscillator",
    description="Free vibration of a damped oscillator for several damping ratios.",
    run_type=OscillatorRun,
    base=OscillatorConfig(
        frequency=2.0,
        damping_ratio=0.0,
        time_grid=TimeGrid(duration=10.0, num_samples=400),
    ),
    sweep=Product(
        Axis("damping_ratio", [0.05, 0.2, 1.5]),
        # A higher frequency needs more samples: these two parameters vary together.
        Zip(Axis("frequency", [1.0, 2.0]), Axis("time_grid.num_samples", [200, 400])),
    ),
    root=PROJECT.path_relative_to_module(__file__, "working_data/oscillator"),
)
