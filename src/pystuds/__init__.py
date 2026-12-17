"""Small library for scientific simulation studies.

A run is a pure function of one frozen configuration (`RunConfig`, `Run`) and leaves a record of
itself in its run directory. A study (`StudySetup`, `Study`) is a fixed list of runs from a base
configuration and a sweep (`Axis`, `Zip`, `Product`), executed locally or on SLURM
(`SlurmSettings`). The project that uses the library names its root directory (`Project`).

A run type and its study, in two modules of a project::

    @dataclass(frozen=True)
    class SquareConfig(RunConfig):
        x: float
        label: str = field_outside_identity(default="")  # not part of the run id

    class SquareRun(Run[SquareConfig]):
        config_type = SquareConfig
        outputs = {"square.npy": "The square of x."}  # relative to the results directory

        def input_files(self) -> list[Path]:
            return []

        def _execute(self, directory: RunDirectory, logger: logging.Logger) -> Metrics:
            np.save(directory.results_path / "square.npy", self.config.x**2)
            return {"square": self.config.x**2}

        def report(self, directory: RunDirectory) -> None:
            ...  # plots into directory.plots_path

    PROJECT = Project(Path(__file__).parent.parent)
    STUDY = StudySetup(
        name="squares",
        description="The square of x for a few x.",
        run_type=SquareRun,
        base=SquareConfig(x=0.0),
        sweep=Axis("x", [1.0, 2.0, 3.0]),
        root=PROJECT.path_relative_to_module(__file__, "../working_data/squares"),
    )

Then `Study.create(module_path, PROJECT)` writes the study record, `study.execute_runs()` runs
what is not done yet, and `study.write_run_table()` summarizes the metrics.

All type hints of the package are enforced at runtime via beartype: an argument or return value
that violates a hint raises a `beartype.roar.BeartypeCallHintViolation`.
"""

from beartype.claw import beartype_this_package

beartype_this_package()  # before the imports below: it hooks the modules imported afterwards

from pystuds._version import __version__
from pystuds.config import ConfigCodec, RunConfig, field_outside_identity
from pystuds.directories import RunDirectory, RunState
from pystuds.executor import SlurmSettings
from pystuds.project import Project
from pystuds.run import Metrics, Run, StepReporter
from pystuds.study import RunOutcome, Study, StudySetup
from pystuds.sweeps import Axis, Product, SweepNode, Zip

__all__ = [
    "Axis",
    "ConfigCodec",
    "Metrics",
    "Product",
    "Project",
    "Run",
    "RunConfig",
    "RunDirectory",
    "RunOutcome",
    "RunState",
    "SlurmSettings",
    "StepReporter",
    "Study",
    "StudySetup",
    "SweepNode",
    "Zip",
    "__version__",
    "field_outside_identity",
]
