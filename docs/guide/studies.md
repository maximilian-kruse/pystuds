# Studies

## The study module

A study is defined by a Python file that defines `STUDY`, a {py:class}`~pystuds.study.StudySetup`: the run type, a base configuration, a sweep, a name and description, the root directory of the study and, optionally, SLURM settings. The module is executed from its file, not imported, and is compiled from source, so the same file always gives the same study.

```python
STUDY = StudySetup(
    name="oscillator",
    description="Free vibration of a damped oscillator.",
    run_type=OscillatorRun,
    base=OscillatorConfig(),
    sweep=Product(Axis("damping_ratio", [0.05, 0.2, 1.5]), Axis("frequency", [1.0, 2.0])),
    root=PROJECT.path_relative_to_module(__file__, "working_data/oscillator"),
)
```

## Sweeps

A sweep is a tree of nodes that vary parameters of the base configuration, addressed by dotted paths (`"time_grid.num_samples"`):

- {py:class}`~pystuds.sweeps.Axis`: one parameter takes a list of values.
- {py:class}`~pystuds.sweeps.Zip`: parameters that vary together, element by element; the lengths must agree.
- {py:class}`~pystuds.sweeps.Product`: all combinations of its children.

A path may occur only once within a `Zip` or `Product`. `StudySetup.resolve_runs` gives the ordered list of runs, and `describe` an overview.

## Creating and loading

{py:meth}`Study.create <pystuds.study.Study.create>` resolves the module into the run list and writes the study record, including the environment, before any run starts. {py:meth}`Study.load <pystuds.study.Study.load>` reads it again. A study outlives the code it was created with: the runs are those recorded, not those the module resolves to now, so reading states, the run table and plots works whatever changed since. A `Study` holds the setup it was created or loaded with; to work with an edited module, load it again.

## Executing

{py:meth}`~pystuds.study.Study.execute_runs` executes what is not done yet and returns the outcome of every run. A failed run does not stop the others. Executing again skips finished runs and retries failed ones; `force=True` redoes everything, `include_active=True` restarts runs that are marked as submitted or running although their jobs have died. If the code or environment differs from the one recorded at creation, a warning lists the differences first.

## Extending

When the sweep grows, {py:meth}`~pystuds.study.Study.extend` adds the runs that the module now resolves to and the study does not have. Runs are added by id: a run keeps its identity, results and index, the new ones get the next indices.

## Results

{py:meth}`~pystuds.study.Study.plot_finished_runs` calls `report` of the run type for finished runs. {py:meth}`~pystuds.study.Study.write_run_table` writes `summary/run_table.csv`: one row per run with its swept parameters, state and metrics.
