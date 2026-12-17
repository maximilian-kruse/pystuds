# pystuds

**Reproducible Simulation Studies in Python**

pystuds is a small Python library for simulation studies: many runs of one computation over a grid of parameters, executed locally or on a SLURM cluster, with a record of what produced every result. A **run** is a pure function of one frozen configuration. A **study** is a fixed list of runs, made from a base configuration and a sweep over its parameters. Everything a run leaves behind lies in its own directory, named by the hash of its configuration.

## Key Features
- **Runs as pure functions of a configuration** (`Run`, `RunConfig`): the configuration is a frozen dataclass, nested dataclasses and unions included, with a lossless JSON form. Its content hash is the run id, so the same configuration always has the same directory and results are never recomputed by accident.
- **Sweeps** (`Axis`, `Zip`, `Product`): vary parameters one by one, together, or in all combinations, addressed by dotted paths into the configuration (`"prior.kappa"`).
- **Studies on disk** (`StudySetup`, `Study`): a study is created once, then executed, resumed after failures, extended when the sweep grows, plotted and summarized in a table of parameters and metrics. A study can be read again long after the code that created it has changed.
- **Local or SLURM execution** (`SlurmSettings`): runs execute in the current process, or as a SLURM job array through [submitit](https://github.com/facebookincubator/submitit). Cluster specifics, such as modules or environment variables, are settings and not part of the library.
- **Provenance**: every study and run records the Python version, the git commit and uncommitted changes of the project and of its editable dependencies, the hashes of its lock files and input files, and the machine. The files behind the hashes are archived with the study.
- **Failure handling**: a failed run is recorded with its traceback and does not stop the study; a run that is killed stays visibly unfinished and can be restarted.
- **Few dependencies**: NumPy, submitit and beartype.

:::{note}
**Requirements.** pystuds requires Python 3.14 or newer. It does not know your package manager: the files that specify your environment are given to the {py:class}`~pystuds.project.Project` explicitly.
:::

## Installation

pystuds uses the [pixi](https://pixi.sh) package manager, which provides a lock file for a reproducible environment. Clone the repository and set up the default environment in the project root directory:

```bash
git clone https://github.com/maximilian-kruse/pystuds.git
cd pystuds
pixi install
```

| Environment | Contents |
| --- | --- |
| `default` | NumPy, submitit and beartype |
| `dev` | `default` + Ruff and pre-commit |
| `examples` | `default` + JupyterLab and Matplotlib, to run the tutorial notebook |
| `docs` | `examples` + Sphinx and its extensions, to build the documentation |
| `test` | `examples` + pytest and the notebook runner |

## Where to start

::::{grid} 1 1 2 3
:gutter: 3

:::{grid-item-card} {octicon}`rocket;1.4em;card-icon` Tutorial
:link: tutorials/example
:link-type: doc
:class-card: pystuds-card

A study of a damped oscillator, from creation to extension.
:::

:::{grid-item-card} {octicon}`book;1.4em;card-icon` Concepts
:link: guide/concepts
:link-type: doc
:class-card: pystuds-card

Runs, configurations, run ids and the layout of a study on disk.
:::

:::{grid-item-card} {octicon}`workflow;1.4em;card-icon` Studies
:link: guide/studies
:link-type: doc
:class-card: pystuds-card

Define, create, execute, extend and summarize a study.
:::

:::{grid-item-card} {octicon}`server;1.4em;card-icon` Execution
:link: guide/execution
:link-type: doc
:class-card: pystuds-card

Local execution, SLURM job arrays and cluster settings.
:::

:::{grid-item-card} {octicon}`history;1.4em;card-icon` Provenance
:link: guide/provenance
:link-type: doc
:class-card: pystuds-card

What is recorded about the code, the environment and the machine.
:::

:::{grid-item-card} {octicon}`code;1.4em;card-icon` API
:link: api/index
:link-type: doc
:class-card: pystuds-card

All modules, classes and functions.
:::

::::

## Development

Tasks are run with `pixi run`:

| Task | Command |
| --- | --- |
| Tests | `pixi run -e test pytest` |
| Lint | `pixi run -e dev lint` |
| Format | `pixi run -e dev format` |
| Build documentation | `pixi run -e docs docs` |
| Serve documentation locally | `pixi run -e docs docs-serve` |

## License

pystuds is released under the [MIT License](https://github.com/maximilian-kruse/pystuds/blob/main/LICENSE).

```{toctree}
:hidden:

Tutorial <tutorials/example>
guide/concepts
Studies <guide/studies>
guide/execution
guide/provenance
API <api/index>
```
