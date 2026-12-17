![Python Version](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fmaximilian-kruse%2Fpystuds%2Fmain%2Fpyproject.toml)
![License](https://img.shields.io/github/license/maximilian-kruse/pystuds)
![Beartype](https://github.com/beartype/beartype-assets/raw/main/badge/bear-ified.svg)
![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)

# pystuds: Reproducible Simulation Studies in Python

pystuds is a small Python library for simulation studies: many runs of one computation over a grid of parameters, executed locally or on a SLURM cluster, with a record of what produced every result. A **run** is a pure function of one frozen configuration. A **study** is a fixed list of runs, made from a base configuration and a sweep over its parameters. Everything a run leaves behind lies in its own directory, named by the hash of its configuration.

## Key Features
- **Runs as pure functions of a configuration** (`Run`, `RunConfig`): the configuration is a frozen dataclass, nested dataclasses and unions included, with a lossless JSON form. Its content hash is the run id, so the same configuration always has the same directory and results are never recomputed by accident.
- **Sweeps** (`Axis`, `Zip`, `Product`): vary parameters one by one, together, or in all combinations, addressed by dotted paths into the configuration (`"prior.kappa"`).
- **Studies on disk** (`StudySetup`, `Study`): a study is created once, then executed, resumed after failures, extended when the sweep grows, plotted and summarized in a table of parameters and metrics. A study can be read again long after the code that created it has changed.
- **Local or SLURM execution** (`SlurmSettings`): runs execute in the current process, or as a SLURM job array through [submitit](https://github.com/facebookincubator/submitit). Cluster specifics, such as modules or environment variables, are settings and not part of the library.
- **Provenance**: every study and run records the Python version, the git commit and uncommitted changes of the project and of its editable dependencies, the hashes of its lock files and input files, and the machine. The files behind the hashes are archived with the study.
- **Failure handling**: a failed run is recorded with its traceback and does not stop the study; a run that is killed stays visibly unfinished and can be restarted.
- **Few dependencies**: NumPy, submitit and beartype.

> [!NOTE]
> pystuds requires Python 3.14 or newer. It does not know your package manager: the files that specify your environment (a lock file, for instance) are given to the `Project` explicitly.

## Documentation

The [documentation](https://maximilian-kruse.github.io/pystuds) has a tutorial, guides on the concepts, studies, execution and provenance, and the API reference. Build it locally with `pixi run -e docs docs`.

## Getting Started

pystuds uses the [pixi](https://pixi.sh) package manager, which provides a lock file for a reproducible environment:
```bash
git clone https://github.com/maximilian-kruse/pystuds.git
cd pystuds
pixi install
```
The environments add what is needed on top of the library:

| Environment | Contents |
| --- | --- |
| `default` | NumPy, submitit and beartype |
| `dev` | `default` + Ruff and pre-commit |
| `examples` | `default` + JupyterLab and Matplotlib, to run the example notebook |
| `docs` | `examples` + Sphinx and its extensions, to build the documentation |
| `test` | `examples` + pytest, pytest-xdist and the notebook runner |

For a first example, see the [`example`](examples/example.ipynb) notebook, which creates, executes, inspects and extends a study of a damped oscillator. Its study module is [`oscillator_study.py`](examples/oscillator_study.py). To open it:
```bash
cd examples
pixi run -e examples jupyter lab
```

## Development

Tools run in the pixi environments:
```bash
pixi run -e dev ruff check src tests examples
pixi run -e dev ruff format src tests examples
pixi run -e test pytest -n auto
pixi run -e docs docs
pixi run -e dev pre-commit install
```

## License

pystuds is released under the [MIT License](LICENSE).
