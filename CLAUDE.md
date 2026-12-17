# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# pystuds
Small library for reproducible simulation studies (Python ≥3.14; only NumPy, submitit and beartype
as dependencies). A **run** is a pure function of one frozen configuration; a **study** is a fixed
list of runs from a base configuration and a sweep, executed in-process or as a SLURM job array,
with a provenance record. Extracted from the generic run/study code of `bayes-cep`, which will
consume it.

**Procedure (non-trivial tasks):** inspect code and conventions → short plan → smallest
appropriate change → run checks → review the diff. Re-read all changes and docstrings before
reporting.

## Environment (pixi)
- NEVER bare `python`/`pip`/`conda`/`uv`; always `pixi run ...`. Ask before adding deps. Never
  hand-edit `pixi.lock`; commit it with `pyproject.toml` (holds all pixi config; no `pixi.toml`).
- Envs: `default` (numpy, submitit, beartype), `dev` (+ruff, pre-commit), `examples` (+jupyterlab,
  matplotlib), `docs` (`examples` + Sphinx, pydata theme, myst-nb), `test` (`examples` + pytest,
  pytest-xdist, nbclient). Tools need `-e`:
  - `pixi run -e dev ruff check src tests examples` / `ruff format src tests examples`
  - `pixi run -e test pytest [path::test] [-n auto]`
  - `pixi run -e docs docs` builds the Sphinx docs with `-W` (warnings are errors); `docs/api/generated`
    and `docs/tutorials` (a copy of `examples/`) are generated and git-ignored. Docstrings are RST for
    Sphinx: no markdown fences, no inline literals across a line break, double backticks for `a:b`.
  - `pixi run -e dev pre-commit run --files <files>`
  - `pixi run -e examples jupyter lab` (from `examples/`)
- Tests (`tests/`): `unit/` mirrors the modules; `integration/` covers studies on disk, real git
  repositories, a fake SLURM cluster (`FakeAutoExecutor` in `tests/helpers.py`, never a real one),
  `cloudpickle` transport and the example notebook. Building blocks are in `tests/helpers.py`
  (toy run type, study-module writers), fixtures only in `conftest.py`. The pinned run ids are
  deliberate: update them only if a change of the identity is intended. No imports inside tests.
- Never commit or push unless asked; leave changes unstaged for review.

## Architecture
Modules in `src/pystuds/`; `__init__.py` exports only the public API (what a project defines or
calls); the rest stays importable from its module.
- `config.py`: `RunConfig` (frozen dataclass base) and `ConfigCodec`, the type-driven JSON
  encoding. The **run id** is the first 8 hex digits of the sha256 of the identity JSON (sorted
  keys, no whitespace), computed after a decode round trip so that types are coerced. `__type__`
  is the class `__name__`, so class names are part of the identity. Fields declared with
  `field_outside_identity` are not hashed. Containers must be annotated exactly `tuple`, `list`
  or `dict`. Ids stay strict on purpose; reuse is explicit (`Study.extend`,
  `field_outside_identity`), never by omitting defaults or rebinding ids.
- `project.py`: `Project(path, environment_files)`, the root that paths in configurations are
  relative to, set explicitly and passed on; there is no global and no discovery. pystuds does not
  know the package manager: the files that specify the environment are `environment_files`.
- `run.py`: `Run[ConfigT]` ABC. `execute` is the template method and the only way to run: it
  records config, metadata, status, log and metrics. A subclass sets `config_type` and `outputs`
  (keys relative to `results/`; a key ending in `/` stands for everything below) and implements
  `input_files`, `_execute` and `report`. `execute` creates `results/`, the study creates
  `plots/`. A failing run is recorded as `failed` and not raised; interruptions are recorded and
  raised again.
- `directories.py`: the layout and the atomic JSON records. `RunDirectory` (state machine
  `PENDING/SUBMITTED/RUNNING/DONE/FAILED`), `StudyDirectory`. All file names are constants here.
- `provenance.py`: `Environment` (Python, hashes of the environment files, git state of the
  project and of editable packages), `RunMetadata`, `archive_environment`. Git is read through its
  command line and never stops a run; the patch is kept as bytes.
- `executor.py`: `SlurmSettings` and `Executor`. `settings=None` runs in-process one after the
  other. Everything cluster- or environment-specific is a setting (`python_command`,
  `setup_commands`, `environment_variables`), never code.
- `sweeps.py`: `Axis`, `Zip`, `Product` over dotted configuration paths; clashes between
  parameters are rejected at construction.
- `study.py`: `StudySetup` (what a study module defines as `STUDY`; the module is compiled from
  source and executed, not imported, so edits are never served from a stale bytecode cache) and
  `Study` (on disk). `Study.load` reads the record, not the module: reading works whatever
  changed. `execute_runs` resolves the module and looks every pending run up by id, and raises if
  it cannot be resolved. `extend` adds runs by id with the next indices.

Disk layout: `<root>/study/` (record, environment, `source.patch`), `<root>/runs/<id>/`
(`config.json`, `metadata.json`, `status.json`, `run.log`, `metrics.json`, `results/`, `plots/`),
`<root>/summary/run_table.csv`, `<root>/jobs/`. The executor is the only code that removes the
files of an earlier attempt.

`examples/` holds a runnable study module and a tutorial notebook; keep them working. Notebooks
are committed without outputs (`nbstripout`).

## Design
- Priorities: correctness and reproducibility > clear APIs > convenience.
- Explicit over clever; composition over inheritance; frozen dataclasses for settings and records.
- Validate once at the public API (`ValueError`/`TypeError` with the offending value). Type hints
  are enforced at runtime by `beartype_this_package()` in `__init__.py`, which must run before the
  modules are imported; so annotate precisely, and annotate a parameter that receives unchecked user
  data (the values of a run's metrics) as `object`. beartype checks one random item of a container.
- Messages go through `logging`; the application configures it.
- Breaking the public API is fine if it makes the library simpler.

## Code style
- Google docstrings, full type hints, `@override`. Ruff (line length 100, no relative imports); no
  `# noqa` without a documented reason. No imports inside functions.
- Long, self-explanatory names; no short generic ones.
- Order in a module: constants, then functions, then classes; public before private. Separator
  comments: `# ` + 98 `=` before top-level functions and classes, `# ` + 98 `-` between
  top-level pieces of the same kind, `    # ` + 94 `-` between methods.
- Docstring everything: purpose, shapes and dtypes where they matter, what is and is not part of a
  run's identity. Module docstrings list their constants, functions and classes.
