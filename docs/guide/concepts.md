# Concepts

## Configurations

A configuration is a frozen dataclass derived from {py:class}`~pystuds.config.RunConfig`. It holds paths and settings, never arrays. Nested dataclasses, unions of them, tuples and `None` are supported, and every configuration has a lossless JSON form, which is driven by the type hints of its fields. Nested dataclasses carry their class name as a `__type__` tag, so that two different strategies never serialize identically.

```python
@dataclass(frozen=True)
class SquareConfig(RunConfig):
    x: float
    label: str = field_outside_identity(default="")  # not part of the run id
```

{py:func}`~pystuds.config.field_outside_identity` marks a field that does not change the result, such as a label. It is stored with the configuration but excluded from the run id.

## Run ids

The run id is the first eight hexadecimal digits of the SHA-256 hash of the canonical JSON of the configuration (sorted keys, no whitespace). Class names are part of it, so renaming a configuration class changes the ids of all configurations that contain it. Paths inside the project are stored relative to the project root, which keeps ids equal across checkouts, git worktrees and the cluster.

Ids are strict: a different configuration is a different run with a different directory. Nothing is reused implicitly. A study that grows reuses finished runs explicitly, by id (see {doc}`studies`).

## Runs

A run is a pure function of its configuration. Subclass {py:class}`~pystuds.run.Run`, set `config_type` and `outputs` (the result files with a description), and implement `_execute` and `input_files`. A run type may also implement `report` to plot its results. Calling `execute` is the only way to run: it records the configuration, the metadata, the state, the log and the metrics of the run, and turns an exception into a recorded failure. A declared output that is missing fails the run; an undeclared file is a warning.

The run is given its {py:class}`~pystuds.project.Project`, which names the project root and the files that specify the environment (a lock file, for instance). The library does not guess either.

## Layout on disk

```text
<study root>/
  study/        study.json, environment.json, environment/ (archived environment files, source.patch)
  runs/<id>/    config.json, metadata.json, status.json, run.log, metrics.json, results/, plots/
  summary/      run_table.csv
  jobs/         submitit job folders and logs
```

A run that was never submitted or started has no directory and counts as pending. The states of a run are `pending`, `submitted`, `running`, `done` and `failed` ({py:class}`~pystuds.directories.RunState`).
