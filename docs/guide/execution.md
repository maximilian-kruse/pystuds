# Execution

{py:meth}`Study.execute_runs <pystuds.study.Study.execute_runs>` hands the runs to an {py:class}`~pystuds.executor.Executor`. The `executor` field of the {py:class}`~pystuds.study.StudySetup` decides where they run. It is not part of a run's identity.

## In this process

With `executor=None`, runs execute one after the other in the current process. Use this for development and small studies.

## On SLURM

With {py:class}`~pystuds.executor.SlurmSettings`, every run becomes a task of a SLURM job array, submitted through [submitit](https://github.com/facebookincubator/submitit):

```python
executor = SlurmSettings(
    time_min=60, cpus_per_task=8, mem_gb=16, partition="batch", max_parallel=20
)
```

Before a job may start, the run is recorded as `submitted`; the task clears the files of any earlier attempt, executes the run, and records its end. A job that is lost (killed, timed out) is recorded as `failed` when its result is collected. With `wait=False`, `execute_runs` returns after submitting, and the states can be read later with `Study.read_states`.

SLURM tasks run in the file system of the submitting process, so the project and the environment must be reachable from the compute nodes.

## Cluster specifics

The library knows no package manager and no numerical library. What a task needs besides Python is given in the settings:

- `python_command`: the command that starts Python in the tasks, e.g. one that runs the interpreter of a particular environment.
- `setup_commands`: shell lines that run before Python starts, e.g. `module load`.
- `environment_variables`: variables exported before Python starts, e.g. thread counts.

Messages go to the `logging` logger of `pystuds.executor`; the application decides where they are shown.
