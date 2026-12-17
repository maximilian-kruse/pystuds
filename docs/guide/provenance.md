# Provenance

Every study and every run records what produced it, so that results can be traced back long after the fact.

## The environment of a study

{py:class}`~pystuds.provenance.Environment` is collected once, when the study is created, and written to `study/environment.json`. It holds:

- the Python version,
- the hashes of the environment files named by the {py:class}`~pystuds.project.Project` (a lock file pins all packages),
- the git commit and the uncommitted changes of the project, and
- the same for every editable (path) dependency, which a lock file does not pin.

The files behind the hashes, and the patch of uncommitted changes (`source.patch`), are archived in `study/environment/`. When runs are executed later, a warning lists any difference to the recorded environment.

## The metadata of a run

{py:class}`~pystuds.provenance.RunMetadata` is written to `metadata.json` of every run: the environment it actually executed in, the content hashes of its input files (`Run.input_files`), the time, the host and the SLURM job ids.

## Git

Git is read through its command line and never stops a run: if it fails, the entries of the record are `None`. A failure that is not an ordinary state of a directory (git missing, a timeout) is logged as a warning.
