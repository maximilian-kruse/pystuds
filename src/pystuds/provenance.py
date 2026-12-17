"""Provenance of results: which code, environment and machine produced them.

The environment covers the Python version, the hashes of the environment files of the project (a
lock file pins all packages), and the git state of the project and of every editable (path)
dependency, which a lock file does not pin. It is collected once per submission. Every run adds its
own record (time, host, SLURM ids, input hashes), and a study archives the files behind the
fingerprints. The records are frozen dataclasses; `dataclasses.asdict` gives their JSON form.

Git is read through its command line and never stops a run: if it fails, the entries of the record
are `None`. A failure that is not an ordinary state of a directory (git missing, a timeout) is
logged as a warning, since the record then lacks its commit without anybody having decided so.

Constants:
    PATCH_FILE_NAME: Name of the archived patch of uncommitted changes.

Functions:
    archive_environment: Copy the files behind an `Environment` into a directory.

Classes:
    GitState: Commit and uncommitted changes of one git repository.
    GitRepository: Read the state and the uncommitted changes of one git repository.
    EditablePackage: An editable installed package and the git state of its source directory.
    Environment: What code the process runs, for the study description and each run.
    RunMetadata: Environment, inputs and machine of one run.
"""

import hashlib
import json
import logging
import os
import platform
import shutil
import socket
import subprocess
import warnings
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Self
from urllib.parse import unquote, urlparse

from pystuds.project import Project

LOGGER = logging.getLogger(__name__)
PATCH_FILE_NAME = "source.patch"
GIT_TIMEOUT_SECONDS = 10


# ==================================================================================================
def archive_environment(environment: Environment, project: Project, target_dir: Path) -> list[str]:
    """Copy the files behind the fingerprints of an `Environment` into `target_dir`.

    The `Environment` records hashes (of the environment files, of the uncommitted changes); the
    archive stores the files they stand for and warns if one no longer matches its hash, i.e. if it
    changed since the environment was collected. Together with the commit, the archived files
    rebuild the code and its environment without the original machine:

    - the environment files of the project (`Project.environment_files`), under their relative
      paths;
    - `source.patch`: the uncommitted changes of tracked files of the project, if any, without the
      environment files; `git apply` restores them on top of the commit. Untracked files are not
      included.

    Args:
        environment (Environment): The environment collected from the current process.
        project (Project): The project the environment was collected for.
        target_dir (Path): Directory to write to; created if missing, existing files stay.

    Returns:
        list[str]: The paths of all files in the target directory, relative to it, sorted.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    for path in project.environment_files:
        source = project.path / path
        if source.exists():
            (target_dir / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(source, target_dir / path)
        _warn_if_hash_differs(
            path.as_posix(),
            environment.environment_files_sha256.get(path.as_posix()),
            (target_dir / path).read_bytes() if (target_dir / path).exists() else None,
        )
    patch = GitRepository(project.path).read_uncommitted_changes(project.environment_files)
    if patch:
        (target_dir / PATCH_FILE_NAME).write_bytes(patch)
    _warn_if_hash_differs(PATCH_FILE_NAME, environment.git.diff_sha256, patch or None)
    return sorted(
        path.relative_to(target_dir).as_posix() for path in target_dir.rglob("*") if path.is_file()
    )


# --------------------------------------------------------------------------------------------------
def _hash_files(files: dict[str, Path]) -> dict[str, str | None]:
    """Content hash of each file, by its key; `None` for a missing file."""
    hashes: dict[str, str | None] = {}
    for key, path in files.items():
        if not path.exists():
            hashes[key] = None
            continue
        with path.open("rb") as file:
            hashes[key] = hashlib.file_digest(file, "sha256").hexdigest()
    return hashes


# --------------------------------------------------------------------------------------------------
def _warn_if_hash_differs(name: str, recorded_sha256: str | None, content: bytes | None) -> None:
    """Warn if the archived content does not have the hash recorded in the environment."""
    archived_sha256 = None if content is None else hashlib.sha256(content).hexdigest()
    if archived_sha256 != recorded_sha256:
        warnings.warn(
            f"The archived {name} does not match the environment collected before: it changed in "
            "between.",
            stacklevel=3,
        )


# ==================================================================================================
@dataclass(frozen=True)
class GitState:
    """The state of a git repository.

    Attributes:
        commit (str | None): Hash of the checked-out commit; `None` if not a git repository or git
            is unavailable.
        dirty (bool | None): Whether there are uncommitted changes or untracked files in the
            directory; `None` if unknown.
        diff_sha256 (str | None): Hash of the uncommitted changes of tracked files (see
            `GitRepository.read_uncommitted_changes`), so that two runs with the same commit but
            different uncommitted states can be told apart. Untracked files only set `dirty`.
    """

    commit: str | None
    dirty: bool | None
    diff_sha256: str | None


# ==================================================================================================
class GitRepository:
    """A git repository, read through the `git` command line.

    Every query returns `None` entries instead of raising if git fails, hangs or is unavailable,
    since metadata must never stop a run. Only the state of the directory itself and what is below
    it is considered, also if it is part of a larger repository.
    """

    def __init__(self, directory: Path) -> None:
        """Wrap the repository containing `directory`."""
        self._directory = directory

    # ----------------------------------------------------------------------------------------------
    def read_state(self, excluded_paths: Sequence[Path] = ()) -> GitState:
        """The commit, and whether and how the working tree differs from it.

        Args:
            excluded_paths (Sequence[Path]): Files, relative to `directory`, that are left out of
                the uncommitted changes (see `read_uncommitted_changes`). Defaults to none.

        Returns:
            GitState: The state; its entries are `None` where git cannot tell, e.g. outside of a
                repository.
        """
        status = self._run_git_in_subprocess("status", "--porcelain", "--", ".")
        dirty = None if status is None else bool(status.strip())
        changes = self.read_uncommitted_changes(excluded_paths) if dirty else None
        commit = self._run_git_in_subprocess("rev-parse", "HEAD")
        return GitState(
            commit=None if commit is None else commit.decode().strip(),
            dirty=dirty,
            diff_sha256=hashlib.sha256(changes).hexdigest() if changes else None,
        )

    # ----------------------------------------------------------------------------------------------
    def read_uncommitted_changes(self, excluded_paths: Sequence[Path] = ()) -> bytes | None:
        """The uncommitted changes of tracked files as an applicable patch.

        Binary files are included in full, so that the patch always applies. The patch is returned
        as bytes, exactly as git writes it, since the files it covers need not be valid UTF-8.

        Args:
            excluded_paths (Sequence[Path]): Files, relative to `directory`, that are left out,
                e.g. a lock file that git treats as binary and that is archived on its own.
                Defaults to none.

        Returns:
            bytes | None: The patch, empty if there are no changes; `None` if git fails.
        """
        exclusions = [f":(exclude){path.as_posix()}" for path in excluded_paths]
        return self._run_git_in_subprocess("diff", "--binary", "HEAD", "--", ".", *exclusions)

    # ----------------------------------------------------------------------------------------------
    def _run_git_in_subprocess(self, *arguments: str) -> bytes | None:
        """Output of a git command, or `None` if git fails, hangs or is unavailable.

        The output is returned as it is, so that a patch can be written out unchanged. A git that
        exits with an error is an ordinary answer (not a repository, no commit yet) and stays
        silent; a git that is missing or does not answer in time is logged.
        """
        try:
            completed = subprocess.run(
                ["git", "-C", str(self._directory), *arguments],
                capture_output=True,
                check=True,
                timeout=GIT_TIMEOUT_SECONDS,
            )
        except subprocess.CalledProcessError:
            return None
        except (OSError, subprocess.TimeoutExpired) as error:
            LOGGER.warning(
                f"`git {' '.join(arguments)}` in {self._directory} failed ({error!r}): the "
                "provenance record lacks this entry."
            )
            return None
        return completed.stdout


# ==================================================================================================
@dataclass(frozen=True)
class EditablePackage:
    """An editable installed package.

    Attributes:
        path (str): The source directory the package is installed from.
        git (GitState): The git state of that directory.
    """

    path: str
    git: GitState

    @classmethod
    def collect_installed(cls, project: Project) -> dict[str, Self]:
        """The editable packages installed in the current environment, found through PEP 610.

        The package of the project itself is left out.

        Args:
            project (Project): The project whose own source directory is not reported.

        Returns:
            dict[str, Self]: The packages by name, sorted.
        """
        packages: dict[str, EditablePackage] = {}
        for distribution in importlib_metadata.distributions():
            name = distribution.metadata.get("Name")
            source_directory = cls._find_source_directory(distribution)
            if (
                name is not None
                and source_directory is not None
                and source_directory.resolve() != project.path
            ):
                packages[name] = cls(
                    path=str(source_directory),
                    git=GitRepository(source_directory).read_state(),
                )
        return dict(sorted(packages.items()))

    # ----------------------------------------------------------------------------------------------
    @staticmethod
    def _find_source_directory(distribution: importlib_metadata.Distribution) -> Path | None:
        """The source directory of an editable installed distribution, else `None`."""
        text = distribution.read_text("direct_url.json")
        if text is None:
            return None
        try:
            direct_url = json.loads(text)
            url = urlparse(direct_url["url"])
            editable = direct_url.get("dir_info", {}).get("editable", False)
        except ValueError, KeyError, AttributeError, TypeError:
            return None  # malformed metadata of one package must not stop the collection
        if url.scheme != "file" or not editable:
            return None
        return Path(unquote(url.path))


# ==================================================================================================
@dataclass(frozen=True)
class Environment:
    """What environment the current process runs in.

    Attributes:
        python (str): Python version.
        environment_files_sha256 (dict[str, str | None]): Content hash of each environment file of
            the project (`Project.environment_files`), by path relative to the root; `None` for
            a file that does not exist.
        git (GitState): The git state of the project.
        editable_packages (dict[str, EditablePackage]): The editable packages by name, except the
            project itself (see `git`), with the git state of their source, since a lock file does
            not pin path dependencies.
    """

    python: str
    environment_files_sha256: dict[str, str | None]
    git: GitState
    editable_packages: dict[str, EditablePackage]

    @classmethod
    def collect_from_current_process(cls, project: Project) -> Self:
        """Collect the environment of the current process, for `project`."""
        return cls(
            python=platform.python_version(),
            environment_files_sha256=_hash_files(
                {path.as_posix(): project.path / path for path in project.environment_files}
            ),
            git=GitRepository(project.path).read_state(project.environment_files),
            editable_packages=EditablePackage.collect_installed(project),
        )

    # ----------------------------------------------------------------------------------------------
    def find_differences(self, recorded: dict[str, Any]) -> list[str]:
        """Describe how this environment differs from a recorded one.

        Args:
            recorded (dict[str, Any]): The JSON form of an environment (`dataclasses.asdict`), e.g.
                the one stored in the study description.

        Returns:
            list[str]: One line per differing entry, by dotted path, e.g.
                ``git.commit: recorded 'abc', now 'def'``; empty if the environments agree. An
                entry present in only one of them counts as `None` in the other.
        """
        before = self._flatten_dict(recorded)
        now = self._flatten_dict(asdict(self))
        return [
            f"{key}: recorded {before.get(key)!r}, now {now.get(key)!r}"
            for key in sorted(before.keys() | now.keys())
            if before.get(key) != now.get(key)
        ]

    # ----------------------------------------------------------------------------------------------
    @staticmethod
    def _flatten_dict(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
        """Nested dicts as one dict with dotted keys."""
        flat: dict[str, Any] = {}
        for key, value in data.items():
            if isinstance(value, dict):
                flat.update(Environment._flatten_dict(value, f"{prefix}{key}."))
            else:
                flat[f"{prefix}{key}"] = value
        return flat


# ==================================================================================================
@dataclass(frozen=True)
class RunMetadata:
    """Data for a run.

    Attributes:
        environment (Environment): The code the run executed.
        input_sha256 (dict[str, str | None]): Content hash of every input file, by path relative
            to the project root (absolute outside of it); `None` for a file that does not exist.
        host (str): Name of the machine.
        cpu_count (int | None): Number of cores of the machine.
        slurm_job_id (str | None): SLURM job id if the run is a cluster task.
        slurm_array_task_id (str | None): SLURM array task id if the run is a cluster task.
    """

    environment: Environment
    input_sha256: dict[str, str | None]
    host: str
    cpu_count: int | None
    slurm_job_id: str | None
    slurm_array_task_id: str | None

    @classmethod
    def collect_for_run(
        cls, input_files: Sequence[Path], environment: Environment, project: Project
    ) -> Self:
        """Collect the metadata of a run about to start.

        Args:
            input_files (Sequence[Path]): Files the run reads; a missing file is recorded as
                `None`.
            environment (Environment): The environment the run executes in. Collected once by the
                submitter instead of per run, since it costs several git calls and a scan of all
                installed packages.
            project (Project): The project, to which the paths of the input files are made
                relative.

        Returns:
            Self: The environment, the content hashes of the input files, the machine, and the
                SLURM job identifiers if the run is a cluster task.
        """
        absolute_files = [project.resolve_path(path) for path in input_files]
        return cls(
            environment=environment,
            input_sha256=_hash_files(
                {str(project.relative_path_if_inside(path)): path for path in absolute_files}
            ),
            host=socket.gethostname(),
            cpu_count=os.cpu_count(),
            slurm_job_id=os.environ.get("SLURM_JOB_ID"),
            slurm_array_task_id=os.environ.get("SLURM_ARRAY_TASK_ID"),
        )
