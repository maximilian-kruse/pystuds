"""The project that uses the library: its root directory and its environment files.

Paths in a run configuration are relative to the project root if they lie inside it. This keeps
the run id (a hash of the configuration, paths included) independent of where the project is
checked out: another checkout, a git worktree or the cluster gives the same ids. The library does
not guess the root, the project states it once and passes it on. A run holds its project, so that
it resolves the paths of its configuration against the same root that its id was computed with.

Classes:
    Project: The root directory of a project and the files that specify its environment.
"""

from dataclasses import dataclass
from pathlib import Path


# ==================================================================================================
@dataclass(frozen=True)
class Project:
    """A project: its root directory, where its git repository is, and its environment files.

    Attributes:
        path (Path): The root directory, absolute and resolved (symbolic links followed).
        environment_files (tuple[Path, ...]): The files that specify the software environment
            (a lock file, `pyproject.toml`), relative to the root. Their content hashes are
            recorded with every run, and a study archives them, so that the environment can be
            rebuilt later. They are left out of the patch of uncommitted changes, since they are
            archived on their own. Empty by default: the library knows no package manager.
    """

    path: Path
    environment_files: tuple[Path, ...] = ()

    def __post_init__(self) -> None:
        """Resolve the path.

        Raises:
            ValueError: If the path is not an existing directory, or an environment file is not
                given relative to it.
        """
        resolved = Path(self.path).resolve()
        if not resolved.is_dir():
            raise ValueError(f"The project root must be an existing directory, got {self.path}.")
        absolute = [str(path) for path in self.environment_files if Path(path).is_absolute()]
        if absolute:
            raise ValueError(f"Environment files must be relative to the root, got {absolute}.")
        object.__setattr__(self, "path", resolved)
        object.__setattr__(self, "environment_files", tuple(map(Path, self.environment_files)))

    # ----------------------------------------------------------------------------------------------
    def resolve_path(self, path: Path) -> Path:
        """The absolute form of a configured path.

        A relative path is relative to the project root, not to the working directory, so that a
        run does not depend on where it is started from. An absolute path stays as it is.
        """
        return path if path.is_absolute() else self.path / path

    # ----------------------------------------------------------------------------------------------
    def relative_path_if_inside(self, path: Path) -> Path:
        """The form of a path in a configuration: relative to the root if it lies inside it.

        Outside the project there is no relative form, so the path is absolute.

        Args:
            path (Path): Absolute path, or relative to the working directory.

        Returns:
            Path: Relative to the project root if inside it, else absolute.
        """
        resolved = path.resolve()
        if resolved.is_relative_to(self.path):
            return resolved.relative_to(self.path)
        return resolved

    # ----------------------------------------------------------------------------------------------
    def path_relative_to_module(self, module_file: str | Path, relative_path: str | Path) -> Path:
        """A path given relative to a module file, in the form a configuration holds it.

        A bare relative path in a configuration is relative to the project root, whatever module
        writes it. A module that wants to name a path relative to itself (a study module and its
        data, for example) passes `__file__` here.

        Args:
            module_file (str | Path): The module file, pass `__file__`.
            relative_path (str | Path): Path relative to the directory of the module file; may
                contain `..`. An absolute path is independent of the module and is treated like
                the result: relative to the project root if it lies inside it.

        Returns:
            Path: Relative to the project root if inside it, else absolute (see
                `relative_path_if_inside`).
        """
        return self.relative_path_if_inside(Path(module_file).resolve().parent / relative_path)
