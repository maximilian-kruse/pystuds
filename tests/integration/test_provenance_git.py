"""Integration tests of the git provenance against real git repositories."""

import hashlib
import logging
from pathlib import Path

import pytest

from pystuds import Project
from pystuds.provenance import (
    PATCH_FILE_NAME,
    EditablePackage,
    Environment,
    GitRepository,
    GitState,
    archive_environment,
)
from tests.helpers import FakeDistribution, GitWorkingTree, editable_direct_url

LATIN_1_TEXT = b"caf\xe9 = 1\n"


@pytest.fixture
def committed_tree(git_working_tree: GitWorkingTree) -> GitWorkingTree:
    git_working_tree.write("tracked.txt", "line\n")
    git_working_tree.write("pixi.lock", "lock one\n")
    git_working_tree.commit_all("initial")
    return git_working_tree


# ==================================================================================================
def test_state_of_a_clean_working_tree_has_the_commit_and_no_changes(
    committed_tree: GitWorkingTree,
) -> None:
    state = GitRepository(committed_tree.path).read_state()

    assert state == GitState(commit=committed_tree.head(), dirty=False, diff_sha256=None)


# --------------------------------------------------------------------------------------------------
def test_state_of_a_modified_tracked_file_has_the_hash_of_the_patch(
    committed_tree: GitWorkingTree,
) -> None:
    committed_tree.write("tracked.txt", "changed\n")
    repository = GitRepository(committed_tree.path)

    state = repository.read_state()
    patch = repository.read_uncommitted_changes()

    assert state.dirty is True
    assert b"+changed" in patch
    assert state.diff_sha256 == hashlib.sha256(patch).hexdigest()


# --------------------------------------------------------------------------------------------------
def test_state_tells_two_uncommitted_states_of_one_commit_apart(
    committed_tree: GitWorkingTree,
) -> None:
    repository = GitRepository(committed_tree.path)
    committed_tree.write("tracked.txt", "first change\n")
    first = repository.read_state()
    committed_tree.write("tracked.txt", "second change\n")
    second = repository.read_state()
    committed_tree.write("tracked.txt", "first change\n")
    first_again = repository.read_state()

    assert first.commit == second.commit
    assert first.diff_sha256 != second.diff_sha256
    assert first_again == first


# --------------------------------------------------------------------------------------------------
def test_state_of_an_untracked_file_is_dirty_but_has_no_patch(
    committed_tree: GitWorkingTree,
) -> None:
    committed_tree.write("new.txt", "new\n")

    state = GitRepository(committed_tree.path).read_state()

    assert state.dirty is True
    assert state.diff_sha256 is None


# --------------------------------------------------------------------------------------------------
def test_excluded_paths_are_left_out_of_the_patch(committed_tree: GitWorkingTree) -> None:
    committed_tree.write("pixi.lock", "lock two\n")
    committed_tree.write("tracked.txt", "changed\n")
    repository = GitRepository(committed_tree.path)

    patch = repository.read_uncommitted_changes([Path("pixi.lock")])

    assert b"tracked.txt" in patch
    assert b"pixi.lock" not in patch


# --------------------------------------------------------------------------------------------------
def test_a_change_of_an_excluded_file_alone_gives_an_empty_patch_and_no_hash(
    committed_tree: GitWorkingTree,
) -> None:
    committed_tree.write("pixi.lock", "lock two\n")
    repository = GitRepository(committed_tree.path)

    state = repository.read_state(excluded_paths=[Path("pixi.lock")])

    assert repository.read_uncommitted_changes([Path("pixi.lock")]) == b""
    assert state.diff_sha256 is None


# --------------------------------------------------------------------------------------------------
def test_state_considers_only_the_directory_and_below_in_a_larger_repository(
    git_working_tree: GitWorkingTree,
) -> None:
    git_working_tree.write("project/a.txt", "a\n")
    git_working_tree.write("other/b.txt", "b\n")
    git_working_tree.commit_all()
    git_working_tree.write("other/b.txt", "changed\n")
    git_working_tree.write("other/untracked.txt", "new\n")
    repository = GitRepository(git_working_tree.path / "project")

    assert repository.read_state().dirty is False
    assert repository.read_uncommitted_changes() == b""

    git_working_tree.write("project/a.txt", "changed\n")

    assert repository.read_state().dirty is True
    assert b"project/a.txt" in repository.read_uncommitted_changes()


# --------------------------------------------------------------------------------------------------
def test_the_patch_of_a_file_that_is_not_utf_8_applies_to_the_committed_state(
    git_working_tree: GitWorkingTree,
) -> None:
    git_working_tree.write("latin1.py", b"caf\xe9 = 0\n")
    git_working_tree.commit_all()
    git_working_tree.write("latin1.py", LATIN_1_TEXT)
    patch = GitRepository(git_working_tree.path).read_uncommitted_changes()
    git_working_tree.git("checkout", "--", "latin1.py")

    git_working_tree.git("apply", "-", input_bytes=patch)

    assert (git_working_tree.path / "latin1.py").read_bytes() == LATIN_1_TEXT


# --------------------------------------------------------------------------------------------------
def test_the_patch_of_a_binary_file_applies_to_the_committed_state(
    git_working_tree: GitWorkingTree,
) -> None:
    git_working_tree.write("data.bin", bytes(range(256)))
    git_working_tree.commit_all()
    changed = bytes(reversed(range(256))) + b"\x00\x01"
    git_working_tree.write("data.bin", changed)
    patch = GitRepository(git_working_tree.path).read_uncommitted_changes()
    git_working_tree.git("checkout", "--", "data.bin")

    git_working_tree.git("apply", "-", input_bytes=patch)

    assert (git_working_tree.path / "data.bin").read_bytes() == changed


# --------------------------------------------------------------------------------------------------
def test_a_repository_without_commits_reports_untracked_files_but_no_commit_and_stays_silent(
    git_working_tree: GitWorkingTree, caplog: pytest.LogCaptureFixture
) -> None:
    git_working_tree.write("new.txt", "new\n")

    with caplog.at_level(logging.WARNING):
        state = GitRepository(git_working_tree.path).read_state()

    assert state == GitState(commit=None, dirty=True, diff_sha256=None)
    assert caplog.text == ""


# --------------------------------------------------------------------------------------------------
def test_a_directory_outside_a_repository_gives_an_empty_state_and_stays_silent(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "plain").mkdir()

    with caplog.at_level(logging.WARNING):
        state = GitRepository(tmp_path / "plain").read_state()

    assert state == GitState(commit=None, dirty=None, diff_sha256=None)
    assert caplog.text == ""


# --------------------------------------------------------------------------------------------------
def test_a_missing_git_executable_gives_an_empty_state_and_a_warning(
    committed_tree: GitWorkingTree,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("PATH", "/nonexistent")

    with caplog.at_level(logging.WARNING):
        state = GitRepository(committed_tree.path).read_state()

    assert state == GitState(commit=None, dirty=None, diff_sha256=None)
    assert "git status" in caplog.text
    assert "provenance record lacks this entry" in caplog.text


# --------------------------------------------------------------------------------------------------
def test_a_git_that_does_not_answer_in_time_gives_an_empty_state_and_a_warning(
    committed_tree: GitWorkingTree,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr("pystuds.provenance.GIT_TIMEOUT_SECONDS", 1e-6)

    with caplog.at_level(logging.WARNING):
        state = GitRepository(committed_tree.path).read_state()

    assert state == GitState(commit=None, dirty=None, diff_sha256=None)
    assert "TimeoutExpired" in caplog.text


# ==================================================================================================
def test_environment_records_the_git_state_of_the_project_and_excludes_its_environment_files(
    committed_tree: GitWorkingTree, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("pystuds.provenance.importlib_metadata.distributions", lambda: [])
    committed_tree.write("pixi.lock", "lock two\n")
    project = Project(committed_tree.path, environment_files=(Path("pixi.lock"),))

    environment = Environment.collect_from_current_process(project)

    assert environment.git.commit == committed_tree.head()
    assert environment.git.dirty is True
    assert environment.git.diff_sha256 is None
    assert list(environment.environment_files_sha256) == ["pixi.lock"]


# --------------------------------------------------------------------------------------------------
def test_editable_packages_are_recorded_with_the_git_state_of_their_source(
    committed_tree: GitWorkingTree, project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    distribution = FakeDistribution("sibling", editable_direct_url(committed_tree.path))
    monkeypatch.setattr(
        "pystuds.provenance.importlib_metadata.distributions", lambda: [distribution]
    )

    packages = EditablePackage.collect_installed(project)

    assert packages["sibling"].git.commit == committed_tree.head()
    assert packages["sibling"].git.dirty is False


# --------------------------------------------------------------------------------------------------
def test_the_archive_holds_the_environment_files_and_the_patch_without_them(
    committed_tree: GitWorkingTree, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("pystuds.provenance.importlib_metadata.distributions", lambda: [])
    committed_tree.write("pixi.lock", "lock two\n")
    committed_tree.write("tracked.txt", "changed\n")
    project = Project(committed_tree.path, environment_files=(Path("pixi.lock"),))
    environment = Environment.collect_from_current_process(project)

    archived = archive_environment(environment, project, tmp_path / "archive")

    patch = (tmp_path / "archive" / PATCH_FILE_NAME).read_bytes()
    assert archived == ["pixi.lock", PATCH_FILE_NAME]
    assert (tmp_path / "archive" / "pixi.lock").read_text() == "lock two\n"
    assert b"tracked.txt" in patch
    assert b"pixi.lock" not in patch
    assert hashlib.sha256(patch).hexdigest() == environment.git.diff_sha256


# --------------------------------------------------------------------------------------------------
def test_the_archive_warns_if_the_working_tree_changed_after_the_environment_was_collected(
    committed_tree: GitWorkingTree, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("pystuds.provenance.importlib_metadata.distributions", lambda: [])
    committed_tree.write("tracked.txt", "changed\n")
    project = Project(committed_tree.path)
    environment = Environment.collect_from_current_process(project)
    committed_tree.write("tracked.txt", "changed again\n")

    with pytest.warns(UserWarning, match=f"{PATCH_FILE_NAME} does not match"):
        archive_environment(environment, project, tmp_path / "archive")


# --------------------------------------------------------------------------------------------------
def test_an_environment_of_a_clean_tree_archives_no_patch(
    committed_tree: GitWorkingTree, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("pystuds.provenance.importlib_metadata.distributions", lambda: [])
    project = Project(committed_tree.path)
    environment = Environment.collect_from_current_process(project)

    archived = archive_environment(environment, project, tmp_path / "archive")

    assert archived == []
    assert environment.git.diff_sha256 is None
