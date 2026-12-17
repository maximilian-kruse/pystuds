"""Unit tests of the provenance records that need no git repository."""

import hashlib
import json
import warnings
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from pystuds import Project
from pystuds.provenance import (
    PATCH_FILE_NAME,
    EditablePackage,
    Environment,
    GitState,
    RunMetadata,
    archive_environment,
)
from tests.helpers import FakeDistribution, editable_direct_url, make_environment


def sha256_of(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


# ==================================================================================================
def test_source_directory_of_an_editable_distribution_is_read_from_its_direct_url(
    tmp_path: Path,
) -> None:
    distribution = FakeDistribution("pkg", editable_direct_url(tmp_path / "source"))

    found = EditablePackage._find_source_directory(distribution)  # type: ignore[arg-type]

    assert found == tmp_path / "source"


# --------------------------------------------------------------------------------------------------
def test_source_directory_decodes_percent_escapes_of_the_url(tmp_path: Path) -> None:
    source_directory = tmp_path / "with space"
    distribution = FakeDistribution("pkg", editable_direct_url(source_directory))

    found = EditablePackage._find_source_directory(distribution)  # type: ignore[arg-type]

    assert found == source_directory


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "direct_url",
    [
        None,
        "not json",
        "[]",
        json.dumps({"dir_info": {"editable": True}}),
        json.dumps({"url": "file:///x", "dir_info": {"editable": False}}),
        json.dumps({"url": "file:///x"}),
        json.dumps({"url": "https://example.org/x", "dir_info": {"editable": True}}),
    ],
    ids=["absent", "invalid", "list", "no-url", "not-editable", "no-dir-info", "not-a-file"],
)
def test_source_directory_is_none_for_everything_but_an_editable_local_install(
    direct_url: str | None,
) -> None:
    distribution = FakeDistribution("pkg", direct_url)

    assert EditablePackage._find_source_directory(distribution) is None  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------------------
def test_collect_installed_lists_editable_packages_by_name_and_leaves_out_the_project(
    project: Project, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "sibling_b").mkdir()
    (tmp_path / "sibling_a").mkdir()
    distributions = [
        FakeDistribution("b-package", editable_direct_url(tmp_path / "sibling_b")),
        FakeDistribution("a-package", editable_direct_url(tmp_path / "sibling_a")),
        FakeDistribution("the-project", editable_direct_url(project.path)),
        FakeDistribution("regular", None),
        FakeDistribution(None, editable_direct_url(tmp_path / "sibling_a")),
    ]
    monkeypatch.setattr(
        "pystuds.provenance.importlib_metadata.distributions", lambda: distributions
    )

    packages = EditablePackage.collect_installed(project)

    assert list(packages) == ["a-package", "b-package"]
    assert packages["a-package"].path == str(tmp_path / "sibling_a")
    assert packages["a-package"].git == GitState(commit=None, dirty=None, diff_sha256=None)


# ==================================================================================================
def test_environment_records_python_and_hashes_of_the_environment_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "pixi.lock").write_bytes(b"lock content")
    monkeypatch.setattr("pystuds.provenance.importlib_metadata.distributions", lambda: [])
    project = Project(tmp_path, environment_files=(Path("pixi.lock"), Path("absent.toml")))

    environment = Environment.collect_from_current_process(project)

    assert environment.environment_files_sha256 == {
        "pixi.lock": sha256_of(b"lock content"),
        "absent.toml": None,
    }
    assert environment.python.count(".") == 2
    assert environment.editable_packages == {}


# --------------------------------------------------------------------------------------------------
def test_environment_outside_a_git_repository_has_an_empty_git_state(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("pystuds.provenance.importlib_metadata.distributions", lambda: [])

    environment = Environment.collect_from_current_process(project)

    assert environment.git == GitState(commit=None, dirty=None, diff_sha256=None)


# --------------------------------------------------------------------------------------------------
def test_find_differences_is_empty_for_equal_environments() -> None:
    environment = make_environment()

    assert environment.find_differences(asdict(environment)) == []


# --------------------------------------------------------------------------------------------------
def test_find_differences_names_changed_entries_by_dotted_path() -> None:
    recorded = make_environment()
    now = replace(
        recorded,
        python="3.15.0",
        git=GitState(commit="abc", dirty=True, diff_sha256=None),
    )

    differences = now.find_differences(asdict(recorded))

    assert differences == [
        "git.commit: recorded None, now 'abc'",
        "git.dirty: recorded None, now True",
        "python: recorded '3.14.0', now '3.15.0'",
    ]


# --------------------------------------------------------------------------------------------------
def test_find_differences_treats_an_entry_present_on_one_side_only_as_none() -> None:
    recorded = make_environment()
    now = replace(recorded, environment_files_sha256={"pixi.lock": "abc"})

    differences = now.find_differences(asdict(recorded))

    assert differences == ["environment_files_sha256.pixi.lock: recorded None, now 'abc'"]


# --------------------------------------------------------------------------------------------------
def test_find_differences_compares_nested_editable_packages() -> None:
    recorded = make_environment()
    package = EditablePackage(path="/src", git=GitState("abc", False, None))
    now = replace(recorded, editable_packages={"sibling": package})

    differences = now.find_differences(asdict(recorded))

    assert "editable_packages.sibling.git.commit: recorded None, now 'abc'" in differences


# ==================================================================================================
def test_run_metadata_keys_input_files_relative_to_the_project(project: Project) -> None:
    (project.path / "data").mkdir()
    (project.path / "data" / "in.txt").write_bytes(b"input")

    metadata = RunMetadata.collect_for_run([Path("data/in.txt")], make_environment(), project)

    assert metadata.input_sha256 == {"data/in.txt": sha256_of(b"input")}


# --------------------------------------------------------------------------------------------------
def test_run_metadata_resolves_relative_inputs_against_the_project_not_the_working_directory(
    project: Project, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (project.path / "in.txt").write_bytes(b"input")
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")

    metadata = RunMetadata.collect_for_run([Path("in.txt")], make_environment(), project)

    assert metadata.input_sha256 == {"in.txt": sha256_of(b"input")}


# --------------------------------------------------------------------------------------------------
def test_run_metadata_keys_input_files_outside_the_project_by_absolute_path(
    project: Project, tmp_path: Path
) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"input")

    metadata = RunMetadata.collect_for_run([outside], make_environment(), project)

    assert metadata.input_sha256 == {str(outside.resolve()): sha256_of(b"input")}


# --------------------------------------------------------------------------------------------------
def test_run_metadata_records_a_missing_input_file_as_none(project: Project) -> None:
    metadata = RunMetadata.collect_for_run([Path("missing.txt")], make_environment(), project)

    assert metadata.input_sha256 == {"missing.txt": None}


# --------------------------------------------------------------------------------------------------
def test_run_metadata_records_the_environment_and_the_machine(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("pystuds.provenance.socket.gethostname", lambda: "node-17")
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("SLURM_ARRAY_TASK_ID", raising=False)
    environment = make_environment()

    metadata = RunMetadata.collect_for_run([], environment, project)

    assert metadata.environment is environment
    assert metadata.host == "node-17"
    assert metadata.cpu_count is None or metadata.cpu_count >= 1
    assert metadata.slurm_job_id is None
    assert metadata.slurm_array_task_id is None


# --------------------------------------------------------------------------------------------------
def test_run_metadata_records_the_slurm_identifiers_of_a_cluster_task(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SLURM_JOB_ID", "4711")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "3")

    metadata = RunMetadata.collect_for_run([], make_environment(), project)

    assert (metadata.slurm_job_id, metadata.slurm_array_task_id) == ("4711", "3")


# ==================================================================================================
def collect_environment(project: Project, monkeypatch: pytest.MonkeyPatch) -> Environment:
    monkeypatch.setattr("pystuds.provenance.importlib_metadata.distributions", lambda: [])
    return Environment.collect_from_current_process(project)


# --------------------------------------------------------------------------------------------------
def test_archive_environment_copies_the_environment_files_under_their_relative_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "project" / "locks").mkdir(parents=True)
    (tmp_path / "project" / "locks" / "env.lock").write_bytes(b"lock")
    project = Project(tmp_path / "project", environment_files=(Path("locks/env.lock"),))
    environment = collect_environment(project, monkeypatch)

    archived = archive_environment(environment, project, tmp_path / "archive")

    assert archived == ["locks/env.lock"]
    assert (tmp_path / "archive" / "locks" / "env.lock").read_bytes() == b"lock"


# --------------------------------------------------------------------------------------------------
def test_archive_environment_without_changes_in_between_does_not_warn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "project").mkdir()
    (tmp_path / "project" / "pixi.lock").write_bytes(b"lock")
    project = Project(tmp_path / "project", environment_files=(Path("pixi.lock"),))
    environment = collect_environment(project, monkeypatch)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        archive_environment(environment, project, tmp_path / "archive")


# --------------------------------------------------------------------------------------------------
def test_archive_environment_warns_if_an_environment_file_changed_since_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "project").mkdir()
    (tmp_path / "project" / "pixi.lock").write_bytes(b"lock")
    project = Project(tmp_path / "project", environment_files=(Path("pixi.lock"),))
    environment = collect_environment(project, monkeypatch)
    (tmp_path / "project" / "pixi.lock").write_bytes(b"changed lock")

    with pytest.warns(UserWarning, match=r"pixi\.lock does not match"):
        archive_environment(environment, project, tmp_path / "archive")


# --------------------------------------------------------------------------------------------------
def test_archive_environment_warns_if_an_environment_file_disappeared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "project").mkdir()
    (tmp_path / "project" / "pixi.lock").write_bytes(b"lock")
    project = Project(tmp_path / "project", environment_files=(Path("pixi.lock"),))
    environment = collect_environment(project, monkeypatch)
    (tmp_path / "project" / "pixi.lock").unlink()

    with pytest.warns(UserWarning, match="does not match"):
        archive_environment(environment, project, tmp_path / "archive")


# --------------------------------------------------------------------------------------------------
def test_archive_environment_leaves_existing_files_and_lists_all_files_sorted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "project").mkdir()
    (tmp_path / "project" / "b.lock").write_bytes(b"b")
    (tmp_path / "project" / "a.lock").write_bytes(b"a")
    (tmp_path / "archive").mkdir()
    (tmp_path / "archive" / "earlier.txt").write_text("earlier")
    project = Project(tmp_path / "project", environment_files=(Path("b.lock"), Path("a.lock")))
    environment = collect_environment(project, monkeypatch)

    archived = archive_environment(environment, project, tmp_path / "archive")

    assert archived == ["a.lock", "b.lock", "earlier.txt"]


# --------------------------------------------------------------------------------------------------
def test_archive_environment_writes_no_patch_outside_a_git_repository(
    project: Project, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment = collect_environment(project, monkeypatch)

    archived = archive_environment(environment, project, tmp_path / "archive")

    assert PATCH_FILE_NAME not in archived
