"""Project identity and store layout."""

from __future__ import annotations

from plugins.memagent.workspace import (
    find_project_root,
    project_key,
    safe_name,
    session_task_path,
    sessions_dir,
)


def test_find_project_root_walks_up_to_the_marker(tmp_path) -> None:
    root = tmp_path / "repo"
    nested = root / "src" / "pkg"
    nested.mkdir(parents=True)
    (root / ".git").mkdir()

    assert find_project_root(nested) == root.resolve()


def test_find_project_root_falls_back_to_the_start_dir(tmp_path) -> None:
    loose = tmp_path / "loose"
    loose.mkdir()

    assert find_project_root(loose) == loose.resolve()


def test_project_key_is_stable_from_any_subdirectory(tmp_path) -> None:
    root = tmp_path / "repo"
    nested = root / "a" / "b"
    nested.mkdir(parents=True)
    (root / "pyproject.toml").write_text("", encoding="utf-8")

    assert project_key(find_project_root(nested)) == project_key(root)


def test_project_key_carries_the_directory_name(tmp_path) -> None:
    root = tmp_path / "my-service"
    root.mkdir()

    key = project_key(root)

    assert key.startswith("my-service-")
    assert len(key.split("-")[-1]) == 10


def test_safe_name_strips_path_separators() -> None:
    assert safe_name("../../etc/passwd") == "etc-passwd"
    assert safe_name("") == "session"
    assert safe_name("sess:1") == "sess-1"


def test_session_paths_live_under_the_project(tmp_path) -> None:
    path = session_task_path(tmp_path, "proj-123", "abc/def")

    assert path == sessions_dir(tmp_path, "proj-123") / "abc-def.json"
