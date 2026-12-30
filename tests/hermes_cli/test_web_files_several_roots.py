"""HERMES_DASHBOARD_FILES_ROOT may name several folders (#146744).

A repository outside the one locked folder showed its changed files in the Review pane but no
diffs. Naming its folder next to the first one makes every file and review route serve it, while
anything outside all of the named folders stays refused.
"""

import os
import subprocess
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from hermes_cli import web_server
from hermes_cli.web_routers import files as file_routes


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(web_server.app.state, "auth_required", False, raising=False)
    monkeypatch.setattr(file_routes, "_fs_backend", lambda profile=None: None)
    monkeypatch.setattr(file_routes, "load_config", lambda: {"terminal": {"backend": "local"}})
    with TestClient(web_server.app) as client:
        client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
        yield client


@pytest.fixture
def roots(monkeypatch, tmp_path):
    """Two locked folders and a third one that is not named."""
    first, second, outside = (tmp_path / name for name in ("first", "second", "outside"))
    for folder in (first, second, outside):
        folder.mkdir()
    monkeypatch.setenv("HERMES_DASHBOARD_FILES_ROOT", f"{first}{os.pathsep}{second}")
    return first, second, outside


def _changed_repo(repo: Path) -> Path:
    repo.mkdir()

    def git(*args):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    (repo / "a.txt").write_text("old\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-qm", "initial")
    (repo / "a.txt").write_text("CHANGED_LINE\n", encoding="utf-8")
    return repo


def test_review_reads_serve_a_repository_in_the_second_folder_only(client, roots):
    _first, second, outside = roots
    served, refused = _changed_repo(second / "repo"), _changed_repo(outside / "repo")

    diff = client.get("/api/git/review/diff", params={"path": str(served), "file": "a.txt"})
    assert diff.status_code == 200
    assert "CHANGED_LINE" in diff.json()["diff"]
    context = client.get("/api/git/review/commit-context", params={"path": str(served)})
    assert context.status_code == 200
    assert "CHANGED_LINE" in context.json()["diff"]
    assert client.get("/api/fs/read-text", params={"path": str(served / "a.txt")}).status_code == 200

    assert client.get("/api/git/review/diff", params={"path": str(refused), "file": "a.txt"}).status_code == 403
    assert client.get("/api/git/review/commit-context", params={"path": str(refused)}).status_code == 403
    assert client.get("/api/fs/read-text", params={"path": str(refused / "a.txt")}).status_code == 403


def test_files_page_routes_work_in_every_named_folder(client, roots):
    first, second, outside = roots
    (second / "note.txt").write_text("second", encoding="utf-8")

    listing = client.get("/api/files", params={"path": str(second)})
    assert listing.status_code == 200
    body = listing.json()
    assert [entry["name"] for entry in body["entries"]] == ["note.txt"]
    assert body["parent"] is None  # a named folder is a top: there is no way up from it
    assert body["locked_root"] == str(first)

    saved = client.post("/api/fs/write-text", json={"path": str(second / "new.txt"), "content": "x"})
    assert saved.status_code == 200
    assert (second / "new.txt").read_text(encoding="utf-8") == "x"
    assert client.post("/api/files/mkdir", json={"path": str(second / "sub")}).status_code == 200

    # A relative path still means the first folder.
    assert client.post("/api/files/mkdir", json={"path": "relative"}).status_code == 200
    assert (first / "relative").is_dir() and not (second / "relative").exists()

    assert client.get("/api/files", params={"path": str(outside)}).status_code == 403
    assert client.post("/api/files/mkdir", json={"path": str(outside / "sub")}).status_code == 403
    assert not (outside / "sub").exists()


def test_a_named_folder_itself_is_neither_deleted_nor_renamed(client, roots):
    _first, second, _outside = roots
    (second / "keep.txt").write_text("keep", encoding="utf-8")

    deleted = client.request("DELETE", "/api/files", json={"path": str(second), "recursive": True})
    assert deleted.status_code == 400
    renamed = client.post("/api/fs/rename", json={"path": str(second), "name": "moved"})
    assert renamed.status_code == 400
    assert (second / "keep.txt").is_file()


def test_rename_works_inside_the_second_folder_and_not_outside(client, roots):
    _first, second, outside = roots
    (second / "old.txt").write_text("a", encoding="utf-8")
    (outside / "old.txt").write_text("a", encoding="utf-8")

    assert client.post("/api/fs/rename", json={"path": str(second / "old.txt"), "name": "new.txt"}).status_code == 200
    assert (second / "new.txt").is_file()
    assert client.post("/api/fs/rename", json={"path": str(outside / "old.txt"), "name": "new.txt"}).status_code == 403
    assert (outside / "old.txt").is_file()


@pytest.mark.parametrize("inner_first", [False, True])
def test_a_folder_that_holds_a_named_folder_is_neither_deleted_nor_renamed(client, monkeypatch, tmp_path, inner_first):
    outer = tmp_path / "outer"
    inner = outer / "holder" / "inner"
    inner.mkdir(parents=True)
    (inner / "work.txt").write_text("work", encoding="utf-8")
    named = (inner, outer) if inner_first else (outer, inner)
    monkeypatch.setenv("HERMES_DASHBOARD_FILES_ROOT", os.pathsep.join(map(str, named)))

    assert client.post("/api/fs/rename", json={"path": str(outer / "holder"), "name": "moved"}).status_code == 400
    deleted = client.request("DELETE", "/api/files", json={"path": str(outer / "holder"), "recursive": True})
    assert deleted.status_code == 400
    assert (inner / "work.txt").is_file()
    # The inner folder is served by the outer one too, so the way up from it stays.
    assert client.get("/api/files", params={"path": str(inner)}).json()["parent"] == str(inner.parent)


@pytest.mark.platforms("posix")
def test_links_may_cross_between_named_folders_but_not_leave_them(client, roots):
    first, second, outside = roots
    (second / "real.txt").write_text("second", encoding="utf-8")
    (outside / "real.txt").write_text("outside", encoding="utf-8")
    (first / "to-second.txt").symlink_to(second / "real.txt")
    (first / "to-outside.txt").symlink_to(outside / "real.txt")
    (first / "dangling.txt").symlink_to(outside / "missing.txt")
    (second / "dangling.txt").symlink_to(outside / "missing.txt")

    (second / "to-first.txt").symlink_to(first / "to-second.txt")

    names = {entry["name"] for entry in client.get("/api/files", params={"path": str(first)}).json()["entries"]}
    assert "to-second.txt" in names
    assert "to-outside.txt" not in names
    listed = {entry["name"]: entry for entry in client.get("/api/files", params={"path": str(second)}).json()["entries"]}
    assert listed["dangling.txt"].get("broken_link") is True

    through = client.post(
        "/api/files/upload", json={"path": str(first / "to-second.txt"), "data_url": "data:text/plain;base64,eA=="},
    )
    assert through.status_code == 200
    assert (second / "real.txt").read_text(encoding="utf-8") == "x"
    relinked = client.post("/api/fs/rename", json={"path": str(second / "to-first.txt"), "name": "renamed.txt"})
    assert relinked.status_code == 200

    for folder in (first, second):
        upload = client.post(
            "/api/files/upload", json={"path": str(folder / "dangling.txt"), "data_url": "data:text/plain;base64,eA=="},
        )
        assert upload.status_code == 403
    assert not (outside / "missing.txt").exists()
    moved = client.post("/api/fs/rename", json={"path": str(first / "to-outside.txt"), "name": "renamed.txt"})
    assert moved.status_code == 403


def test_a_missing_named_folder_is_created(client, monkeypatch, tmp_path):
    first, later = tmp_path / "first", tmp_path / "made" / "later"
    first.mkdir()
    monkeypatch.setenv("HERMES_DASHBOARD_FILES_ROOT", f"{first}{os.pathsep}{later}")

    assert client.get("/api/files").status_code == 200
    assert later.is_dir()
    assert client.get("/api/files", params={"path": str(later)}).status_code == 200


@pytest.mark.parametrize("value", ["{sep}", "{sep}{sep}", " {sep} "])
def test_a_value_of_separators_only_does_not_unlock_the_files(client, monkeypatch, tmp_path, value):
    monkeypatch.chdir(tmp_path)  # such a value names a folder relative to the working directory
    monkeypatch.setenv("HERMES_DASHBOARD_FILES_ROOT", value.format(sep=os.pathsep))
    victim = tmp_path / "plain.txt"
    victim.write_text("plain", encoding="utf-8")

    assert client.get("/api/fs/read-text", params={"path": str(victim)}).status_code == 403
    assert client.get("/api/files", params={"path": str(tmp_path)}).status_code == 403


def test_empty_entries_around_a_folder_are_ignored(client, monkeypatch, tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setenv("HERMES_DASHBOARD_FILES_ROOT", f"{os.pathsep}{root}{os.pathsep}")

    assert client.get("/api/files").json()["locked_root"] == str(root)
    assert client.get("/api/files", params={"path": str(tmp_path)}).status_code == 403


@pytest.mark.platforms("posix")  # ``:`` is not allowed in a Windows folder name
@pytest.mark.parametrize("name, exists", [("acme:prod", True), ("acme:staging", False)])
def test_a_folder_name_with_the_separator_does_not_open_another_folder(client, monkeypatch, tmp_path, name, exists):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    sibling = tmp_path / "acme"
    sibling.mkdir()
    (sibling / "secret.txt").write_text("secret", encoding="utf-8")
    named = tmp_path / name
    if exists:
        named.mkdir()
    monkeypatch.setenv("HERMES_DASHBOARD_FILES_ROOT", str(named))

    assert client.get("/api/fs/read-text", params={"path": str(sibling / "secret.txt")}).status_code == 403
    assert client.get("/api/files").json()["locked_root"] == str(named)
    assert client.get("/api/files", params={"path": str(sibling)}).status_code == 403
    assert client.post(
        "/api/fs/rename", json={"path": str(sibling / "secret.txt"), "name": "moved.txt"}).status_code == 403
    assert named.is_dir() and not list(cwd.iterdir())


@pytest.mark.platforms("posix")
def test_an_existing_folder_wins_over_two_absolute_parts(client, monkeypatch, tmp_path):
    sibling = tmp_path / "host"
    sibling.mkdir()
    (sibling / "secret.txt").write_text("secret", encoding="utf-8")
    named = Path(f"{sibling}:{tmp_path}/export")
    named.mkdir(parents=True)
    monkeypatch.setenv("HERMES_DASHBOARD_FILES_ROOT", str(named))

    assert client.get("/api/files").json()["locked_root"] == str(named)
    assert client.get("/api/fs/read-text", params={"path": str(sibling / "secret.txt")}).status_code == 403


@pytest.mark.platforms("posix")  # expanduser() of an unknown user does not fail on Windows
def test_a_further_folder_that_cannot_be_resolved_opens_nothing_and_blocks_nothing(client, monkeypatch, tmp_path):
    first, outside = tmp_path / "first", tmp_path / "outside"
    for folder in (first, outside):
        folder.mkdir()
        (folder / "note.txt").write_text("note", encoding="utf-8")
    repo = _changed_repo(first / "repo")
    monkeypatch.setattr(web_server.app.state, "ui_surface", "webapp", raising=False)  # tickets are the Webapp's
    monkeypatch.setenv("HERMES_DASHBOARD_FILES_ROOT", f"{first}{os.pathsep}~no-such-user-here/x")

    def statuses(folder):
        path = {"path": str(folder / "note.txt")}
        return {
            "read": client.get("/api/fs/read-text", params=path).status_code,
            "list": client.get("/api/fs/list", params={"path": str(folder)}).status_code,
            "download": client.get("/api/fs/download", params=path).status_code,
            "save": client.post("/api/fs/write-text", json={**path, "content": "x"}).status_code,
            "ticket": client.post("/api/files/ticket", json={**path, "route": "stream"}).status_code,
        }

    assert set(statuses(first).values()) == {200}, statuses(first)
    assert set(statuses(outside).values()) == {403}, statuses(outside)
    diff = client.get("/api/git/review/diff", params={"path": str(repo), "file": "a.txt"})
    assert diff.status_code == 200 and "CHANGED_LINE" in diff.json()["diff"]
