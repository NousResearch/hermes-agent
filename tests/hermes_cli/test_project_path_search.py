"""Sidebar search finds files by a project-qualified path (``Project A/Notes.md``).

The project's folders are the only roots it reads, one directory per typed segment (no index of the
disk), and a folder taken off the project stops answering.
"""

import pytest
from starlette.testclient import TestClient

from hermes_cli import projects_db as pdb
from hermes_cli import web_server


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.delenv("HERMES_DASHBOARD_FILES_ROOT", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    previous = getattr(web_server.app.state, "auth_required", None)
    web_server.app.state.auth_required = False
    c = TestClient(web_server.app)
    c.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    try:
        yield c
    finally:
        c.close()
        if previous is None:
            delattr(web_server.app.state, "auth_required")
        else:
            web_server.app.state.auth_required = previous


def _tree(root, files):
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def _search(client, q):
    resp = client.get("/api/files/project-paths", params={"q": q})
    assert resp.status_code == 200, resp.text
    return resp.json()["results"]


def test_qualified_path_names_the_right_projects_file_and_folder_removal_drops_it(client, tmp_path):
    a = _tree(tmp_path / "work" / "alpha", {"Notes.md": "a", "docs/Notes.md": "a2", ".env": "SECRET=1"})
    b = _tree(tmp_path / "work" / "beta", {"Notes.md": "b"})
    with pdb.connect_closing() as conn:
        pa = pdb.create_project(conn, name="Project A", folders=[str(a)])
        pdb.create_project(conn, name="Project B", folders=[str(b)])

    hits = _search(client, "project a/notes")
    assert [(h["kind"], h["display"], h["path"], h["project_id"]) for h in hits] == [
        ("file", "Project A/Notes.md", str(a / "Notes.md"), pa)]

    nested = _search(client, "Project A/docs/No")
    assert [h["path"] for h in nested] == [str(a / "docs" / "Notes.md")]

    listing = [h["display"] for h in _search(client, "Project A/")]
    assert listing == ["Project A/docs", "Project A/Notes.md"]  # folders first; .env never listed
    assert _search(client, "Project A/.e") == []

    # Bare words name projects, never files.
    assert [(h["kind"], h["display"]) for h in _search(client, "project")] == [
        ("project", "Project A"), ("project", "Project B")]

    with pdb.connect_closing() as conn:
        pdb.remove_folder(conn, pa, str(a))
    assert _search(client, "Project A/Notes") == []
    assert [h["path"] for h in _search(client, "Project B/Notes")] == [str(b / "Notes.md")]


def test_every_listed_folder_browses_as_listed(client, tmp_path):
    """A folder answer typed back (`<display>/`) lists that same folder: same-name folders that differ
    only in case stay apart, and a linked folder keeps the name it was listed under."""
    root = _tree(tmp_path / "work" / "delta", {"Docs/upper.md": "u", "docs/lower.md": "l",
                                               "packages/guide/intro.md": "i"})
    if not {"Docs", "docs"} <= {p.name for p in root.iterdir()}:
        pytest.skip("case-insensitive filesystem")
    try:
        (root / "alias").symlink_to(root / "packages", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("filesystem does not allow symlinks")
    with pdb.connect_closing() as conn:
        pdb.create_project(conn, name="Delta", folders=[str(root)])

    folders = [h["display"] for h in _search(client, "Delta/") if h["kind"] == "directory"]
    assert {"Delta/Docs", "Delta/docs", "Delta/alias"} <= set(folders)
    browsed = {d: [h["display"] for h in _search(client, f"{d}/")] for d in folders}
    assert browsed["Delta/Docs"] == ["Delta/Docs/upper.md"]
    assert browsed["Delta/docs"] == ["Delta/docs/lower.md"]
    assert browsed["Delta/alias"] == ["Delta/alias/guide"]
    assert [h["display"] for h in _search(client, "Delta/alias/guide/")] == ["Delta/alias/guide/intro.md"]


def test_a_path_never_leaves_the_project_folder(client, tmp_path):
    root = _tree(tmp_path / "work" / "gamma", {"inside.md": "x"})
    _tree(tmp_path / "work", {"outside.md": "secret"})
    try:
        (root / "escape").symlink_to(tmp_path / "work", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("filesystem does not allow symlinks")
    with pdb.connect_closing() as conn:
        pid = pdb.create_project(conn, name="Gamma", folders=[str(root)])

    assert _search(client, "Gamma/../outside") == []
    assert _search(client, "Gamma/escape/outside") == []
    assert "Gamma/escape" not in [h["display"] for h in _search(client, "Gamma/")]

    with pdb.connect_closing() as conn:
        pdb.archive_project(conn, pid)
    assert _search(client, "Gamma/inside") == []
