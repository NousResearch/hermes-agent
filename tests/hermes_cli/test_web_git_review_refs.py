"""Review-pane revisions from the query string reach git only as revisions.

``base`` / ``ref`` on the review routes (and ``base`` on worktree add) are refused with a 400
when they start with ``-``, so git never reads them as options (``--output=<file>`` would make
``git diff`` truncate that file).
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hermes_cli import web_server

MARKER = "MARKER-CONTENT\n"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "t@example.com")
    _git(root, "config", "user.name", "Test")
    (root / "a.txt").write_text("one\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "init")
    (root / "a.txt").write_text("one\nthree\n", encoding="utf-8")
    return root


@pytest.fixture
def marker(tmp_path):
    path = tmp_path / "marker.txt"
    path.write_text(MARKER, encoding="utf-8")
    return path


@pytest.fixture
def client():
    previous = getattr(web_server.app.state, "auth_required", None)
    web_server.app.state.auth_required = False
    test_client = TestClient(web_server.app)
    test_client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    try:
        yield test_client
    finally:
        if previous is None:
            if hasattr(web_server.app.state, "auth_required"):
                delattr(web_server.app.state, "auth_required")
        else:
            web_server.app.state.auth_required = previous


def _option_requests(repo: Path, marker: Path) -> list[tuple[str, dict]]:
    option = f"--output={marker}"
    return [
        ("/api/git/review/list", {"path": str(repo), "scope": "lastTurn", "base": option}),
        ("/api/git/review/diff", {"path": str(repo), "file": "a.txt", "scope": "lastTurn", "base": option}),
        ("/api/git/review/rev-parse", {"path": str(repo), "ref": option}),
    ]


@pytest.mark.parametrize("index", [0, 1, 2], ids=["list", "diff", "rev-parse"])
def test_option_shaped_revision_is_refused_and_writes_nothing(client, repo, marker, index):
    route, params = _option_requests(repo, marker)[index]
    resp = client.get(route, params=params)
    assert marker.read_text(encoding="utf-8") == MARKER
    assert resp.status_code == 400, resp.text
    assert "Invalid revision" in resp.json()["detail"]


def test_ordinary_revisions_still_review(client, repo):
    head = _git(repo, "rev-parse", "HEAD")
    params = {"path": str(repo), "scope": "lastTurn", "base": head}
    listed = client.get("/api/git/review/list", params=params).json()
    assert [f["path"] for f in listed["files"]] == ["a.txt"] and listed["base"] == head
    diff = client.get("/api/git/review/diff", params={**params, "file": "a.txt"}).json()["diff"]
    assert "+three" in diff
    branch = client.get("/api/git/review/diff", params={"path": str(repo), "file": "a.txt", "scope": "branch"})
    assert branch.status_code == 200
    assert client.get("/api/git/review/rev-parse", params={"path": str(repo)}).json() == {"sha": head}
    assert client.get("/api/git/review/rev-parse", params={"path": str(repo), "ref": "HEAD"}).json() == {"sha": head}


def test_worktree_add_refuses_option_shaped_base(client, repo):
    resp = client.post("/api/git/worktree/add", json={"path": str(repo), "name": "x", "base": "--lock"})
    assert resp.status_code == 400, resp.text
    assert "Invalid revision" in resp.json()["detail"]
    assert not (repo / ".worktrees").exists()
    assert "hermes/x" not in _git(repo, "branch", "--list")
