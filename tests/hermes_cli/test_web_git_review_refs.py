"""Review-pane revisions from the query string reach git only as revisions.

``base`` / ``ref`` on the review routes (and ``base`` on worktree add) are refused with a 400
when they start with ``-``, so git never reads them as options (``--output=<file>`` would make
``git diff`` truncate that file). On a cookie-gated dashboard the browser-marked requests other
pages make to these GET routes are refused like writes; same-origin pages, the user's own
navigation and clients without Fetch Metadata are served as before.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import plugins.dashboard_auth.basic as basic_plugin
from hermes_cli import web_server
from hermes_cli.dashboard_auth import clear_providers, register_provider
from hermes_cli.dashboard_auth.routes import _reset_password_rate_limit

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
    assert client.get("/api/git/review/rev-parse", params={"path": str(repo)}).json() == {"sha": head}
    assert client.get("/api/git/review/rev-parse", params={"path": str(repo), "ref": "HEAD"}).json() == {"sha": head}


def test_branch_scope_lists_and_diffs_commits_ahead_of_main(client, repo):
    _git(repo, "checkout", "-q", "-B", "main")
    _git(repo, "checkout", "-q", "-b", "feature")
    (repo / "b.txt").write_text("feature line\n", encoding="utf-8")
    _git(repo, "add", "b.txt")
    _git(repo, "commit", "-qm", "feature")
    params = {"path": str(repo), "scope": "branch"}
    listed = client.get("/api/git/review/list", params=params).json()
    assert [f["path"] for f in listed["files"]] == ["b.txt"]
    diff = client.get("/api/git/review/diff", params={**params, "file": "b.txt"}).json()["diff"]
    assert "+feature line" in diff


@pytest.mark.parametrize("base", ["a.txt", ":/"], ids=["tracked-file", "root-pathspec"])
def test_list_base_is_never_read_as_a_path(client, repo, base):
    resp = client.get("/api/git/review/list", params={"path": str(repo), "scope": "lastTurn", "base": base})
    assert resp.status_code == 200, resp.text
    assert resp.json()["files"] == []


def test_worktree_add_refusal_leaves_a_plain_folder_untouched(client, tmp_path):
    folder = tmp_path / "plain"
    folder.mkdir()
    resp = client.post("/api/git/worktree/add", json={"path": str(folder), "name": "x", "base": "-"})
    assert resp.status_code == 400, resp.text
    assert "Invalid revision" in resp.json()["detail"]
    assert list(folder.iterdir()) == []


def test_worktree_add_refuses_option_shaped_base(client, repo):
    resp = client.post("/api/git/worktree/add", json={"path": str(repo), "name": "x", "base": "--lock"})
    assert resp.status_code == 400, resp.text
    assert "Invalid revision" in resp.json()["detail"]
    assert not (repo / ".worktrees").exists()
    assert "hermes/x" not in _git(repo, "branch", "--list")


@pytest.fixture(params=["dashboard", "webapp"])
def password_gate(request, monkeypatch):
    """An all-interfaces listener gated by the bundled username/password provider."""
    monkeypatch.delenv("HERMES_DASHBOARD_PUBLIC_URL", raising=False)
    for key, value in (("bound_host", "0.0.0.0"), ("bound_port", 9119), ("auth_required", True),
                       ("trusted_public_hosts", frozenset())):
        monkeypatch.setattr(web_server.app.state, key, value, raising=False)
    for key in ("ui_surface", "listener_public_url", "webapp_home"):
        if hasattr(web_server.app.state, key):
            monkeypatch.delattr(web_server.app.state, key)
    if request.param == "webapp":
        monkeypatch.setattr(web_server.app.state, "ui_surface", "webapp", raising=False)
        monkeypatch.setattr(web_server.app.state, "listener_public_url", "", raising=False)
    clear_providers()
    register_provider(basic_plugin.BasicAuthProvider(
        username="admin", password_hash=basic_plugin.hash_password("hunter2"), secret=b"s" * 32))
    _reset_password_rate_limit()
    yield
    clear_providers()


def _signed_in() -> TestClient:
    client = TestClient(web_server.app, base_url="https://agent.example.com")
    login = client.post("/auth/password-login",
                        json={"provider": "basic", "username": "admin", "password": "hunter2"})
    assert login.status_code == 200, login.text
    return client


@pytest.mark.parametrize("site", ["cross-site", "same-site"])
def test_cookie_review_reads_from_another_page_are_refused(password_gate, repo, marker, site):
    client = _signed_in()
    target = ("/api/git/review/resolve-target", {"path": str(repo), "ref": "HEAD"})
    head = _git(repo, "rev-parse", "HEAD")
    # Names the private snapshot store's path on this machine: another page never learns it.
    access = ("/api/git/review/range-access", {"path": str(repo), "range": f"{head}..{head}"})
    for route, params in [*_option_requests(repo, marker), target, access]:
        resp = client.get(route, params=params, headers={"Sec-Fetch-Site": site, "Sec-Fetch-Mode": "navigate"})
        assert resp.status_code == 403, (route, resp.text)
    assert marker.read_text(encoding="utf-8") == MARKER


@pytest.mark.parametrize("headers", [
    pytest.param({"Sec-Fetch-Site": "same-origin", "Sec-Fetch-Mode": "cors"}, id="own-page"),
    pytest.param({"Sec-Fetch-Site": "none", "Sec-Fetch-Mode": "navigate"}, id="typed-url"),
    pytest.param({}, id="no-fetch-metadata"),
])
def test_cookie_review_reads_from_own_page_are_served(password_gate, repo, headers):
    client = _signed_in()
    head = _git(repo, "rev-parse", "HEAD")
    resolved = client.get("/api/git/review/resolve-target", params={"path": str(repo), "ref": "HEAD"}, headers=headers)
    assert resolved.status_code == 200, resolved.text
    resp = client.get("/api/git/review/list", params={"path": str(repo), "scope": "lastTurn", "base": head},
                      headers=headers)
    assert resp.status_code == 200, resp.text
    assert [f["path"] for f in resp.json()["files"]] == ["a.txt"]
    access = client.get("/api/git/review/range-access", params={"path": str(repo), "range": f"{head}..{head}"},
                        headers=headers)
    assert access.json() == {"base": head, "head": head, "objects": None}, access.text


def test_other_cookie_reads_from_another_page_keep_main_rule(password_gate, repo):
    client = _signed_in()
    resp = client.get("/api/git/status", params={"path": str(repo)}, headers={"Sec-Fetch-Site": "cross-site"})
    assert resp.status_code == 200, resp.text
