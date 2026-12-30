"""Behavior contracts for ``GET /api/fs/stat`` (HADESK-152): lightweight change
detection for browser-hosted file previews without transferring file bytes,
preserving every managed-root, sensitive-path, profile, session-sandbox, and
SSH-workspace boundary enforced by ``/api/fs/read-text`` and ``read-data-url``."""

import os
from pathlib import Path

import pytest
from fastapi import HTTPException

from hermes_cli import web_server
from hermes_cli.web_routers import files as file_routes

pytest.importorskip("starlette.testclient")
from starlette.testclient import TestClient


@pytest.fixture
def client():
    previous = getattr(web_server.app.state, "auth_required", None)
    web_server.app.state.auth_required = False
    test_client = TestClient(web_server.app)
    test_client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    try:
        yield test_client
    finally:
        test_client.close()
        if previous is None:
            if hasattr(web_server.app.state, "auth_required"):
                delattr(web_server.app.state, "auth_required")
        else:
            web_server.app.state.auth_required = previous


def test_fs_stat_detects_edits_same_size_rewrites_and_atomic_swaps(client, tmp_path):
    target = tmp_path / "report.html"
    target.write_text("<h1>v1</h1>", encoding="utf-8")

    first = client.get("/api/fs/stat", params={"path": str(target)})
    assert first.status_code == 200
    assert first.headers["cache-control"] == "no-store"
    body1 = first.json()
    assert body1["path"] == str(target.resolve())
    assert body1["size"] == len("<h1>v1</h1>")
    assert isinstance(body1["stamp"], str) and body1["stamp"]
    assert isinstance(body1["mtimeMs"], (int, float))

    # Unchanged file keeps an identical stamp.
    unchanged = client.get("/api/fs/stat", params={"path": target.as_uri()})
    assert unchanged.status_code == 200
    assert unchanged.json()["stamp"] == body1["stamp"]

    # Same-size rewrite with bumped mtime produces a new stamp.
    target.write_text("<h1>v2</h1>", encoding="utf-8")
    st = target.stat()
    os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    rewritten = client.get("/api/fs/stat", params={"path": str(target)})
    assert rewritten.status_code == 200
    assert rewritten.json()["stamp"] != body1["stamp"]

    # Atomic replace (new inode, same size and mtime) also produces a new stamp.
    replacement = tmp_path / ".report.html.tmp"
    replacement.write_text("<h1>v3</h1>", encoding="utf-8")
    os.utime(replacement, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    os.replace(replacement, target)
    swapped = client.get("/api/fs/stat", params={"path": str(target)})
    assert swapped.status_code == 200
    assert swapped.json()["stamp"] != rewritten.json()["stamp"]


def test_fs_stat_enforces_missing_directory_sensitive_and_locked_root_guards(client, tmp_path, monkeypatch):
    missing = client.get("/api/fs/stat", params={"path": str(tmp_path / "gone.html")})
    assert missing.status_code == 404
    assert missing.json()["detail"] == "File not found"

    directory = client.get("/api/fs/stat", params={"path": str(tmp_path)})
    assert directory.status_code == 400

    env_file = tmp_path / ".env"
    env_file.write_text("SECRET=1\n", encoding="utf-8")
    assert client.get("/api/fs/stat", params={"path": str(env_file)}).status_code == 403

    link = tmp_path / "preview.txt"
    link.symlink_to(env_file)
    assert client.get("/api/fs/stat", params={"path": str(link)}).status_code == 403

    root = tmp_path / "managed"
    root.mkdir()
    inside = root / "ok.md"
    inside.write_text("# hi", encoding="utf-8")
    outside = tmp_path / "outside.md"
    outside.write_text("# secret", encoding="utf-8")
    monkeypatch.setenv("HERMES_DASHBOARD_FILES_ROOT", str(root))

    assert client.get("/api/fs/stat", params={"path": str(inside)}).status_code == 200
    assert client.get("/api/fs/stat", params={"path": str(outside)}).status_code == 403


def test_fs_stat_requires_authentication(tmp_path):
    target = tmp_path / "note.md"
    target.write_text("hello", encoding="utf-8")
    previous = getattr(web_server.app.state, "auth_required", None)
    web_server.app.state.auth_required = False
    unauthed = TestClient(web_server.app)
    try:
        response = unauthed.get("/api/fs/stat", params={"path": str(target)})
        assert response.status_code == 401
    finally:
        unauthed.close()
        if previous is None:
            if hasattr(web_server.app.state, "auth_required"):
                delattr(web_server.app.state, "auth_required")
        else:
            web_server.app.state.auth_required = previous


def test_fs_stat_validates_session_ownership_and_translates_docker_workspace(client, tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    sandbox = tmp_path / "sandboxes"
    shared = sandbox / "docker" / "default" / "workspace"
    shared.mkdir(parents=True)
    report = shared / "report.html"
    report.write_text("<p>sandbox</p>", encoding="utf-8")

    monkeypatch.setenv("TERMINAL_SANDBOX_DIR", str(sandbox))
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", "true")
    monkeypatch.delenv("TERMINAL_DOCKER_VOLUMES", raising=False)
    monkeypatch.delenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", raising=False)

    async def detail(session_id, profile=None, request=None):
        if session_id == "sess-1" and (profile or "default") == "default":
            return {"cwd": str(project), "id": session_id}
        raise HTTPException(status_code=404, detail="Session not found")

    monkeypatch.setattr("hermes_cli.web_routers.sessions.session_detail_row", detail)

    owned = client.get("/api/fs/stat", params={"path": "/workspace/report.html", "session_id": "sess-1"})
    assert owned.status_code == 200
    assert owned.json()["path"] == str(report.resolve())

    foreign = client.get("/api/fs/stat", params={"path": "/workspace/report.html", "session_id": "sess-other"})
    assert foreign.status_code == 404
    assert foreign.json()["detail"] == "Session not found"


def test_fs_stat_routes_to_ssh_workspace_and_blocks_sensitive_paths(client, monkeypatch):
    calls: list[str] = []

    class FakeSshFs:
        def normalize(self, path: str) -> str:
            return str(Path(path))

        def stat_file(self, path: str) -> tuple[str, int, str]:
            calls.append(path)
            if path.endswith("secret-link.txt"):
                return "/home/dev/.ssh/id_ed25519", 64, "64 10 1700000000 1700000000"
            return "/srv/app/report.html", 42, "42 99 1700000001 1700000001"

    monkeypatch.setattr(file_routes, "_remote_fs_backend", lambda path, profile=None: FakeSshFs())

    ok = client.get("/api/fs/stat", params={"path": "/srv/app/report.html", "profile": "remote-dev"})
    assert ok.status_code == 200
    assert ok.headers["cache-control"] == "no-store"
    assert ok.json()["path"] == "/srv/app/report.html"
    assert ok.json()["size"] == 42
    assert isinstance(ok.json()["stamp"], str) and ok.json()["stamp"]
    assert calls == ["/srv/app/report.html"]

    denied = client.get("/api/fs/stat", params={"path": "/srv/app/secret-link.txt", "profile": "remote-dev"})
    assert denied.status_code == 403


def test_fs_stat_and_read_data_url_compute_validator_off_event_loop(client, tmp_path, monkeypatch):
    """Change-time lookup performs file I/O on Windows and must run in a worker thread, never on the event loop."""
    import asyncio

    target = tmp_path / "preview.html"
    target.write_text("<h1>ok</h1>", encoding="utf-8")
    real_change_time = file_routes._fs_change_time_ns
    called_on_loop: list[bool] = []

    def spy_change_time(path: Path, st: os.stat_result) -> int:
        try:
            asyncio.get_running_loop()
            called_on_loop.append(True)
        except RuntimeError:
            called_on_loop.append(False)
        return real_change_time(path, st)

    monkeypatch.setattr(file_routes, "_fs_change_time_ns", spy_change_time)

    assert client.get("/api/fs/stat", params={"path": str(target)}).status_code == 200
    assert client.get("/api/fs/read-data-url", params={"path": str(target)}).status_code == 200
    assert called_on_loop == [False, False]
