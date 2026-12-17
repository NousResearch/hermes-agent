"""Backup, restore and transfer copy config.yaml; a Remote Config agent has none (a Hermes Cloud
agent). The dashboard API says so on ``/api/status`` (``config_file_tooling``) and refuses those
routes up front with a 409, instead of spawning a command that dies mid-run with the same message.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette import requests as starlette_requests
from starlette.testclient import TestClient

from plugins.config_backends import remote as remote_pkg
from plugins.config_backends.remote import backend as backend_mod
from plugins.config_backends.remote import credentials as cred_mod

from .stub_plane import StubPlane, remote_env


@pytest.fixture
def plane(tmp_path, monkeypatch):
    home = Path(tmp_path) / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    with StubPlane() as p:
        for k, v in remote_env(p).items():
            monkeypatch.setenv(k, v)
        monkeypatch.setattr(backend_mod, "BOOT_RETRY_DELAYS", (0.0, 0.0))
        remote_pkg._reset_for_tests()
        cred_mod._IDP_CACHE.clear()
        p.home = home
        yield p
        remote_pkg._reset_for_tests()
        cred_mod._IDP_CACHE.clear()


@pytest.fixture
def client(monkeypatch):
    from hermes_cli import web_server
    from hermes_cli.web_routers import import_ops, ops
    from hermes_cli.web_server_gateway import _split_profile_selector

    spawned: list[list[str]] = []

    def _spawn(args, *_a, **_kw):
        spawned.append(list(args))
        return {"ok": True, "name": "backup"}

    monkeypatch.setattr(ops, "_spawn_action", _spawn)
    monkeypatch.setattr(import_ops, "_spawn_hermes_action",
                        lambda args, *_a, **_kw: _spawn(_split_profile_selector(args)[1]) and SimpleNamespace(pid=1))
    monkeypatch.setattr(web_server.app.state, "auth_required", False, raising=False)
    http = TestClient(web_server.app, base_url="http://127.0.0.1:8080")
    http.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    return SimpleNamespace(get=http.get, post=http.post, spawned=spawned, app=web_server.app)


def test_remote_config_agent_advertises_no_config_file_and_refuses_backup(plane, client):
    assert client.get("/api/status").json()["config_file_tooling"] is False

    backup = client.post("/api/ops/backup", json={})
    assert backup.status_code == 409
    assert "config.yaml" in backup.json()["detail"]

    # A transfer's upload is refused before its first chunk, not after many GB at the restore.
    chunk = client.post("/api/ops/transfer/chunk", json={"offset": 0, "data": ""})
    assert chunk.status_code == 409
    assert client.spawned == []


def test_file_backend_keeps_backup(tmp_path, monkeypatch, client):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert client.get("/api/status").json()["config_file_tooling"] is True

    assert client.post("/api/ops/backup", json={}).status_code == 200
    assert client.spawned and client.spawned[0][0] == "backup"


def test_refused_restore_upload_is_never_parsed(plane, client, monkeypatch):
    """The 409 comes before the multipart body is parsed: a refused archive is never spooled to a
    temp file (FastAPI parses File()/Form() params before the handler would refuse)."""
    parsers: list[object] = []
    real_parser = starlette_requests.MultiPartParser

    def _spy(*args, **kwargs):
        parsers.append(args)
        return real_parser(*args, **kwargs)

    monkeypatch.setattr(starlette_requests, "MultiPartParser", _spy)
    upload = client.post("/api/ops/import-upload",
                         files={"file": ("backup.zip", b"\0" * (2 * 1024 * 1024), "application/zip")})

    assert upload.status_code == 409
    assert "config.yaml" in upload.json()["detail"]
    assert parsers == []
    assert client.spawned == []


def test_file_backend_keeps_restore_upload(tmp_path, monkeypatch, client):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("manifest.json", "{}")

    upload = client.post("/api/ops/import-upload", data={"force": "true"},
                         files={"file": ("backup.zip", archive.getvalue(), "application/zip")})
    assert upload.status_code == 200, upload.text
    assert client.spawned[0][:2] == ["import", upload.json()["archive"]] and "--force" in client.spawned[0]

    assert client.post("/api/ops/import-upload", data={"force": "true"}).status_code == 422


def test_config_backend_shape_is_for_signed_in_callers_only(plane, client):
    """``/api/status`` is public; which config backend an agent runs is deployment detail, so an
    unauthenticated probe does not learn it (Desktop and the dashboard always ask signed in)."""
    anonymous = TestClient(client.app, base_url="http://127.0.0.1:8080").get("/api/status")
    assert anonymous.status_code == 200
    assert "config_file_tooling" not in anonymous.json()
    assert client.get("/api/status").json()["config_file_tooling"] is False
