"""The saved-gateways stores, the RoomLink grant secret, the shared Nous login, the Slack and Google Chat
OAuth files and iron-proxy's keys are refused by every surface that hands out files: file-tool read and
write, gateway chat delivery, outbound uploads and the dashboard's file routes.

Each path comes from the code that writes or loads it, so a store that moves without reaching the shared
list fails here.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from starlette.testclient import TestClient

from hermes_cli import web_server
from hermes_cli.web_routers import files as file_routes


@pytest.fixture
def home(tmp_path, monkeypatch):
    import agent.file_safety as fs
    from gateway.platforms import base

    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name in ("HERMES_WRITE_SAFE_ROOT", "HERMES_SHARED_AUTH_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(fs, "_hermes_home_path", lambda: home)
    monkeypatch.setattr(fs, "_hermes_root_path", lambda: home)
    monkeypatch.setattr(base, "_HERMES_HOME", home)
    monkeypatch.setattr(base, "_HERMES_ROOT", home)
    return home


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(web_server.app.state, "auth_required", False, raising=False)
    client = TestClient(web_server.app)
    client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    return client


def _hermes_written(home: Path) -> list[Path]:
    from agent.proxy_sources import iron_proxy
    from gateway import hosted_room_peer
    from hermes_cli import auth_nous, gateway_connections
    from plugins.platforms.google_chat import oauth

    hosted_room_peer.gateway_room_grant_secret(home)
    (room_secret,) = home.glob(".room*")
    return [
        gateway_connections.store_path(), gateway_connections.tokens_path(), room_secret,
        auth_nous._nous_shared_auth_dir() / auth_nous.NOUS_SHARED_STORE_FILENAME,
        oauth._client_secret_path(),
        *(path(email) for path in (oauth._token_path, oauth._pending_auth_path) for email in (None, "a@example.com")),
        iron_proxy._management_token_path(), iron_proxy._proxy_state_dir_ro() / "ca.key",
    ]


def _seed(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("FAKE-secret-value", encoding="utf-8")  # fresh mtime: recency trust must not apply
    return path


def _handed_out(client, path: Path) -> list[str]:
    """The surfaces that would hand *path* out."""
    from agent.file_safety import get_read_block_error
    from agent.outbound_files import OutboundFileError, validate_outbound_upload_path
    from gateway.platforms.base import validate_media_delivery_path

    def uploads() -> bool:
        try:
            return bool(validate_outbound_upload_path(path))
        except OutboundFileError:
            return False

    listed = client.get("/api/fs/list", params={"path": str(path.parent)}).json()["entries"]
    open_surfaces = {
        "file tools": get_read_block_error(str(path)) is None,
        "chat delivery": validate_media_delivery_path(str(path)) is not None,
        "upload": uploads(),
        "dashboard read": client.get("/api/fs/read-text", params={"path": str(path)}).status_code != 403,
        "dashboard download": client.get("/api/fs/download", params={"path": str(path)}).status_code != 403,
        "dashboard write": client.post(
            "/api/fs/write-text", json={"path": str(path), "content": "FAKE-new"}).status_code != 403,
        "dashboard listing": path.name in [entry["name"] for entry in listed],
        # An SSH workspace is judged by name alone, and proxy/ca.key is too common a name to hide everywhere.
        "ssh workspace": path.parent.name != "proxy" and not file_routes._is_sensitive_path(path),
    }
    return [f"{path.name} via {name}" for name, is_open in open_surfaces.items() if is_open]


def test_no_surface_hands_out_the_stores(home, client):
    from agent.file_safety import is_write_denied

    written = [_seed(path) for path in _hermes_written(home)]
    work = home / "profiles" / "work"
    written += [_seed(work / rel) for rel in ("google_chat_user_token.json", "proxy/ca.key", "proxy/management.token")]
    assert [leak for path in written for leak in _handed_out(client, path)] == []
    assert [path.name for path in written if not is_write_denied(str(path))] == []


def test_the_slack_token_file_is_hidden_but_the_agent_may_write_it(home, client):
    """The Slack guide has the user create this file, so asking the agent to do it keeps working."""
    from agent.file_safety import is_write_denied

    path = _seed(home / "slack_tokens.json")
    assert _handed_out(client, path) == []
    assert not is_write_denied(str(path))


def test_the_copy_kept_of_an_unreadable_gateway_store_is_hidden(home, client):
    from agent.file_safety import is_write_denied
    from agent.outbound_files import scan_outbound_directory
    from hermes_cli import gateway_connections

    _seed(gateway_connections.store_path())  # not JSON: the next save keeps it aside
    gateway_connections.save_connection({"kind": "remote", "label": "Mini", "url": "http://127.0.0.1:9", "token": "FAKE"})
    copies = list(home.glob("*.corrupt-*"))
    assert len(copies) == 1
    assert _handed_out(client, copies[0]) == []
    assert is_write_denied(str(copies[0]))
    (home / "notes.txt").write_text("plain notes\n", encoding="utf-8")
    scan = scan_outbound_directory(home)
    assert "notes.txt" in [upload.path for upload in scan.files]
    assert copies[0].name in scan.skipped


def test_ordinary_files_stay_usable(home, client, tmp_path):
    from agent.file_safety import get_read_block_error, is_write_denied

    template = _seed(home / "gateway-connections.json.example")
    assert get_read_block_error(str(template)) is None
    assert not is_write_denied(str(template))
    for rel in ("project/proxy/ca.key", "project/proxy/management.token", "project/gateway-connections.md", "project/deck.key"):
        path = _seed(tmp_path / rel)
        assert client.get("/api/fs/read-text", params={"path": str(path)}).status_code == 200, rel
    log = _seed(home / "proxy" / "iron-proxy.log")
    assert client.get("/api/fs/read-text", params={"path": str(log)}).status_code == 200
