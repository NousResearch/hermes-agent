"""``GET /api/pty/status``: the read-only retention lookup for attach-only clients.

A client that must never respawn a terminal (a dashboard plugin tiling several
real TUIs) needs to know whether ``/api/pty?attach=<token>`` would reattach the
live keep-alive PTY it lost or silently spawn an idle replacement. The WebSocket
endpoint only answers that by attaching; this route answers it by inspection
alone, so nothing here may spawn, attach, reap or create a marker.
"""

import json
from types import SimpleNamespace
from urllib.parse import urlencode

import pytest
from fastapi.testclient import TestClient

from hermes_cli import web_server
from hermes_cli.web_server import _get_pty_active_session_files
from hermes_cli.web_server_chat import PTY_REGISTRY


def _pty(key, marker, *, alive=True):
    return SimpleNamespace(
        key=key,
        active_session_file=marker,
        alive=alive,
        bridge=SimpleNamespace(is_alive=lambda: alive),
    )


@pytest.fixture
def client():
    # The dashboard's one scheme: the per-process session token the SPA injects.
    return TestClient(
        web_server.app,
        headers={web_server._SESSION_HEADER_NAME: web_server._SESSION_TOKEN},
    )


def test_status_requires_the_dashboard_session_token():
    resp = TestClient(web_server.app).get(
        "/api/pty/status", params={"channel": "mc-1", "attach": "a" * 32}
    )

    assert resp.status_code == 401


def test_status_reports_the_live_pty_that_now_owns_the_channels_marker(
    client, tmp_path, monkeypatch
):
    marker = tmp_path / "marker.json"
    marker.write_text(json.dumps({"session_id": "after-slash-new", "private": "ours"}))
    key = "a" * 32 + "\0default\0original-resume"
    monkeypatch.setattr(PTY_REGISTRY, "_sessions", {key: _pty(key, marker)})
    monkeypatch.setitem(_get_pty_active_session_files(web_server.app), "mc-1", marker)

    resp = client.get("/api/pty/status", params={"channel": "mc-1", "attach": "a" * 32})

    assert resp.status_code == 200
    # The registry's real key (the client could not have guessed the resume
    # suffix), the marker's current id, and nothing else the marker holds.
    assert resp.json() == {
        "retained": True,
        "session_id": "after-slash-new",
        "attach": key,
    }


def test_status_is_not_retained_for_a_dead_foreign_or_unknown_pty_and_creates_nothing(
    client, tmp_path, monkeypatch
):
    marker, other = tmp_path / "marker.json", tmp_path / "other.json"
    marker.write_text(json.dumps({"session_id": "x"}))
    other.write_text(json.dumps({"session_id": "y"}))
    foreign = "b" * 32 + "\0default\0r"
    dead = "c" * 32
    monkeypatch.setattr(
        PTY_REGISTRY,
        "_sessions",
        {
            foreign: _pty(foreign, other),  # alive, but writing another channel's marker
            dead: _pty(dead, marker, alive=False),
        },
    )
    files = _get_pty_active_session_files(web_server.app)
    monkeypatch.setitem(files, "mc-1", marker)
    before = dict(files)

    for attach in ("b" * 32, dead, "d" * 32):
        resp = client.get("/api/pty/status", params={"channel": "mc-1", "attach": attach})
        assert resp.json() == {"retained": False}
    # A channel without a marker is not retained either, and asking never
    # allocates one (the WebSocket endpoint would, to hand it to a new TUI).
    resp = client.get("/api/pty/status", params={"channel": "mc-2", "attach": "a" * 32})
    assert resp.json() == {"retained": False}
    assert dict(files) == before


def test_status_rejects_malformed_identifiers(client):
    assert (
        client.get(
            "/api/pty/status", params={"channel": "bad channel", "attach": "a" * 32}
        ).status_code
        == 422
    )
    assert (
        client.get("/api/pty/status", params={"channel": "mc-1", "attach": "a\0b"}).status_code
        == 422
    )
    assert client.get("/api/pty/status").status_code == 422


class _IdleBridge:
    """A spawned TUI that prints nothing; ``alive`` stands for its child process."""

    def __init__(self):
        self.alive = True

    def read(self, timeout):
        return b""

    async def write(self, data):
        return True  # the redraw a reattach sends

    def resize(self, cols, rows):
        pass

    def is_alive(self):
        return self.alive

    def close(self):
        self.alive = False


@pytest.mark.platforms("posix")  # /api/pty's keep-alive path needs the POSIX PTY bridge
def test_the_reported_key_reattaches_through_api_pty_and_a_dead_pty_is_never_respawned(
    client, monkeypatch
):
    import hermes_cli.web_server_chat as chat

    bridges = []

    def spawn(argv, cwd=None, env=None):
        bridges.append(_IdleBridge())
        return bridges[-1]

    async def argv(**kw):
        resume = kw.get("resume")
        return (["hermes", "--tui"], None, {"HERMES_TUI_RESUME": resume} if resume else {})

    monkeypatch.setattr(web_server, "_DASHBOARD_EMBEDDED_CHAT_ENABLED", True)
    monkeypatch.setattr(chat.PtyBridge, "spawn", staticmethod(spawn))
    monkeypatch.setattr(chat, "_resolve_chat_argv_async", argv)
    monkeypatch.setattr(chat, "_ws_auth_reason", lambda ws, **_kw: (None, "test"))
    monkeypatch.setattr(chat, "_ws_host_origin_reason", lambda ws: None)
    monkeypatch.setattr(chat, "_ws_client_reason", lambda ws: None)
    monkeypatch.setattr(PTY_REGISTRY, "_closed", False)
    monkeypatch.setattr(PTY_REGISTRY, "_sessions", {})
    monkeypatch.setattr(web_server.app.state, "pty_active_session_files", {}, raising=False)
    token = "a" * 32
    status = {"channel": "mc-1", "attach": token}

    try:
        # An explicit resume makes the registry key `token\0profile\0resume`.
        with client.websocket_connect(
            "/api/pty?" + urlencode({"channel": "mc-1", "attach": token, "profile": "default", "resume": "r1"})
        ):
            pass
        marker = _get_pty_active_session_files(web_server.app)["mc-1"]

        # The TUI has not written the marker yet; then it writes half of it.
        assert client.get("/api/pty/status", params=status).json() == {
            "retained": True,
            "session_id": None,
            "attach": f"{token}\0default\0r1",
        }
        marker.write_text('{"session_id": "aft', encoding="utf-8")
        assert client.get("/api/pty/status", params=status).json()["session_id"] is None
        marker.write_text(json.dumps({"session_id": "after-slash-new"}), encoding="utf-8")
        retained = client.get("/api/pty/status", params=status).json()
        assert retained["session_id"] == "after-slash-new"

        # Handing the key back unchanged reattaches the same PTY instead of spawning.
        with client.websocket_connect(
            "/api/pty?" + urlencode({"channel": "mc-1", "attach": retained["attach"]})
        ):
            pass
        assert len(bridges) == 1

        bridges[0].alive = False
        assert client.get("/api/pty/status", params=status).json() == {"retained": False}
        assert len(bridges) == 1
        assert PTY_REGISTRY._sessions.keys() == {retained["attach"]}  # inspection reaps nothing
    finally:
        for path in _get_pty_active_session_files(web_server.app).values():
            path.unlink(missing_ok=True)
