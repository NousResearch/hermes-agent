"""``GET /api/pty/status``: the read-only retention lookup for attach-only clients.

A client that must never respawn a terminal (a dashboard plugin tiling several
real TUIs) needs to know whether ``/api/pty?attach=<token>`` would reattach the
live keep-alive PTY it lost or silently spawn an idle replacement. The WebSocket
endpoint only answers that by attaching; this route answers it by inspection
alone, so nothing here may spawn, attach, reap or create a marker.
"""

import json
from types import SimpleNamespace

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
