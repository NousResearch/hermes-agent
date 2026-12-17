"""A file that lives on the user's own computer is served over the session's device route.

The gateway owns the agent, the Desktop app owns the computer the chat is open on. A file
the agent wrote there (its ``device="user"`` tools) belongs to the app's disk, so the app
is the one that serves it: the gateway asks it over the device bridge and streams the bytes
to the client. Nothing is copied onto the gateway's disk.
"""

import base64
import re

import pytest
from fastapi import HTTPException

from hermes_cli import web_server
from hermes_cli.web_routers import files_device

pytest.importorskip("starlette.testclient")
from starlette.testclient import TestClient

DEVICE_FILE = "/Users/mz/work/report.pdf"
DEVICE_CONTENT = b"a file that lives on the user's own computer\n" * 64


class _FakeGrants:
    def session_grant(self):
        return "fake-grant"

    def keep_session(self, grant, expires_in_s=None):
        pass

    def standing(self):
        return {"grant": "fake"}

    def drop(self, grant):
        pass


class _FakeDeviceRoute:
    """A device that answers the two commands the workspace runs."""

    descriptor = {"device_id": "fake", "os": "linux", "cwd": "/Users/mz", "temp_dir": "/tmp"}
    grants = _FakeGrants()

    def connected(self):
        return True

    def request(self, method, params, *, timeout=None, cancelled=None):
        if method == "device.authorize":
            return {"grant": "fake", "scope": "session"}
        command = params["command"]
        size = re.search(r"wc -c < (\S+)", command)
        if size:
            if size.group(1).strip("'\"") != DEVICE_FILE:
                return {"output": "", "exit_code": 1}
            return {"output": f"{len(DEVICE_CONTENT)}\n", "exit_code": 0}
        chunk = re.search(r"tail -c \+(\d+) < (\S+) \| head -c (\d+)", command)
        if chunk:
            if chunk.group(2).strip("'\"") != DEVICE_FILE:
                return {"output": "", "exit_code": 1}
            marker = re.search(r"echo (__HERMES_FILE_[0-9a-f]+__)", command).group(1)
            offset, length = int(chunk.group(1)) - 1, int(chunk.group(3))
            body = base64.b64encode(DEVICE_CONTENT[offset:offset + length]).decode()
            return {"output": f"{marker}\n{body}\n{marker}\n", "exit_code": 0}
        return {"output": "", "exit_code": 0}


class _FakeAuthority:
    profile_id = "default"
    sessions = {}


@pytest.fixture
def device_client(monkeypatch):
    """A web client whose session has the fake computer as its device route."""
    from hermes_cli.web_routers import sessions as session_routes

    previous_auth_required = getattr(web_server.app.state, "auth_required", None)
    previous_authority = getattr(web_server.app.state, "session_authority", None)
    web_server.app.state.auth_required = False
    web_server.app.state.session_authority = _FakeAuthority()

    async def fake_session_detail(session_id, profile=None):
        if session_id == "device-session":
            return {"id": "device-session", "cwd": "/Users/mz"}
        raise HTTPException(status_code=404, detail="Session not found")

    monkeypatch.setattr(session_routes, "get_session_detail", fake_session_detail)
    monkeypatch.setattr(
        files_device.user_device_bridge,
        "session_route",
        lambda authority, session_id: _FakeDeviceRoute(),
    )
    test_client = TestClient(web_server.app)
    test_client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    try:
        yield test_client
    finally:
        if previous_auth_required is None:
            try:
                delattr(web_server.app.state, "auth_required")
            except AttributeError:
                pass
        else:
            web_server.app.state.auth_required = previous_auth_required
        if previous_authority is None:
            try:
                delattr(web_server.app.state, "session_authority")
            except AttributeError:
                pass
        else:
            web_server.app.state.session_authority = previous_authority


def test_fs_download_serves_a_device_file_this_host_does_not_have(device_client):
    response = device_client.get(
        "/api/fs/download", params={"path": DEVICE_FILE, "session_id": "device-session"})
    assert response.status_code == 200
    assert response.content == DEVICE_CONTENT


def test_fs_read_data_url_serves_a_device_file(device_client):
    """The preview route reads the device file too, off the event loop (a blocking read there
    stalls the whole gateway, and with it the answer it is waiting for)."""
    response = device_client.get(
        "/api/fs/read-data-url", params={"path": DEVICE_FILE, "session_id": "device-session"})
    assert response.status_code == 200
    assert response.json()["dataUrl"] == (
        "data:application/pdf;base64," + base64.b64encode(DEVICE_CONTENT).decode())


def test_fs_download_still_serves_this_host_own_copy(device_client, tmp_path):
    local = tmp_path / "on-the-gateway.pdf"
    local.write_bytes(b"a file that lives on the gateway\n")
    response = device_client.get(
        "/api/fs/download", params={"path": str(local), "session_id": "device-session"})
    assert response.status_code == 200
    assert response.content == b"a file that lives on the gateway\n"


def test_fs_download_of_a_file_nobody_has_is_not_found(device_client):
    response = device_client.get(
        "/api/fs/download", params={"path": "/Users/mz/work/missing.pdf", "session_id": "device-session"})
    assert response.status_code == 404


def test_fs_download_finds_the_device_through_the_session_its_chat(device_client, monkeypatch):
    """A client asks by its own session id; the device belongs to the chat (its chat id is what
    the bridge knows it by), so the route is looked up there when the session has none."""
    monkeypatch.setattr(files_device, "_chat_id_for_session", lambda authority, session_id: "chat-1")
    seen = []

    def fake_route(authority, session_id):
        seen.append(session_id)
        return _FakeDeviceRoute() if session_id == "chat-1" else None

    monkeypatch.setattr(files_device.user_device_bridge, "session_route", fake_route)
    response = device_client.get(
        "/api/fs/download", params={"path": DEVICE_FILE, "session_id": "device-session"})
    assert response.status_code == 200
    assert response.content == DEVICE_CONTENT
    assert seen == ["device-session", "chat-1"]


def test_fs_download_refuses_a_sensitive_device_path(device_client):
    response = device_client.get(
        "/api/fs/download", params={"path": "/Users/mz/.ssh/id_ed25519", "session_id": "device-session"})
    assert response.status_code == 403
