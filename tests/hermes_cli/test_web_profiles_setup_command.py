"""The profile name in ``/api/profiles/{name}/setup-command`` and ``/open-terminal`` ends up in a
shell command line (``sh -lc``, ``cmd.exe /c start``, AppleScript ``do script``), so it must be a
bare profile id: a trailing newline (``%0A``) must not survive validation into that command."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from hermes_cli import profiles as profiles_mod
    from hermes_cli import web_server

    d = profiles_mod.get_profile_dir("demo")
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.yaml").write_text("{}\n")  # identity marker: a bare dir is not a profile
    with TestClient(web_server.app, raise_server_exceptions=False) as c:
        c.headers["Authorization"] = f"Bearer {web_server._SESSION_TOKEN}"
        yield c


def test_setup_command_rejects_name_with_trailing_newline(client):
    assert client.get("/api/profiles/demo/setup-command").json() == {"command": "demo setup"}
    resp = client.get("/api/profiles/demo%0A/setup-command")
    assert resp.status_code == 400
    assert "\n" not in resp.text.replace("\\n", "")


def test_open_terminal_never_spawns_a_command_with_a_newline(client, monkeypatch):
    from hermes_cli.web_routers import profiles as router_mod

    spawned = []
    monkeypatch.setattr(router_mod.subprocess, "Popen", lambda args, *a, **k: spawned.append(args))
    monkeypatch.setattr(router_mod.subprocess, "call", lambda *a, **k: 0)
    resp = client.post("/api/profiles/demo%0A/open-terminal")
    assert resp.status_code == 400
    assert spawned == []
