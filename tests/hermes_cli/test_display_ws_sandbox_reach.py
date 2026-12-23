"""The Bot Screen viewer (``/api/display/ws``) reaches a sandbox-hosted screen the way every ``display.*``
RPC does: under the profile's whole scope, re-attaching to the recorded sandbox when this process has no
environment registered for it. Before, the viewer bound HERMES_HOME alone and read only the process
registry: a Docker bot served beside a local launch profile, or a sandbox this process had not
registered, crashed the handler and left the pane black while the thumbnail kept working.

The ``docker`` client is a stand-in script; the route, scope binding, terminal registry and relay pipes
are the real ones.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from starlette.websockets import WebSocketDisconnect

from bots.desktop import sandbox_host
from hermes_cli.dashboard_auth import ws_tickets
from tools import terminal_tool as tt

pytestmark = pytest.mark.platforms("posix")  # the stand-in docker client is a shell script

BANNER = b"RFB 003.008\n"
CONTAINER = "b-container"


@pytest.fixture
def served(tmp_path, monkeypatch):
    """Launch profile on the local backend, profile ``b`` on Docker with its screen up in a container."""
    from agent.runtime_scope import bind_profile_scope
    from terminal_backends.docker import DockerEnvironment
    from tui_gateway import launch_profile_policy as lpp
    from tui_gateway import server

    root = tmp_path / ".hermes"
    b = root / "profiles" / "b"
    b.mkdir(parents=True)
    (root / "config.yaml").write_text("terminal:\n  backend: local\n", encoding="utf-8")
    (b / "config.yaml").write_text("terminal:\n  backend: docker\n", encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setenv("TERMINAL_ENV", "local")  # the launch process bridged its own config at startup
    monkeypatch.setattr(server, "_hermes_home", root)
    monkeypatch.setattr(lpp, "_snapshot", None)
    monkeypatch.setattr("agent.secret_scope._MULTIPLEX_ACTIVE", False)
    lpp.activate_multi_profile_hosting()

    # Stand-in docker client: `inspect` says running; `exec` records the container it dialled, then IS the relay.
    calls = tmp_path / "docker-calls"
    docker = tmp_path / "docker"
    docker.write_text("#!/bin/sh\n"
                      'if [ "$1" = inspect ]; then echo true; exit 0; fi\n'
                      f'echo "$1 $(printf %s "$*" | grep -o {CONTAINER})" >> "{calls}"\n'
                      "printf 'RFB 003.008\\n'\n"
                      "exec cat\n", encoding="utf-8")
    docker.chmod(0o755)
    env = DockerEnvironment.__new__(DockerEnvironment)
    env._container_id, env._docker_exe, env._bd_desktop_user = CONTAINER, str(docker), "pn"

    monkeypatch.setattr(tt, "_active_environments", {})
    monkeypatch.setattr(tt, "_last_activity", {})
    monkeypatch.setattr(sandbox_host, "_ALIVE_CACHE", {})
    with bind_profile_scope(b, hydrate_secrets=False):
        key = tt._resolve_container_task_id(None)
        sandbox_host._record(env, sandbox_host._remote_dir(env, "b"), "b", {"DISPLAY": ":20"})
    return {"root": root, "b": b, "calls": calls, "env": env, "key": key}


@pytest.fixture
def client(monkeypatch):
    from starlette.testclient import TestClient

    from hermes_cli import web_server

    monkeypatch.setattr(web_server.app.state, "auth_required", False, raising=False)
    monkeypatch.setattr(web_server.app.state, "bound_host", None, raising=False)
    ws_tickets._reset_for_tests()
    c = TestClient(web_server.app)
    try:
        yield c
    finally:
        c.close()
        ws_tickets._reset_for_tests()


def _view(client, home: Path) -> object:
    """Open the viewer for ``home`` with the ticket ``display.observe`` would mint: RFB bytes or the close code."""
    ticket = ws_tickets.mint_ticket(user_id="display:v", provider="bot-desktop",
                                    extra={"hermes_home": str(home), "viewer_id": "v"})
    with client.websocket_connect(f"/api/display/ws?display_ticket={ticket}") as conn:
        try:
            return conn.receive_bytes()
        except WebSocketDisconnect as exc:
            return exc.code


def test_docker_bot_screen_streams_from_its_own_container_beside_a_local_launch_profile(served, client, monkeypatch):
    monkeypatch.setitem(tt._active_environments, served["key"], served["env"])
    # b, then the launch profile (no screen of its own: b's must not leak into it), then b again.
    assert [_view(client, h) for h in (served["b"], served["root"], served["b"])] == [BANNER, 4001, BANNER]
    assert served["calls"].read_text(encoding="utf-8").splitlines() == [f"exec {CONTAINER}"] * 2


def test_viewer_reattaches_to_a_running_sandbox_this_process_never_registered(served, client, monkeypatch):
    """A restarted gateway (empty registry) re-attaches like status and the thumbnail do; a sandbox that
    cannot be reached closes the viewer as "not running" (4001) instead of dropping the socket."""
    acquired = []

    def planner(_command, *, task_id):
        acquired.append(task_id)
        if reachable:
            tt._active_environments[tt._resolve_container_task_id(task_id)] = served["env"]

    monkeypatch.setattr(tt, "terminal_tool", planner)
    reachable = True
    assert _view(client, served["b"]) == BANNER
    tt._active_environments.clear()
    reachable = False
    assert _view(client, served["b"]) == 4001
    assert acquired == [None, None]
