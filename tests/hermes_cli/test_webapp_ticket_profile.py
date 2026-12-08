"""A Webapp tab's socket answers for the profile its gateway ticket names.

A tab opened on ``?profile=<name>`` mints its ``/api/ws`` ticket with that profile. The socket must
answer a request that names no profile (the sidebar's ``session.active_list``, the silence probe)
for that profile, as a native ticket does, not for the gateway's launch profile: otherwise the tab
cannot see its own running turn and reads it as ended. Its host scope survives, so a request that
names another served profile still reaches it.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

_TOKEN = "b" * 43


@pytest.fixture
def two_profiles(monkeypatch, tmp_path):
    from gateway.session_authorities import SessionAuthorities
    from gateway.session_authority import SessionAuthority
    from hermes_cli import web_server as server

    launch = tmp_path / ".hermes"
    beta = launch / "profiles" / "beta"
    beta.mkdir(parents=True)
    for home in (launch, beta):
        (home / "config.yaml").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(launch))
    registry = SessionAuthorities(launch, multiplexed=True)
    runner = SimpleNamespace(_draining=False, session_authorities=registry)
    authorities = {}
    for name, home in (("default", launch), ("beta", beta)):
        store = storage_handle(home)
        authorities[name] = SessionAuthority(runner, profile_id=str(home), instance_id="ticket-profile", persistence=store,
                                             epoch=store.runtime.begin_epoch(instance_id="ticket-profile"))
        registry.add(home, authorities[name], name=name)
    runner.session_authority = authorities["default"]
    monkeypatch.setattr(server.app.state, "session_authority", authorities["default"], raising=False)
    monkeypatch.setattr(server.app.state, "ui_surface", "webapp", raising=False)
    monkeypatch.setattr(server.app.state, "auth_required", False, raising=False)
    monkeypatch.setattr(server.app.state, "bound_host", "127.0.0.1", raising=False)
    monkeypatch.setattr(server, "_SESSION_TOKEN", _TOKEN)
    monkeypatch.setattr(server, "_DASHBOARD_EMBEDDED_CHAT_ENABLED", True)
    yield TestClient(server.app, base_url="http://127.0.0.1"), {"default": launch, "beta": beta}


def _ask(client, method, params, profile=None):
    """*method*'s reply on a tab socket opened for *profile* (``?profile=`` on the page)."""
    query = f"&profile={profile}" if profile else ""
    minted = client.post(f"/api/webapp/socket-ticket?socket=gateway{query}", headers={"X-Hermes-Session-Token": _TOKEN})
    assert minted.status_code == 200, minted.text
    ticket = minted.json()["ticket"]
    socket_query = f"&profile={profile}" if profile else ""
    # TestClient's WS default Host is "testserver", which the upgrade gate refuses.
    with client.websocket_connect(f"/api/ws?native_dial=browser&ticket={ticket}{socket_query}",
                                  headers={"host": "127.0.0.1"}) as ws:
        ws.send_json({"jsonrpc": "2.0", "id": "ask", "method": method, "params": params})
        while True:
            frame = ws.receive_json()
            if frame.get("id") == "ask":
                return frame


def _answering_home(client, profile=None):
    reply = _ask(client, "runtime.describe", {}, profile)
    assert "result" in reply, reply
    return Path(reply["result"]["profile_id"])


def test_a_tab_opened_on_a_profile_is_answered_for_it_and_keeps_its_host_scope(two_profiles):
    client, homes = two_profiles
    assert _answering_home(client, profile="beta") == homes["beta"]
    # Still the dashboard gate's host scope: naming another served profile reaches it, where a
    # profile-bound grant would be refused with ``profile_mismatch``.
    reply = _ask(client, "session.active_list", {"profile": "default"}, profile="beta")
    assert reply.get("result") == {"sessions": []}, reply


def test_a_tab_opened_without_a_profile_is_answered_for_the_launch_profile(two_profiles):
    client, homes = two_profiles
    assert _answering_home(client) == homes["default"]


def test_a_profile_symlinked_outside_the_profiles_root_mints_a_ticket(two_profiles):
    """A relocated profile home (``profiles/<name>`` -> elsewhere) is a supported layout:
    the mint admits the lexical path (upstream dials the ticket's own path, resolving only
    to compare). Name traversal and outside-root spellings stay refused."""
    client, homes = two_profiles
    outside = homes["default"] / "other"
    outside.mkdir()
    (outside / "config.yaml").write_text("{}", encoding="utf-8")
    (homes["default"] / "profiles" / "evil").symlink_to(outside, target_is_directory=True)

    minted = client.post("/api/webapp/socket-ticket?socket=gateway&profile=evil",
                         headers={"X-Hermes-Session-Token": _TOKEN})

    assert minted.status_code == 200, minted.text
    assert minted.json()["ticket"]
