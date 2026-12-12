"""The memory-provider OAuth routes run the provider's flow under the requested profile's secret
scope, not only its home.

Regression for #147035: on a host serving more than one profile, ``get_secret`` fails closed
with no scope bound, so a flow that reads a credential (Honcho resolves ``HERMES_HONCHO_HOST``)
answered ``GET .../oauth/status`` and ``POST .../oauth/start`` with a 500
``UnscopedSecretError``, the Desktop Memory panel's default call included.
"""

import pytest

_PROBE_KEY = "PROBE_MEMORY_HOST"

_OAUTH_FLOW = f'''
from agent.secret_scope import get_secret

def get_flow_status():
    return {{"state": "idle", "host": get_secret("{_PROBE_KEY}")}}

def start_loopback_flow_background():
    return {{"state": "pending", "host": get_secret("{_PROBE_KEY}")}}
'''


def _install_probe_provider(home):
    plugin_dir = home / "plugins" / "probemem"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "__init__.py").write_text('"""register_memory_provider"""\n', encoding="utf-8")
    (plugin_dir / "oauth_flow.py").write_text(_OAUTH_FLOW, encoding="utf-8")


@pytest.fixture
def client(monkeypatch, _isolate_hermes_home):
    pytest.importorskip("fastapi")
    from starlette.testclient import TestClient

    import tui_gateway.launch_profile_policy as lpp
    from agent.secret_scope import is_multiplex_active, set_multiplex_active
    from hermes_cli import profiles
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    from hermes_constants import get_hermes_home

    launch_home = get_hermes_home()
    profiles_root = launch_home / "profiles"
    monkeypatch.setattr(profiles, "_get_default_hermes_home", lambda: launch_home)
    monkeypatch.setattr(profiles, "_get_profiles_root", lambda: profiles_root)

    worker_home = profiles_root / "workerb"
    worker_home.mkdir(parents=True)
    (worker_home / ".env").write_text(f"{_PROBE_KEY}=workerb-host\n", encoding="utf-8")
    for home in (launch_home, worker_home):
        _install_probe_provider(home)

    # The launch profile's env-only credential, frozen when the host starts serving two homes.
    monkeypatch.setenv(_PROBE_KEY, "launch-host")
    monkeypatch.setattr(lpp, "_snapshot", None)
    previous = is_multiplex_active()
    lpp.activate_multi_profile_hosting()
    try:
        yield TestClient(app, headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})
    finally:
        set_multiplex_active(previous)


@pytest.mark.parametrize("method, route", [("GET", "status"), ("POST", "start")])
def test_oauth_route_reads_the_requested_profiles_secret(client, method, route):
    def call(profile=None):
        params = {"profile": profile} if profile is not None else None
        resp = client.request(method, f"/api/memory/providers/probemem/oauth/{route}", params=params)
        assert resp.status_code == 200, resp.text
        return resp.json()["host"]

    assert call() == "launch-host"  # the Desktop Memory panel's default call: no selector
    assert call("current") == "launch-host"
    assert call("workerb") == "workerb-host"  # its own .env, never the launch profile's value
    assert call() == "launch-host"  # the named request's scope did not leak back


def test_secondary_native_ticket_default_call_reads_the_ticket_profiles_secret(client):
    """A Desktop window on a secondary profile calls without a selector; its native ticket binds
    that profile's home, so the flow must read that profile's credential, not the launch one."""
    import asyncio
    from types import SimpleNamespace

    from hermes_cli.dashboard_auth.native_http import native_profile_scope
    from hermes_cli.memory_oauth import memory_oauth_status
    from hermes_constants import get_hermes_home

    worker_home = get_hermes_home() / "profiles" / "workerb"
    ticket = SimpleNamespace(state=SimpleNamespace(native_http_principal={"profile_id": str(worker_home.resolve())}))
    with native_profile_scope(ticket):
        status = asyncio.run(memory_oauth_status("probemem"))

    assert status["host"] == "workerb-host"


def test_oauth_route_still_rejects_an_unknown_profile(client):
    resp = client.get("/api/memory/providers/probemem/oauth/status", params={"profile": "ghost"})

    assert resp.status_code == 404
