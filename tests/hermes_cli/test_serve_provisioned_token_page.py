"""A headless ``hermes serve`` whose spawner handed it the session token does not publish it.

Desktop's SSH spawn passes the token in a 0600 file and a service manager pins it through
``HERMES_DASHBOARD_SESSION_TOKEN``: the client already holds it. The unauthenticated ``GET /``
token page would hand the same bearer credential to every local account (and any sandbox that
reaches the host's loopback) able to connect to the port.
"""
import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from hermes_cli import isolated_scope, web_server
from tui_gateway import launch_profile_policy


def _start_headless(monkeypatch, token: str, **kwargs) -> TestClient:
    """Run start_server's boot steps for ``hermes serve`` up to the serve loop, then GET / over the
    headless routes it serves."""
    state = web_server.app.state
    for key in ("withhold_session_token", "auth_required", "bound_host", "loopback_companion",
                "initial_profile"):
        monkeypatch.setattr(state, key, getattr(state, key, None), raising=False)
    monkeypatch.setattr(web_server, "_SESSION_TOKEN", token)  # resolved at import
    monkeypatch.setattr(web_server, "_SSH_OWNER_NONCE", None)
    monkeypatch.setattr(web_server, "_build_uvicorn_server", lambda *a, **k: (object(), object()))
    monkeypatch.setattr(web_server, "_port_bind_conflict", lambda *a, **k: False)
    monkeypatch.setattr(web_server, "_run_serve", lambda *a, **k: None)
    monkeypatch.setattr(isolated_scope, "record_launch_scope", lambda **k: None)
    monkeypatch.setattr(launch_profile_policy, "activate_multi_profile_hosting_eagerly", lambda: None)
    monkeypatch.setattr("hermes_cli.nous_auth_keepalive.start_nous_auth_keepalive", lambda: None)
    monkeypatch.setenv("HERMES_SERVE_HEADLESS", "1")
    web_server.start_server(host="127.0.0.1", port=0, open_browser=False, headless=True, **kwargs)
    spa = FastAPI()
    spa.state.auth_required = web_server.app.state.auth_required
    web_server.mount_spa(spa)
    return TestClient(spa)


@pytest.mark.parametrize("provision", ["ssh_token_file", "env_pin"])
def test_serve_with_a_spawner_provisioned_token_does_not_publish_it(monkeypatch, provision):
    kwargs = {}
    if provision == "ssh_token_file":
        monkeypatch.delenv("HERMES_DASHBOARD_SESSION_TOKEN", raising=False)
        kwargs["ssh_session_token"] = "spawner-held-token"
    else:
        monkeypatch.setenv("HERMES_DASHBOARD_SESSION_TOKEN", "spawner-held-token")
    token = "minted-at-import" if kwargs else "spawner-held-token"

    client = _start_headless(monkeypatch, token, **kwargs)

    assert web_server._SESSION_TOKEN == "spawner-held-token"
    page = client.get("/")
    assert page.status_code == 404
    assert "spawner-held-token" not in page.text
    assert "__HERMES_SESSION_TOKEN__" not in page.text

