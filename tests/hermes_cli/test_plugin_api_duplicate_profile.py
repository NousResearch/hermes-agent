"""Reject repeated profile selectors before plugin dispatch, independently of GenUI."""
import pytest

from tests.hermes_cli import test_dashboard_auth_session_token_gate as token_gate
from tests.hermes_cli import test_plugin_api_consent_gate as consent_gate

daemon = consent_gate.daemon
_install, _plugins = consent_gate._install, consent_gate._plugins
gated_token_app, token = token_gate.gated_token_app, token_gate.token

NAME = "selector-probe"
PING = f"/api/plugins/{NAME}/ping"


@pytest.fixture
def installed(daemon):
    _install(daemon.launch, NAME)
    _install(daemon.beta, NAME)
    _plugins(daemon.launch, enabled=[NAME])
    _plugins(daemon.beta, enabled=[NAME])
    return daemon


@pytest.mark.parametrize("credential,query", [
    ("native", "profile=beta&profile=beta"),
    ("native", "profile=current&profile=beta"),
    ("owner", "profile=current&profile=beta"),
    ("owner", "profile=missing&profile=beta"),
    ("owner", "profile=current&profile=current"),
    ("owner", "profile=beta&%70rofile=beta"),
])
def test_duplicate_profile_rejected(installed, credential, query):
    headers = installed.beta_ticket() if credential == "native" else installed.owner
    response = installed.client.get(f"{PING}?{query}", headers=headers)
    assert response.status_code == 400, f"duplicate selector returned HTTP {response.status_code}"
    assert response.json() == {"detail": "Ambiguous profile selector"}
    assert installed.calls == []
    for home in (installed.launch, installed.beta):
        assert not (home / "plugins" / NAME / "dashboard" / "IMPORTED").exists()


@pytest.mark.parametrize("credential,query,hosted", [
    ("owner", "", False),
    ("owner", "?profile=beta", True),
    ("native", "", True),
])
def test_single_or_implicit_profile_still_works(installed, credential, query, hosted):
    headers = installed.beta_ticket() if credential == "native" else installed.owner
    response = installed.client.get(PING + query, headers=headers)
    assert response.status_code == 200
    assert response.json() == ({"hosted": True} if hosted else {"pong": True})
    assert [c.home for c in installed.calls] == ([installed.beta] if hosted else [])


def test_native_mismatch_still_refused(installed):
    response = installed.client.get(PING + "?profile=missing", headers=installed.beta_ticket())
    assert response.status_code == 403
    assert installed.calls == []


def test_unauthenticated_duplicate_still_refused(gated_token_app):
    response = gated_token_app.get(PING + "?profile=current&profile=beta")
    assert response.status_code == 401
