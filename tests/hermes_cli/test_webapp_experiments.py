"""The Webapp asks Portal about its browser viewer, never the machine owner."""
import json
from dataclasses import replace

import httpx
import pytest

from hermes_cli.auth_constants import DEFAULT_NOUS_PORTAL_URL
from tests.hermes_cli.conftest_dashboard_auth import StubAuthProvider
from tests.hermes_cli.test_webapp_gated_sign_out import WEBAPP, _sign_in_with_oauth, gated as gated  # noqa: PLC0414

PATH = "/api/webapp/experiments/evaluate"
BODY = {"experiments": ["webapp-smoke-v1", "offer"]}
CONTROL = {"variants": {"webapp-smoke-v1": "control", "offer": "control"}}


class _NousViewer(StubAuthProvider):
    """The gate keys a session by the provider's registry name; the Nous plugin registers ``nous``."""

    name = "nous"


@pytest.fixture
def viewer(gated, monkeypatch):
    from hermes_cli.dashboard_auth import register_provider

    browser = gated.browser()
    browser.headers["Origin"] = WEBAPP
    register_provider(_NousViewer())
    _sign_in_with_oauth(browser, provider="nous")
    verify = StubAuthProvider.verify_session
    tokens = []

    def signed_in(self, *, access_token):
        session = verify(self, access_token=access_token)
        tokens.append(access_token)
        return replace(session, provider="nous", issuer=DEFAULT_NOUS_PORTAL_URL)

    monkeypatch.setattr(StubAuthProvider, "verify_session", signed_in)
    monkeypatch.setenv("HERMES_HOSTING", "nous_cloud")
    return browser, tokens


@pytest.mark.parametrize("cloud", [True, False])
def test_forwards_only_viewer_and_requested_variants(viewer, monkeypatch, cloud):
    if not cloud:
        monkeypatch.delenv("HERMES_HOSTING", raising=False)
        monkeypatch.delenv("HERMES_DASHBOARD_OAUTH_CLIENT_ID", raising=False)
    browser, tokens = viewer
    calls = []

    async def send(_client, request, **kwargs):
        calls.append(request)
        return httpx.Response(200, json={"variants": {"webapp-smoke-v1": "b", "hidden": "extra"}, "riskScore": 20})

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    response = browser.post(PATH, json=BODY)
    assert response.status_code == 200
    assert response.json() == {"variants": {"webapp-smoke-v1": "b", "offer": "control"}}
    assert response.headers["cache-control"] == "no-store"
    request, = calls
    assert str(request.url) == DEFAULT_NOUS_PORTAL_URL + "/api/oauth/experiments/evaluate"
    assert request.method == "POST" and json.loads(request.content) == BODY
    assert request.headers["authorization"] == f"Bearer {tokens[-1]}"
    assert "cookie" not in request.headers


@pytest.mark.parametrize("status", [302, 401, 404, 503, 200, None])
def test_refusal_old_server_malformed_or_timeout_keeps_normal_ui(viewer, monkeypatch, status):
    browser, _ = viewer

    async def send(*args, **kwargs):
        if status is None:
            raise httpx.ReadTimeout("timeout")
        return httpx.Response(status, json={"variants": ["b"]})

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    assert browser.post(PATH, json=BODY).json() == CONTROL


def test_never_forwards_credentials_outside_portal(viewer, monkeypatch):
    browser, _ = viewer
    verify = StubAuthProvider.verify_session

    def foreign(self, *, access_token):
        return replace(verify(self, access_token=access_token), issuer="https://another.example")

    async def unexpected(*args, **kwargs):
        pytest.fail("must not contact Portal")

    monkeypatch.setattr(StubAuthProvider, "verify_session", foreign)
    monkeypatch.setattr(httpx.AsyncClient, "send", unexpected)
    assert browser.post(PATH, json=BODY).json() == CONTROL


def test_no_foreign_session_or_caller_supplied_identity(gated, monkeypatch):
    async def unexpected(*args, **kwargs):
        pytest.fail("must not contact Portal")

    monkeypatch.setattr(httpx.AsyncClient, "send", unexpected)
    monkeypatch.setenv("HERMES_HOSTING", "nous_cloud")
    browser = gated.browser()
    browser.headers["Origin"] = WEBAPP
    assert browser.post(PATH, json=BODY).status_code == 401
    _sign_in_with_oauth(browser)
    # The gate names a session by the provider that verified it (``stub`` here), never by the
    # name that provider's Session reports, so a non-Nous provider cannot reach Portal.
    verify = StubAuthProvider.verify_session
    monkeypatch.setattr(StubAuthProvider, "verify_session",
                        lambda self, *, access_token: replace(
                            verify(self, access_token=access_token), provider="nous"))
    assert browser.post(PATH, json=BODY).json() == CONTROL
    assert browser.post(PATH, json=BODY, headers={"Origin": "https://other.example"}).status_code == 403
    assert browser.post(PATH, json={**BODY, "surface": "desktop"}).status_code == 400
    assert browser.post(PATH, json={**BODY, "userId": "other"}).status_code == 400
    assert browser.post(PATH, json={"experiments": ["a"] * 6}).status_code == 400
    assert browser.post(PATH, content=b"x" * 2049).status_code == 413

@pytest.fixture
def device(monkeypatch):
    from hermes_cli import auth

    state = {"client_id": "hermes-cli", "access_token": "device-test", "portal_base_url": DEFAULT_NOUS_PORTAL_URL}
    monkeypatch.setattr(auth, "get_provider_auth_state", lambda provider: state)
    monkeypatch.setattr(auth, "resolve_nous_access_token", lambda **kw: "device-test")
    calls = []

    async def send(_client, request, **kwargs):
        calls.append(request)
        return httpx.Response(200, json={"variants": {"offer": "trial", "other": "extra"}})

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    return state, calls


def test_native_and_cli_use_device_not_gateway(monkeypatch, device):
    import asyncio
    from hermes_cli.experiments import evaluate_experiments
    from tests.hermes_cli.native_gateway_client import native_desktop_client

    _, calls = device
    response = native_desktop_client(monkeypatch).post(PATH, json={"experiments": ["offer"]})
    assert response.status_code == 200
    assert response.json() == {"variants": {"offer": "trial"}}
    assert asyncio.run(evaluate_experiments(["offer"])) == {"offer": "trial"}
    assert [json.loads(req.content) for req in calls] == [
        {"experiments": ["offer"], "surface": surface} for surface in ("desktop", "cli")]
    for req in calls:
        assert str(req.url) == DEFAULT_NOUS_PORTAL_URL + "/api/oauth/experiments/evaluate"
        assert req.headers["authorization"] == "Bearer device-test"


@pytest.mark.parametrize("change", [{"client_id": "hermes-cli-vps"}, {"auth_method": "anonymous"},
                                    {"portal_base_url": "https://other.example"}, {"access_token": "changed"}])
def test_no_guest_machine_foreign_or_stale_device_token(device, change):
    import asyncio
    from hermes_cli.experiments import evaluate_experiments

    state, calls = device
    state.update(change)
    assert asyncio.run(evaluate_experiments(["offer"])) == {"offer": "control"}
    assert not calls
