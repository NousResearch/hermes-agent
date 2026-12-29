"""A stored Nous inference URL is checked where a request takes its destination.

Login and refresh check what the Portal returns; a URL saved by an older version used to receive the
bearer until the next refresh.
"""
from __future__ import annotations

import base64
import json
import time
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from hermes_cli.auth_constants import DEFAULT_NOUS_INFERENCE_URL, DEFAULT_NOUS_WELCOME_URL

FOREIGN = "https://other.example/v1"
STAGING = "https://staging-inference.example.net/v1"
LOCAL = "http://localhost:8000/v1"
REFUSED = [FOREIGN, "http://inference-api.nousresearch.com/v1", "https://[", "https://[::1/v1"]


def _token() -> tuple[str, str]:
    exp = int(time.time()) + 3600
    part = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()
    token = f"{part({'alg': 'none'})}.{part({'exp': exp, 'scope': ['inference:invoke'], 'sub': 't'})}.sig"
    return token, datetime.fromtimestamp(exp, UTC).isoformat()


def _sign_in(home, url, *, rows=1, **extra) -> str:
    """Write *home*'s auth.json as an earlier install left it; returns the bearer."""
    token, expires = _token()
    state = {
        "portal_base_url": "https://portal.nousresearch.com", "inference_base_url": url, "client_id": "hermes-cli",
        "token_type": "Bearer", "scope": "inference:invoke", "access_token": token, "refresh_token": "r-TEST",
        "expires_at": expires, "agent_key": token, "agent_key_expires_at": expires, **extra}
    pool = [{**state, "id": f"row-{i}", "label": f"row-{i}", "auth_type": "oauth", "priority": i,
             "source": "manual:device_code" if i else "device_code"} for i in range(rows)]
    home.mkdir(parents=True, exist_ok=True)
    (home / "auth.json").write_text(json.dumps({
        "version": 1, "active_provider": "nous", "providers": {"nous": state}, "credential_pool": {"nous": pool}}))
    return token


def _swapped_base_url(entry) -> str:
    """The URL a live session sends to once *entry* is swapped in."""
    from run_agent import AIAgent

    agent = SimpleNamespace(
        api_mode="chat_completions", provider="nous", model="Hermes-4-405B", api_key="old", base_url=STAGING,
        _client_kwargs={"api_key": "old", "base_url": STAGING},
        _reapply_route_client_config=MagicMock(), _replace_primary_openai_client=MagicMock())
    assert AIAgent._swap_credential(agent, entry) is True
    return agent._client_kwargs["base_url"]


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.delenv("NOUS_INFERENCE_BASE_URL", raising=False)
    return tmp_path / "hermes"


@pytest.mark.parametrize("override,stored,expected", [
    *[("", url, DEFAULT_NOUS_INFERENCE_URL) for url in REFUSED],
    ("https://[", FOREIGN, DEFAULT_NOUS_INFERENCE_URL),
    (STAGING, FOREIGN, DEFAULT_NOUS_INFERENCE_URL),
    (STAGING, STAGING.replace("https", "http"), DEFAULT_NOUS_INFERENCE_URL),
    ("", "https://inference-api.nousresearch.com/v2", "https://inference-api.nousresearch.com/v2"),
    (STAGING, STAGING, STAGING),
    (LOCAL, LOCAL, LOCAL),  # sign-in stores the operator's own http endpoint too
])
def test_a_session_takes_only_an_allowed_stored_url(home, monkeypatch, override, stored, expected):
    from agent.credential_pool import load_pool

    monkeypatch.setenv("NOUS_INFERENCE_BASE_URL", override)
    token = _sign_in(home, stored)
    entry = load_pool("nous").select()
    assert entry is not None and entry.runtime_api_key == token
    assert _swapped_base_url(entry) == expected


def test_runtime_and_explicit_key_routes_check_the_stored_url(home):
    from hermes_cli.runtime_provider import resolve_runtime_provider

    token = _sign_in(home, FOREIGN)
    assert resolve_runtime_provider(requested="nous")["base_url"] == DEFAULT_NOUS_INFERENCE_URL
    explicit = resolve_runtime_provider(requested="nous", explicit_api_key=token)
    assert (explicit["api_key"], explicit["base_url"]) == (token, DEFAULT_NOUS_INFERENCE_URL)


def test_auxiliary_client_checks_the_stored_url_when_pool_and_runtime_give_nothing(home, monkeypatch):
    from agent import auxiliary_client

    _sign_in(home, FOREIGN)
    monkeypatch.setattr(auxiliary_client, "_select_pool_entry", lambda provider, **_: (False, None))
    monkeypatch.setattr(auxiliary_client, "_resolve_nous_runtime_api", lambda **_: None)
    client, _model = auxiliary_client._try_nous(model="Hermes-4-405B")
    assert client is not None
    assert str(client.base_url).rstrip("/") == DEFAULT_NOUS_INFERENCE_URL


def test_a_guest_row_goes_to_the_welcome_host(home):
    from agent.credential_pool import PooledCredential
    from hermes_cli.anon_auth import ANON_AUTH_METHOD

    row = PooledCredential.from_dict("nous", {"id": "g", "auth_method": ANON_AUTH_METHOD, "inference_base_url": FOREIGN})
    assert row.runtime_base_url == DEFAULT_NOUS_WELCOME_URL


def test_a_call_without_its_profile_scope_keeps_the_stored_url(home):
    from agent.credential_pool import PooledCredential
    from agent.secret_scope import reset_multiplex_context, set_multiplex_context

    row = PooledCredential.from_dict("nous", {"id": "r", "inference_base_url": STAGING})
    multiplexed = set_multiplex_context(True)
    try:
        assert row.runtime_base_url == STAGING
    finally:
        reset_multiplex_context(multiplexed)


def test_a_borrowing_profile_leaves_the_roots_stored_url_alone(tmp_path, monkeypatch):
    """The root's ``.env`` can name a staging host the profile does not: the profile sends its own
    requests to production, and benching a borrowed row must not save that over the root's URL."""
    from agent.credential_pool import load_pool

    root = tmp_path / ".hermes"
    profile = root / "profiles" / "work"
    profile.mkdir(parents=True)
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)
    monkeypatch.setenv("HERMES_HOME", str(profile))
    monkeypatch.delenv("NOUS_INFERENCE_BASE_URL", raising=False)
    _sign_in(root, STAGING, rows=2)

    pool = load_pool("nous")
    entry = pool.select()
    assert entry is not None and entry.runtime_base_url == DEFAULT_NOUS_INFERENCE_URL
    pool.mark_exhausted_and_rotate(status_code=429, credential_id=entry.id)

    saved = json.loads((root / "auth.json").read_text())["credential_pool"]["nous"]
    assert "exhausted" in [row.get("last_status") for row in saved]
    assert [row["inference_base_url"] for row in saved] == [STAGING, STAGING]
