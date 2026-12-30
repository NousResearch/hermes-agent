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
WITH_LOGIN = "https://user:pw-TEST@staging-inference.example.net/v1"
REFUSED = [FOREIGN, "http://inference-api.nousresearch.com/v1", "https://[", "https://[::1/v1"]


def _token(sub="t") -> tuple[str, str]:
    exp = int(time.time()) + 3600
    part = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()
    token = f"{part({'alg': 'none'})}.{part({'exp': exp, 'scope': ['inference:invoke'], 'sub': sub})}.sig"
    return token, datetime.fromtimestamp(exp, UTC).isoformat()


def _sign_in(home, url, *, rows=1, **extra) -> str:
    """Write *home*'s auth.json as an earlier install left it; returns the bearer."""
    token, expires = _token()
    state = {
        "portal_base_url": "https://portal.nousresearch.com", "inference_base_url": url, "client_id": "hermes-cli",
        "token_type": "Bearer", "scope": "inference:invoke", "access_token": token, "refresh_token": "r-TEST",
        "expires_at": expires, "agent_key": token, "agent_key_expires_at": expires, **extra}
    pool = [{**state, "id": f"row-{i}", "label": f"row-{i}", "auth_type": "oauth", "priority": i,
             "source": "manual:device_code" if i else "device_code",
             **({"agent_key": _token(f"t{i}")[0]} if i else {})} for i in range(rows)]
    home.mkdir(parents=True, exist_ok=True)
    (home / "auth.json").write_text(json.dumps({
        "version": 1, "active_provider": "nous", "providers": {"nous": state}, "credential_pool": {"nous": pool}}))
    return token


def _swapped_base_url(entry, current=STAGING) -> str:
    """The URL a live session on *current* sends to once *entry* is swapped in."""
    from run_agent import AIAgent

    agent = SimpleNamespace(
        api_mode="chat_completions", provider="nous", model="Hermes-4-405B", api_key="old", base_url=current,
        _client_kwargs={"api_key": "old", "base_url": current},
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
    # An override in force wins over any stored URL, as in every other Nous route.
    (STAGING, FOREIGN, STAGING),
    (STAGING, STAGING.replace("https", "http"), STAGING),
    (STAGING, "https://staging-inference.example.net:9443/v1", STAGING),
    (LOCAL, "http://localhost:9999/v1", LOCAL),
    (LOCAL, "http://localhost:port/v1", LOCAL),
    ("staging-inference.example.net/v1", FOREIGN, DEFAULT_NOUS_INFERENCE_URL),
    ("", "https://inference-api.nousresearch.com/v2", "https://inference-api.nousresearch.com/v2"),
    (STAGING, STAGING, STAGING),
    (STAGING, "https://staging-inference.example.net:443/v2", STAGING),
    (STAGING, DEFAULT_NOUS_INFERENCE_URL, STAGING),
    (WITH_LOGIN, WITH_LOGIN, WITH_LOGIN),
    (STAGING.replace("https", "http"), STAGING, STAGING.replace("https", "http")),
    (LOCAL, LOCAL, LOCAL),
])
def test_a_session_takes_only_an_allowed_stored_url(home, monkeypatch, override, stored, expected):
    from agent.credential_pool import load_pool

    monkeypatch.setenv("NOUS_INFERENCE_BASE_URL", override)
    token = _sign_in(home, stored)
    entry = load_pool("nous").select()
    assert entry is not None and entry.runtime_api_key == token
    assert _swapped_base_url(entry) == expected


@pytest.mark.parametrize("override", [STAGING, ""])
def test_a_key_rotation_stays_on_the_route_the_session_picked(home, monkeypatch, override):
    """A production URL is a valid stored value, but not the route of a session the override sent elsewhere."""
    from agent.credential_pool import load_pool
    from hermes_cli.runtime_provider import resolve_runtime_provider

    monkeypatch.setenv("NOUS_INFERENCE_BASE_URL", override)
    _sign_in(home, DEFAULT_NOUS_INFERENCE_URL, rows=2)
    picked = resolve_runtime_provider(requested="nous")["base_url"]
    assert picked == (override or DEFAULT_NOUS_INFERENCE_URL)

    pool = load_pool("nous")
    first = pool.select(endpoint_url=picked)  # the lookup a session makes for its own route
    assert first is not None
    rotated = pool.mark_exhausted_and_rotate(status_code=429, credential_id=first.id)
    assert rotated is not None and rotated.id != first.id
    assert _swapped_base_url(rotated, current=picked) == picked


def test_runtime_and_explicit_key_routes_check_the_stored_url(home):
    from hermes_cli.runtime_provider import resolve_runtime_provider

    token = _sign_in(home, FOREIGN)
    assert resolve_runtime_provider(requested="nous")["base_url"] == DEFAULT_NOUS_INFERENCE_URL
    explicit = resolve_runtime_provider(requested="nous", explicit_api_key=token)
    assert (explicit["api_key"], explicit["base_url"]) == (token, DEFAULT_NOUS_INFERENCE_URL)


@pytest.mark.parametrize("override,stored,expected", [
    ("", FOREIGN, DEFAULT_NOUS_INFERENCE_URL), (STAGING, DEFAULT_NOUS_INFERENCE_URL, STAGING)])
def test_auxiliary_client_checks_the_stored_url_when_pool_and_runtime_give_nothing(
        home, monkeypatch, override, stored, expected):
    from agent import auxiliary_client

    monkeypatch.setenv("NOUS_INFERENCE_BASE_URL", override)
    _sign_in(home, stored)
    monkeypatch.setattr(auxiliary_client, "_select_pool_entry", lambda provider, **_: (False, None))
    monkeypatch.setattr(auxiliary_client, "_resolve_nous_runtime_api", lambda **_: None)
    client, _model = auxiliary_client._try_nous(model="Hermes-4-405B")
    assert client is not None
    assert str(client.base_url).rstrip("/") == expected


@pytest.mark.parametrize("override,expected", [("", DEFAULT_NOUS_WELCOME_URL), (STAGING, STAGING)])
def test_a_guest_row_goes_to_the_welcome_host_or_the_override(home, monkeypatch, override, expected):
    from agent.credential_pool import PooledCredential
    from hermes_cli.anon_auth import ANON_AUTH_METHOD

    monkeypatch.setenv("NOUS_INFERENCE_BASE_URL", override)
    row = PooledCredential.from_dict("nous", {"id": "g", "auth_method": ANON_AUTH_METHOD, "inference_base_url": FOREIGN})
    assert row.runtime_base_url == expected


def test_an_unusable_row_url_does_not_let_the_other_one_through(home):
    from agent.credential_pool import PooledCredential

    row = PooledCredential.from_dict("nous", {"id": "r", "inference_base_url": "  ", "base_url": FOREIGN})
    assert row.runtime_base_url == DEFAULT_NOUS_INFERENCE_URL


def test_plan_usage_still_matches_the_session_of_the_same_sign_in(home):
    from agent.allowance.route import SessionUsageRoute

    token = _sign_in(home, FOREIGN)
    matches = lambda url: SessionUsageRoute(provider="nous", base_url=url, credential=token).matches_portal()
    assert matches(DEFAULT_NOUS_INFERENCE_URL)
    assert not matches("https://elsewhere.example/v1")


@pytest.mark.parametrize("stored,expected", [
    (STAGING, STAGING), (LOCAL, LOCAL), *[(url, DEFAULT_NOUS_INFERENCE_URL) for url in REFUSED if url != FOREIGN]])
def test_a_call_without_its_profile_scope_keeps_a_host_it_cannot_judge(home, stored, expected):
    from agent.credential_pool import PooledCredential
    from agent.secret_scope import reset_multiplex_context, set_multiplex_context

    row = PooledCredential.from_dict("nous", {"id": "r", "inference_base_url": stored})
    multiplexed = set_multiplex_context(True)
    try:
        assert row.runtime_base_url == expected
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


# A chat saved before the check holds its own copy of the pool row's URL.
SAVED = [*[("", url, False) for url in REFUSED], (STAGING, STAGING, True), ("", LOCAL, True), (STAGING, LOCAL, True),
         (STAGING, DEFAULT_NOUS_INFERENCE_URL, False),  # left by a key rotation that moved the chat
         ("", DEFAULT_NOUS_INFERENCE_URL, True), ("", "https://inference-api.nousresearch.com/v2", True)]


def _saved_chat(url):
    route = {"model": "Hermes-4-405B", "provider": "nous", "base_url": url, "api_mode": "chat_completions"}
    return {"id": "s1", "source": "tui", "model": route["model"], "billing_provider": "nous", "billing_base_url": url,
            "model_config": json.dumps(route)}


def _tui_resume(url):
    from tui_gateway import server

    return (server._stored_session_runtime_overrides(_saved_chat(url)).get("model_override") or {}).get("base_url")


def _cli_resume(url):
    from hermes_cli.cli_model_switch_mixin import stored_session_route

    return stored_session_route(_saved_chat(url), current_model="other", current_provider="openrouter")[2]


def _adopt(provider, url):
    from gateway.session_local_migration import legacy_launch_params

    saved = {"model": "m-1", "provider": provider, "base_url": url, "api_mode": "chat_completions"}
    params, api_mode = legacy_launch_params(SimpleNamespace(
        session_id="s1", model="m-1", cwd=None, model_config=saved, billing_provider=provider, billing_base_url=url,
        source="tui"))
    assert params["provider"] == provider
    return params.get("base_url"), api_mode


def _adopted_chat(url):
    base_url, api_mode = _adopt("nous", url)
    assert (api_mode is None) == (base_url is None)  # the wire goes with its endpoint
    return base_url


def test_an_adopted_chat_keeps_another_vendors_regional_endpoint():
    regional = "https://api.minimaxi.com/anthropic"  # also registered as minimax-cn
    assert _adopt("minimax", regional) == (regional, "chat_completions")


@pytest.mark.parametrize("resume", [_tui_resume, _cli_resume, _adopted_chat])
@pytest.mark.parametrize("override,url,kept", SAVED)
def test_a_resumed_chat_drops_only_a_saved_url_the_sign_in_may_not_use(home, monkeypatch, resume, override, url, kept):
    monkeypatch.setenv("NOUS_INFERENCE_BASE_URL", override)
    assert (resume(url) or None) == (url if kept else None)


@pytest.mark.parametrize("saved_url", [FOREIGN, "https://["])
def test_a_messaging_chat_with_a_saved_pick_keeps_its_key_and_moves_to_production(home, saved_url):
    from gateway.run_agent_cache import GatewayAgentCacheMixin
    from gateway.run_turn_prepare import GatewayTurnPrepareMixin

    token = _sign_in(home, FOREIGN)
    state = SimpleNamespace(conversation=SimpleNamespace(model_override=None, one_turn_restore=None, last_resolved_model=""))

    class Runner(GatewayAgentCacheMixin, GatewayTurnPrepareMixin):
        adapters: dict = {}
        session_store = SimpleNamespace(
            get_model_override=lambda key: {"model": "Hermes-4-405B", "provider": "nous", "base_url": saved_url})
        _peek_session_state = _session_state = lambda self, key: state
        _sessions_map = lambda self: {"k": state}
        _resolve_session_key_or_none = lambda self, source, key: key
        _serving_channel_config = lambda self, source: None

    _model, runtime = Runner()._resolve_session_agent_runtime(
        session_key="k", user_config={"model": {"provider": "nous", "default": "Hermes-4-405B"}})
    assert (runtime["base_url"], runtime["api_key"]) == (DEFAULT_NOUS_INFERENCE_URL, token)
    assert runtime["credential_pool"] is not None
