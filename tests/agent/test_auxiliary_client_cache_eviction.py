"""Auxiliary cache eviction by provider (#113022) and by failed client on auto routes."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import openai
import pytest

import agent.auxiliary_client as aux
from agent.credential_pool import PooledCredential, load_pool
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tests.fakes.providers.openai_responses import Message, Turn, turn_events


def _cache_entry() -> tuple[MagicMock, str, None]:
    return (MagicMock(), "test-model", None)


def test_evict_cached_clients_matches_provider_after_profile_home_key(monkeypatch):
    """OAuth rotation must evict both sync and async entries for its provider."""
    anthropic_sync = _cache_entry()
    anthropic_async = _cache_entry()
    other_provider = _cache_entry()
    sync_key = aux._client_cache_key("anthropic", async_mode=False)
    async_key = aux._client_cache_key("anthropic", async_mode=True)
    other_key = aux._client_cache_key("openai-codex", async_mode=False)
    monkeypatch.setattr(aux, "_client_cache", {
        sync_key: anthropic_sync,
        async_key: anthropic_async,
        other_key: other_provider,
    })

    aux._evict_cached_clients("anthropic")

    assert sync_key not in aux._client_cache
    assert async_key not in aux._client_cache
    assert other_key in aux._client_cache
    other_provider[0].close.assert_not_called()


def test_evict_cached_clients_is_scoped_to_the_calling_profile(monkeypatch, tmp_path):
    """A rotation in profile A must not drop profile B's client for the same provider."""
    key_a = aux._client_cache_key("anthropic", async_mode=False)
    token = set_hermes_home_override(tmp_path / "profiles" / "b")
    try:
        key_b = aux._client_cache_key("anthropic", async_mode=False)
    finally:
        reset_hermes_home_override(token)
    assert key_a[0] != key_b[0]
    monkeypatch.setattr(aux, "_client_cache", {key_a: _cache_entry(), key_b: _cache_entry()})

    aux._evict_cached_clients("anthropic")

    assert key_a not in aux._client_cache
    assert key_b in aux._client_cache


def test_evict_cached_clients_does_not_close_possibly_in_flight_client(monkeypatch):
    """Eviction pops the entry; a concurrent caller mid-request must not get a closed client."""
    entry = _cache_entry()
    key = aux._client_cache_key("anthropic", async_mode=False)
    monkeypatch.setattr(aux, "_client_cache", {key: entry})

    aux._evict_cached_clients("anthropic")

    assert key not in aux._client_cache
    entry[0].close.assert_not_called()


def test_pool_rotation_evicts_client_built_with_revoked_credential(monkeypatch):
    """A 401 pool rotation drops the old provider client before retry/fallback."""
    stale_entry = _cache_entry()
    stale_key = aux._client_cache_key("anthropic", async_mode=False)
    monkeypatch.setattr(aux, "_client_cache", {stale_key: stale_entry})

    pool = MagicMock()
    pool.has_credentials.return_value = True
    pool.try_refresh_current.return_value = None
    pool.mark_exhausted_and_rotate.return_value = SimpleNamespace(id="fresh-oauth-entry")
    auth_error = Exception("revoked OAuth token")
    auth_error.status_code = 401

    with patch("agent.auxiliary_client.load_pool", return_value=pool):
        assert aux._recover_provider_pool("anthropic", auth_error, failed_api_key="revoked-token") is True

    assert stale_key not in aux._client_cache
    pool.mark_exhausted_and_rotate.assert_called_once()


@pytest.fixture(params=["sync", "async"])
def call_aux(request):
    if request.param == "sync":
        yield aux.call_llm
    else:
        # A new event loop would evict the cached client independently of the rotation.
        with asyncio.Runner() as runner:
            yield lambda **kwargs: runner.run(aux.async_call_llm(**kwargs))


def _codex_compression(monkeypatch, *logins):
    """The auto cache follows the chat login, but Codex selects the first available pool row."""
    pool = load_pool("openai-codex")
    for priority, login in enumerate(logins):
        pool.add_entry(PooledCredential(
            provider="openai-codex", id=login, label=login, priority=priority,
            auth_type="oauth", source="manual", access_token=f"token-{login}"))
    sent = []

    def respond(request):
        credential = request.headers["authorization"]
        sent.append(credential)
        if credential == "Bearer token-aux":
            return httpx.Response(429, json={"error": {"type": "usage_limit_reached", "message": "usage limit reached"}})
        if credential == "Bearer token-retry":
            return httpx.Response(429, json={"error": {"message": "Rate limit exceeded"}})
        events = turn_events(Turn([Message("summary")]))
        stream = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=stream)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", httpx.MockTransport(respond).handle_request)
    runtime = {"provider": "openai-codex", "model": "gpt-5.4", "api_key": "token-chat"}
    kwargs = dict(task="compression", main_runtime=runtime, messages=[{"role": "user", "content": "hi"}])
    return kwargs, sent


def test_auto_codex_retry_uses_rotated_login_with_unchanged_chat_login(monkeypatch, call_aux):
    kwargs, sent = _codex_compression(monkeypatch, "aux", "chat")
    result = call_aux(**kwargs)

    assert sent == ["Bearer token-aux", "Bearer token-chat"]
    assert result.choices[0].message.content == "summary"


def test_second_rotation_drops_the_failed_retry_before_next_compression(monkeypatch, call_aux):
    kwargs, sent = _codex_compression(monkeypatch, "aux", "retry", "chat")
    with pytest.raises(openai.RateLimitError):
        call_aux(**kwargs)
    assert sent == ["Bearer token-aux", "Bearer token-retry"]

    result = call_aux(**kwargs)
    assert sent[2:] == ["Bearer token-chat"]
    assert result.choices[0].message.content == "summary"
