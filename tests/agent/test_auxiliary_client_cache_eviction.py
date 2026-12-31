"""Regression coverage for provider-scoped auxiliary cache eviction (#113022)."""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import agent.auxiliary_client as aux
from hermes_constants import reset_hermes_home_override, set_hermes_home_override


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


@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("state", ["closed-cached", "closed-evicted", "open", "closed-replaced"])
def test_codex_retry_replaces_timed_out_client(monkeypatch, async_mode, state):
    cache = {}
    created = []
    attempts = []

    class ResponsesClient:
        api_key = "test-key"
        base_url = "https://chatgpt.com/backend-api/codex"
        closed = False

        def __init__(self):
            self.responses = SimpleNamespace(create=self.create)

        def is_closed(self):
            return self.closed

        def close(self):
            self.closed = True

        def create(self, **kwargs):
            assert not self.closed, "retried with a closed Codex client"
            attempts.append(self)
            if len(attempts) == 1:
                if state != "open":
                    self.close()
                if state == "closed-evicted":
                    cache.clear()
                elif state == "closed-replaced":
                    key, (_, model, loop) = next(iter(cache.items()))
                    cache[key] = (wrap(replacement, model), model, loop)
                raise TimeoutError(
                    "Codex auxiliary Responses stream produced no output within 1.0s "
                    "(no-progress timeout, 1.0s elapsed)"
                )
            return SimpleNamespace(
                output=[SimpleNamespace(type="message", content=[
                    SimpleNamespace(type="output_text", text="summary"),
                ])],
                status="completed", usage=None,
            )

    def wrap(client, model):
        sync = aux.CodexAuxiliaryClient(client, model)
        return aux.AsyncCodexAuxiliaryClient(sync) if async_mode else sync

    def resolve(provider, model, async_mode, **kwargs):
        assert provider == "openai-codex"
        created.append(ResponsesClient())
        return wrap(created[-1], model), model

    replacement = ResponsesClient() if state == "closed-replaced" else None
    monkeypatch.setattr(aux, "_client_cache", cache)
    monkeypatch.setattr(aux, "resolve_provider_client", resolve)
    monkeypatch.setattr(aux, "_TRANSIENT_RETRY_BACKOFF_BASE", 0)
    kwargs = dict(task="compression", provider="openai-codex", model="gpt-5.5", api_key="test-key",
                  messages=[{"role": "user", "content": "summarize"}])
    result = asyncio.run(aux.async_call_llm(**kwargs)) if async_mode else aux.call_llm(**kwargs)

    assert result.choices[0].message.content == "summary"
    assert len(created) == (2 if state in {"closed-cached", "closed-evicted"} else 1)
    expected_retry = replacement if state == "closed-replaced" else created[-1]
    assert attempts == [created[0], expected_retry]
    assert next(iter(cache.values()))[0]._real_client is expected_retry
