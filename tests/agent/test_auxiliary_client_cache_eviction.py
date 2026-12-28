"""Regression coverage for provider-scoped auxiliary cache eviction (#113022)."""

import json
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import agent.auxiliary_client as aux
from agent.credential_pool import load_pool
from agent.runtime_scope import bind_profile_scope
from hermes_cli.auth import DEFAULT_CODEX_BASE_URL
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tests.agent.test_credential_pool_codex_singleton_isolation import _iso, _jwt, _write_store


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


def _compression_route(monkeypatch, tmp_path, strategy, summary):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_CODEX_BASE_URL", raising=False)
    monkeypatch.setattr(aux, "_client_cache", {})
    now = time.time()
    first, second = (_jwt(name, name, now + 7200) for name in ("first", "second"))
    _write_store(tmp_path, {"access_token": first, "refresh_token": "rt-1"}, _iso(now), {"access_token": second, "refresh_token": "rt-2"})
    (tmp_path / "config.yaml").write_text(json.dumps({
        "model": {"provider": "openai-codex", "default": "gpt-5"}, "credential_pool_strategies": {"openai-codex": strategy}}), encoding="utf-8")
    sent, spent = [], set()

    def send(client, kwargs, **_route):
        sent.append(client.api_key)
        if client.api_key in spent:
            error = Exception("Error code: 429 - The usage limit has been reached")
            error.status_code = 429
            error.body = {"error": {"type": "usage_limit_reached", "message": "The usage limit has been reached", "resets_at": int(now) + 3600}}
            raise error
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=summary(), tool_calls=None), finish_reason="stop")])

    monkeypatch.setattr(aux, "_relay_sync_completion", send)
    return first, sent, spent


@pytest.mark.parametrize("turns", [0, 1], ids=["one-login", "other-login"])
def test_auto_route_leaves_a_login_that_reached_its_limit(turns, monkeypatch, tmp_path):
    """An ``auto`` client is cached under ``auto`` and keyed on the chat's login, but Codex builds it with the pool's next pick.
    When that login ran out, rotation dropped only ``openai-codex`` clients: the retry sent the spent login again."""
    first, sent, spent = _compression_route(monkeypatch, tmp_path, "round_robin", lambda: "summary")

    def summarize():
        return aux.call_llm(task="compression", messages=[{"role": "user", "content": "hi"}], main_runtime={
            "provider": "openai-codex", "model": "gpt-5", "base_url": DEFAULT_CODEX_BASE_URL, "api_key": first, "api_mode": "codex_responses"})

    for _ in range(turns):  # another session's turn moves round_robin on
        load_pool("openai-codex").select()
    summarize()
    spent.add(sent[-1])
    del sent[:]

    assert summarize().choices[0].message.content == "summary"
    assert sent[-1] not in spent
    del sent[:]
    summarize()
    assert not spent & set(sent), "a later call went back to the spent login"


@pytest.mark.parametrize("strategy", ["round_robin", "fill_first"])
def test_compaction_keeps_the_generated_summary_after_rotation(strategy, monkeypatch, tmp_path, request):
    """A completed compaction can still lose its summary: check the saved text, not just the retry."""
    from agent.context_compressor import ContextCompressor

    def summary():
        return f"## Goal\nHandoff {turn}\n" + "\n".join(f"- Preserve decision {i} for the next turn." for i in range(25))

    _, sent, spent = _compression_route(monkeypatch, tmp_path, strategy, summary)
    pool = load_pool("openai-codex")
    if strategy == "fill_first":
        # A sibling already holds the first login. Chat leases the second; auto still prefers the first.
        sibling = pool.acquire_lease()
        assert sibling
        request.addfinalizer(lambda: pool.release_lease(sibling))
        chat = pool.acquire_lease()
        assert chat and chat != sibling
        request.addfinalizer(lambda: pool.release_lease(chat))
        entry = next(e for e in pool.entries() if e.id == chat)
    else:
        entry = pool.select()  # auto will take the next pick
    compressor = ContextCompressor(model="gpt-5", provider="openai-codex", api_key=entry.runtime_api_key,
                                   base_url=DEFAULT_CODEX_BASE_URL, api_mode="codex_responses", quiet_mode=True)
    for turn in (1, 2, 3):
        sent.clear()
        history = [{"role": role, "content": f"Turn {turn}, item {i}: " + "project notes " * 200}
                   for i in range(70) for role in ("user", "assistant")]
        result = compressor.compress(history, current_tokens=190_000, force=True)
        assert any(f"Handoff {turn}" in m["content"] for m in result)
        if turn == 1:
            assert sent[-1] != entry.runtime_api_key
            spent.add(sent[-1])
        elif turn == 2:
            assert sent[0] in spent and sent[-1] not in spent
        else:
            assert sent and spent.isdisjoint(sent)


@pytest.mark.parametrize("eviction", ["same-route", "other-provider", "other-profile"])
def test_late_build_cannot_undo_route_eviction(eviction, monkeypatch, tmp_path):
    """Evict after a cache miss has picked its client but before it can publish it."""
    monkeypatch.setattr(aux, "_client_cache", {})
    first, fresh = MagicMock(), MagicMock()
    clients = iter((first, fresh))

    def build(*args, **kwargs):
        client = next(clients)
        if client is first:  # deterministic interleaving, no sleeps or racing threads
            if eviction == "other-profile":
                with bind_profile_scope(tmp_path / "profiles" / "b", hydrate_secrets=False):
                    aux._evict_cached_clients("auto")
            else:
                aux._evict_cached_clients("anthropic" if eviction == "other-provider" else "auto")
        return client, "test-model"

    monkeypatch.setattr(aux, "resolve_provider_client", build)
    assert aux._get_cached_client("auto", task="compression")[0] is first
    expected = fresh if eviction == "same-route" else first
    for _ in range(2):  # the next lookup and a warm hit
        assert aux._get_cached_client("auto", task="compression")[0] is expected
    first.close.assert_not_called()
