"""An automatic compression route can draw a different pool login than the chat."""

import json
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import agent.auxiliary_client as aux
from agent.credential_pool import load_pool
from agent.runtime_scope import bind_profile_scope
from hermes_cli.auth import DEFAULT_CODEX_BASE_URL
from tests.agent.test_credential_pool_codex_singleton_isolation import _iso, _jwt, _write_store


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
            error = RuntimeError("Error code: 429 - The usage limit has been reached")
            error.status_code = 429
            error.body = {"error": {"type": "usage_limit_reached", "message": "The usage limit has been reached", "resets_at": int(now) + 3600}}
            raise error
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=summary(), tool_calls=None), finish_reason="stop")])

    monkeypatch.setattr(aux, "_relay_sync_completion", send)
    return first, sent, spent


def _summarize(chat_key):
    return aux.call_llm(task="compression", messages=[{"role": "user", "content": "hi"}], main_runtime={
        "provider": "openai-codex", "model": "gpt-5", "base_url": DEFAULT_CODEX_BASE_URL, "api_key": chat_key, "api_mode": "codex_responses"})


@pytest.mark.parametrize("turns", [0, 1], ids=["one-login", "other-login"])
def test_auto_route_leaves_a_login_that_reached_its_limit(turns, monkeypatch, tmp_path):
    """An ``auto`` client is cached under ``auto`` and keyed on the chat's login, but Codex builds it with the pool's next pick.
    When that login ran out, rotation dropped only ``openai-codex`` clients: the retry sent the spent login again."""
    first, sent, spent = _compression_route(monkeypatch, tmp_path, "round_robin", lambda: "summary")

    for _ in range(turns):  # another session's turn moves round_robin on
        load_pool("openai-codex").select()
    _summarize(first)
    spent.add(sent[-1])
    del sent[:]

    assert _summarize(first).choices[0].message.content == "summary"
    assert sent[-1] not in spent
    del sent[:]
    _summarize(first)
    assert not spent & set(sent), "a later call went back to the spent login"


def test_auto_route_evicts_the_retry_client_after_a_second_limit(monkeypatch, tmp_path):
    """Two logins run out in one call. The retry cached the second login's client under ``auto`` too, so the second
    rotation has to drop it: otherwise the next call opens with a login already known to be spent."""
    first, sent, spent = _compression_route(monkeypatch, tmp_path, "fill_first", lambda: "summary")
    pool = load_pool("openai-codex")
    _, second = pool.entries()
    third = _jwt("third", "third", time.time() + 7200)
    pool.add_entry(replace(second, id="third", label="third", access_token=third, refresh_token="rt-3"))
    spent.update((first, second.runtime_api_key))

    # The chat stays on the healthy login, so the cache key is the same for both calls.
    with pytest.raises(RuntimeError, match="429 - The usage limit has been reached"):
        _summarize(third)
    assert list(dict.fromkeys(sent)) == [first, second.runtime_api_key]  # a key may be retried before the pool rotates

    sent.clear()
    assert _summarize(third).choices[0].message.content == "summary"
    assert sent == [third], "the next call went back to a spent login"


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


def test_three_login_pool_with_two_consecutive_quota_refusals(monkeypatch, tmp_path):
    """Three logins, two consecutive quota refusals. The retry after the first refusal must evict that login's client;
    the second refusal tests the new eviction at :7510–7511: a spent login's ``auto`` client is dropped so the next
    call opens with a healthy one."""
    first, sent, spent = _compression_route(monkeypatch, tmp_path, "fill_first", lambda: "summary")
    pool = load_pool("openai-codex")
    _, second = pool.entries()
    third = _jwt("third", "third", time.time() + 7200)
    pool.add_entry(replace(second, id="third", label="third", access_token=third, refresh_token="rt-3"))
    spent.update((first, second.runtime_api_key))

    # First refusal: the chat stays on the healthy login.
    with pytest.raises(RuntimeError, match="429 - The usage limit has been reached"):
        _summarize(third)
    assert list(dict.fromkeys(sent)) == [first, second.runtime_api_key]

    sent.clear()
    # Second refusal: the retry client is evicted so the next call avoids it.
    with pytest.raises(RuntimeError, match="429 - The usage limit has been reached"):
        _summarize(third)
    assert list(dict.fromkeys(sent)) == [first, second.runtime_api_key]

    sent.clear()
    # Third call: only the healthy login remains.
    assert _summarize(third).choices[0].message.content == "summary"
    assert sent == [third], "the next call went back to a spent login"
