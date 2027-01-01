"""Concurrent writers of ``context_length_cache.yaml`` (race audit lostupdate-7).

Every agent (CLI, gateway sessions, cron jobs, subagents) persists probed context windows with a
load -> mutate -> write cycle; an unserialized pair rewrites a stale snapshot and drops the other
writer's entry, so the next session re-probes or overflows its context on the first call.
"""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import agent.model_metadata as mm
from agent.compaction.context_compressor import ContextCompressor
from agent.turn_overflow import _adopt_provider_context_limit
from agent.turn_usage import record_response_usage
from tests.lock_contention import watch_file_lock_contention
from tests.waiting import wait_until


@pytest.mark.parametrize("model", ["grok-4.7", "gpt-5.6", "claude-haiku-5-5"])
def test_limit_stated_by_the_provider_is_kept_for_the_next_session(monkeypatch, model):
    """The rule that drops family defaults saved by older builds must not drop a limit the provider stated:
    each new session would resolve the full vendor window and overflow again."""
    url = "https://relay.example/v1"
    monkeypatch.setattr(mm, "fetch_endpoint_model_metadata", lambda *a, **k: {model: {}})
    monkeypatch.setattr(mm, "_query_ollama_api_show", lambda *a, **k: None)
    vendor_window = mm.get_model_context_length(model, base_url=url, provider="custom")
    agent = SimpleNamespace(
        model=model, base_url=url, provider="custom", api_key="", api_mode="chat_completions", log_prefix="",
        context_compressor=ContextCompressor(model=model, config_context_length=vendor_window, quiet_mode=True),
        _buffer_vprint=lambda *a: None,
    )
    state = SimpleNamespace(agent=agent, approx_tokens=150_000, request_tokens=lambda: 150_000)
    assert _adopt_provider_context_limit(state, "maximum context length is 96000 tokens", vendor_window) == 96_000

    for _ in range(2):
        assert ContextCompressor(model=model, base_url=url, provider="custom", quiet_mode=True).context_length == 96_000

    # The same number without a provider behind it is still treated as an older build's leftover.
    mm.save_context_length(model, url, 96_000)
    assert mm.get_model_context_length(model, base_url=url, provider="custom") == vendor_window


@pytest.mark.parametrize("first_write_fails", [True, False])
def test_delayed_save_only_retries_what_the_provider_stated(monkeypatch, first_write_fails):
    """When the first write fails, the next answered request saves the limit again. By then the session may run
    another model or window, which no provider stated. After a successful write there is nothing to retry, and a
    newer value must stay."""
    url, other = "https://relay.example/v1", "https://fallback.example/v1"
    compressor = ContextCompressor(model="grok-4.7", base_url=url, provider="custom", config_context_length=500_000, quiet_mode=True)
    agent = SimpleNamespace(
        model="grok-4.7", base_url=url, provider="custom", api_key="", api_mode="chat_completions", log_prefix="",
        context_compressor=compressor, _buffer_vprint=lambda *a: None, _safe_print=lambda *a: None, client=None,
        _session_db=None, verbose_logging=False, quiet_mode=True, session_api_calls=0, session_estimated_cost_usd=0,
        _usage_anchor=None,
    )
    for name in ("prompt", "completion", "total", "input", "output", "cache_read", "cache_write", "reasoning"):
        setattr(agent, f"session_{name}_tokens", 0)
    state = SimpleNamespace(agent=agent, approx_tokens=150_000, request_tokens=lambda: 150_000)
    with monkeypatch.context() as first_write:
        if first_write_fails:
            first_write.setattr(mm, "_write_context_cache", Mock(side_effect=OSError("disk full")))
        assert _adopt_provider_context_limit(state, "maximum context length is 96000 tokens", 500_000) == 96_000
    assert mm.get_cached_context_length("grok-4.7", url) == (None if first_write_fails else 96_000)
    if not first_write_fails:
        mm.save_context_length("grok-4.7", url, 300_000)

    agent.model, agent.base_url = "gpt-5.6", other
    compressor.update_model(model="gpt-5.6", context_length=128_000, base_url=other, provider="custom")
    record_response_usage(
        agent, SimpleNamespace(usage={"input_tokens": 100, "output_tokens": 5}), messages=[{"role": "user", "content": "hi"}],
        api_call_count=1, api_duration=0.1, compression_attempts=0, max_compression_attempts=3)

    assert mm.get_cached_context_length("gpt-5.6", other) is None
    assert mm.get_cached_context_length("grok-4.7", url, provider_confirmed=True) == (96_000 if first_write_fails else None)
    assert mm.get_cached_context_length("grok-4.7", url) == (96_000 if first_write_fails else 300_000)


@pytest.mark.parametrize("first_writer", ["save", "invalidate"])
def test_concurrent_cache_writers_keep_each_others_entries(monkeypatch, first_writer):
    contended = watch_file_lock_contention(monkeypatch)
    mm.save_context_length("model-a", "https://a.example/v1", 200_000)
    real_load = mm._load_context_cache_document
    loaded = threading.Event()
    other_saved = threading.Event()

    def parked_load():
        document = real_load()
        if threading.current_thread().name == "first-writer":
            loaded.set()
            # Unserialized writers let the other agent save here; serialized ones are seen
            # blocking on the cache lock instead.
            wait_until(lambda: other_saved.is_set() or contended.is_set(),
                       what="the other agent saved or blocked on the cache lock")
        return document

    monkeypatch.setattr(mm, "_load_context_cache_document", parked_load)
    if first_writer == "save":
        action = lambda: mm.save_context_length("model-a", "https://a.example/v1", 128_000)
        expected_a = 128_000
    else:
        action = lambda: mm._invalidate_cached_context_length("model-a", "https://a.example/v1")
        expected_a = None
    worker = threading.Thread(target=action, name="first-writer")
    worker.start()
    assert loaded.wait(timeout=5)
    mm.save_context_length("model-b", "https://b.example/v1", 64_000)
    other_saved.set()
    worker.join(timeout=10)
    assert not worker.is_alive()

    assert mm.get_cached_context_length("model-b", "https://b.example/v1") == 64_000
    assert mm.get_cached_context_length("model-a", "https://a.example/v1") == expected_a


def test_invalidation_evicts_in_process_probe_caches_when_the_lock_is_unavailable(monkeypatch):
    """Only the file update needs the cross-process lock: a stale in-process probe result must be
    dropped even when that lock cannot be taken, or the next resolution reuses it for its TTL."""
    import contextlib

    import hermes_cli.auth as auth_module
    from hermes_constants import hermes_home_key

    base_url = "https://a.example/v1"
    mm._LOCAL_CTX_PROBE_CACHE[("model-a", base_url)] = (200_000, 0.0)
    mm._LOCAL_CTX_PROBE_CACHE[("ollama_show", "model-a", base_url)] = (200_000, 0.0)
    mm._BEDROCK_PROBE_FAILURE_CACHE[(hermes_home_key(), base_url, "model-a", "us-east-1")] = 0.0

    @contextlib.contextmanager
    def wedged_lock(*_args, **_kwargs):
        raise TimeoutError("Timed out waiting for the context length cache lock")
        yield

    monkeypatch.setattr(auth_module, "_file_lock", wedged_lock)

    mm._invalidate_cached_context_length("model-a", base_url)

    assert ("model-a", base_url) not in mm._LOCAL_CTX_PROBE_CACHE
    assert ("ollama_show", "model-a", base_url) not in mm._LOCAL_CTX_PROBE_CACHE
    assert not [k for k in mm._BEDROCK_PROBE_FAILURE_CACHE if k[1:3] == (base_url, "model-a")]
