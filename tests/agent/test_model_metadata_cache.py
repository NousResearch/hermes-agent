"""Concurrent writers of ``context_length_cache.yaml`` (race audit lostupdate-7).

Every agent (CLI, gateway sessions, cron jobs, subagents) persists probed context windows with a
load -> mutate -> write cycle; an unserialized pair rewrites a stale snapshot and drops the other
writer's entry, so the next session re-probes or overflows its context on the first call.
"""

import threading

import pytest

import agent.model_metadata as mm
from tests.lock_contention import watch_file_lock_contention
from tests.waiting import wait_until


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


def test_invalidation_evicts_only_the_asking_credentials_probe(monkeypatch):
    """Only the file update needs the cross-process lock: the invalidated probe result must be dropped
    even when that lock cannot be taken, or the next resolution reuses it for its TTL. A sibling
    credential's probe answers a different key, so it is not stale and stays (#181569)."""
    import contextlib

    import hermes_cli.auth as auth_module
    from hermes_constants import hermes_home_key

    base_url = "http://127.0.0.1:8080/v1"
    memo_key = mm.local_probe_memo_key
    stale = {kind: memo_key(kind, "model-a", base_url, "stale-credential") for kind in ("local", "ollama_show")}
    live = {kind: memo_key(kind, "model-a", base_url, "live-credential") for kind in ("local", "ollama_show")}
    for key in (*stale.values(), *live.values()):
        mm._LOCAL_CTX_PROBE_CACHE[key] = (65_536, 0.0)
    mm._LOCAL_CTX_PROBE_CACHE[memo_key("local", "model-a", base_url)] = (200_000, 0.0)
    mm._LOCAL_CTX_PROBE_CACHE[memo_key("local", "model-b", base_url, "stale-credential")] = (32_768, 0.0)
    mm._BEDROCK_PROBE_FAILURE_CACHE[(hermes_home_key(), base_url, "model-a", "us-east-1")] = 0.0

    @contextlib.contextmanager
    def wedged_lock(*_args, **_kwargs):
        raise TimeoutError("Timed out waiting for the context length cache lock")
        yield

    monkeypatch.setattr(auth_module, "_file_lock", wedged_lock)

    mm._invalidate_cached_context_length("model-a", base_url, api_key="stale-credential")

    for key in stale.values():
        assert key not in mm._LOCAL_CTX_PROBE_CACHE
    for key in live.values():
        assert key in mm._LOCAL_CTX_PROBE_CACHE  # another credential's window is not stale
    assert memo_key("local", "model-a", base_url) in mm._LOCAL_CTX_PROBE_CACHE  # nor the keyless probe
    assert memo_key("local", "model-b", base_url, "stale-credential") in mm._LOCAL_CTX_PROBE_CACHE
    assert not [k for k in mm._BEDROCK_PROBE_FAILURE_CACHE if k[1:3] == (base_url, "model-a")]



def test_provider_learned_limit_is_saved_for_the_credential_that_hit_it():
    """Overflow and usage adoption write a provider-confirmed window: a local endpoint's row belongs
    to the session's own credential, or the write lands under another one's window (#181569)."""
    import agent.model_metadata as mm

    base_url = "http://127.0.0.1:8080/v1"
    mm.save_provider_context_length("model-a", base_url, 131_072, "custom", api_key="key-a")
    mm.save_provider_context_length("model-a", base_url, 65_536, "custom", api_key="key-b")

    assert mm.get_cached_context_length("model-a", base_url, api_key="key-a") == 131_072
    assert mm.get_cached_context_length("model-a", base_url, api_key="key-b") == 65_536
    assert mm.get_cached_context_length("model-a", base_url) is None  # no keyless row was written

    def key_from_vault() -> str:  # a credential no other process can address by its identity
        return "secret"

    mm.save_provider_context_length("model-a", base_url, 32_768, "custom", api_key=key_from_vault)
    assert len([row for row in mm._load_context_cache() if row.startswith("model-a@")]) == 2  # key-A, key-B
    assert mm.get_cached_context_length("model-a", base_url, api_key=key_from_vault) is None


def test_invalidation_on_a_hosted_url_evicts_every_credentials_ollama_probe():
    """A hosted endpoint keeps one shared cache row, so dropping it must drop every credential's
    ``/api/show`` probe too — the local-endpoint rule (only the asking credential) does not apply."""
    import agent.model_metadata as mm

    base_url = "https://a.example/v1"
    keyed = mm.local_probe_memo_key("ollama_show", "m", base_url, "key-a")
    keyless = mm.local_probe_memo_key("ollama_show", "m", base_url)
    elsewhere = mm.local_probe_memo_key("ollama_show", "m", "https://b.example/v1", "key-a")
    for key in (keyed, keyless, elsewhere):
        mm._LOCAL_CTX_PROBE_CACHE[key] = (128_000, 0.0)

    mm._invalidate_cached_context_length("m", base_url)

    assert keyed not in mm._LOCAL_CTX_PROBE_CACHE
    assert keyless not in mm._LOCAL_CTX_PROBE_CACHE
    assert elsewhere in mm._LOCAL_CTX_PROBE_CACHE  # another endpoint's probe is not stale


def test_the_keyless_placeholder_keeps_the_unscoped_row():
    """A keyless local client sends ``no-key-required``, not ``""``: both must address the same bare row
    so an upgrade keeps reading the window it already saved instead of missing on a phantom credential."""
    from agent.model_metadata_auth import local_probe_memo_key
    from agent.model_metadata_cache import context_cache_key

    base_url = "http://127.0.0.1:8080/v1"
    assert context_cache_key("m", base_url, "no-key-required") == f"m@{base_url}"
    assert context_cache_key("m", base_url, "sk-a") != f"m@{base_url}"
    assert local_probe_memo_key("local", "m", base_url, "no-key-required") == local_probe_memo_key("local", "m", base_url, "")
