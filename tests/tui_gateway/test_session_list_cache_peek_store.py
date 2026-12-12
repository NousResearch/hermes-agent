"""``peek``/``store`` primitives on ``ResponseCache`` (card 8909).

The process-pool fan-out cannot wrap N per-profile flight locks around a batch of
dispatched reads, so it needs the batched equivalent of ``get_or_compute``: check
every slice (``peek``), dispatch the misses once, ``store`` the outcomes. These
primitives must therefore obey EXACTLY the same freshness rules as
``get_or_compute`` (same ``_fresh_copy`` path, same deepcopy-on-store doctrine,
same TTL/signature gates) — a divergence between the two entry points would mean
two caches with different rules behind one name.
"""

from __future__ import annotations

import time

import pytest

from tui_gateway import session_list_cache as slc


@pytest.fixture(autouse=True)
def _fresh_caches():
    slc.reset()
    yield
    slc.reset()


def _settle(path):
    """Back-date a store file so its signature reads SETTLED (not VOLATILE)."""
    import os
    past = time.time_ns() - 60 * 10 ** 9
    os.utime(path, ns=(past, past))


@pytest.fixture
def store_file(tmp_path):
    path = tmp_path / "state.db"
    path.write_bytes(b"x" * 10)
    _settle(path)
    return path


def _sig(home):
    # store_signature takes the PROFILE HOME (it stats state.db + WAL under it).
    return (slc.store_signature(home),)


def test_peek_misses_when_absent(store_file):
    # peek on an empty cache must be the MISS sentinel.
    assert slc.PROFILES_SESSION_ROWS.peek("nope", _sig(store_file.parent)) is slc.MISS


def test_store_then_peek_roundtrips_with_fresh_copy(store_file):
    cache = slc.PROFILES_SESSION_ROWS
    key, sig = ("p", 20), _sig(store_file.parent)
    payload = ([{"id": "chat-1"}], 3)
    cache.store(key, sig, payload)
    got = cache.peek(key, sig)
    assert got is not slc.MISS
    assert got == payload
    # Deepcopy on store AND hit (sidebar doctrine): the caller may not reach the
    # shared snapshot through the value it got back.
    got[0].append({"id": "mutated"})
    again = cache.peek(key, sig)
    assert again == payload


def test_store_deepcopies_the_input(store_file):
    cache = slc.PROFILES_SESSION_ROWS
    key, sig = ("p",), _sig(store_file.parent)
    rows = [{"id": "chat-1"}]
    cache.store(key, sig, (rows, 1))
    rows[0]["id"] = "poisoned"
    got = cache.peek(key, sig)
    assert got[0][0]["id"] == "chat-1"


def test_settled_write_invalidates_peek(store_file):
    cache = slc.PROFILES_SESSION_ROWS
    key, sig = ("p",), _sig(store_file.parent)
    cache.store(key, sig, ([], 0))
    # A settled write moves the signature settled->settled: that PROVES a change,
    # so the entry is not fresh (this is what keeps a new session visible).
    store_file.write_bytes(b"y" * 20)
    _settle(store_file)
    assert cache.peek(key, _sig(store_file.parent)) is slc.MISS


def test_racy_write_keeps_serving_bounded_stale(store_file):
    cache = slc.PROFILES_SESSION_ROWS
    key, sig = ("p",), _sig(store_file.parent)
    cache.store(key, sig, ([{"id": "a"}], 1))
    # Write NOW: the store's signature reads VOLATILE (mtime inside the racy
    # window), which cannot PROVE what changed — staleness stays bounded by the
    # TTL instead of forcing a re-read, exactly like get_or_compute serves it.
    store_file.write_bytes(b"z" * 30)
    volatile_sig = (slc.store_signature(store_file.parent),)
    assert volatile_sig[0] is slc.VOLATILE
    got = cache.peek(key, volatile_sig)
    assert got is not slc.MISS  # unprovable move: bounded staleness serves


def test_ttl_expiry_evicts_on_peek(store_file):
    cache = slc.PROFILES_SESSION_ROWS
    key, sig = ("p",), _sig(store_file.parent)
    cache.store(key, sig, ([], 0))
    for k, (s, payload, at) in list(cache._entries.items()):
        cache._entries[k] = (s, payload, at - (slc._CACHE_TTL_SECONDS + 0.1))
    assert cache.peek(key, sig) is slc.MISS
    assert key not in cache._entries


def test_kill_switch_disables_both_primitives(store_file, monkeypatch):
    monkeypatch.setattr(slc, "_CACHE_TTL_SECONDS", 0.0)
    cache = slc.PROFILES_SESSION_ROWS
    cache.store(("p",), _sig(store_file.parent), ([], 0))
    assert not cache._entries  # store refused
    assert cache.peek(("p",), _sig(store_file.parent)) is slc.MISS


def test_no_signature_never_stores_and_peek_misses():
    cache = slc.PROFILES_SESSION_ROWS
    cache.store(("p",), None, ([], 0))
    assert not cache._entries
    assert cache.peek(("p",), None) is slc.MISS


def test_store_respects_lru_cap(store_file):
    cache = slc.ResponseCache(max_entries=2)
    sig = _sig(store_file.parent)
    cache.store(("a",), sig, ([], 0))
    cache.store(("b",), sig, ([], 1))
    cache.store(("c",), sig, ([], 2))
    assert cache.peek(("a",), sig) is slc.MISS  # LRU-dropped
    assert cache.peek(("b",), sig) is not slc.MISS
    assert cache.peek(("c",), sig) is not slc.MISS


def test_get_or_compute_still_shares_the_freshness_rules(store_file):
    """A value put by store() is hit by get_or_compute() (and vice versa): the two
    entry points read one cache, not two."""
    cache = slc.PROFILES_SESSION_ROWS
    key, sig = ("p",), _sig(store_file.parent)
    cache.store(key, sig, ([{"id": "from-store"}], 1))
    calls = []
    out = cache.get_or_compute(key, sig, lambda: calls.append(1) or ([{"id": "from-compute"}], 9))
    assert calls == []
    assert out == ([{"id": "from-store"}], 1)
