"""``profiles.list`` reuses a profile's session fields only while its session store has not moved.

The Bots roster polls this every 5s per connection and the session fields are a pure function of
the profile's ``state.db``, so an idle fleet re-opened every bot's store every five seconds.

These tests pin the SIGNATURE semantics with the recompute floor disabled: a store whose signature
settles is memoised, and any settled-signature change shows up on the very next poll. A store that
keeps moving (racy mtime, untrustworthy signature) is deliberately NOT immediate here — it serves
the previous value for up to one floor while single-flight collapses concurrent recompute storms;
see ``test_profile_roster_recompute_floor.py`` for that amended contract and why the 2026-12-04
serve saturation made "re-read the hot store every poll from every connection" untenable.
"""
from __future__ import annotations

import os
import time

import pytest

import tui_gateway.server as srv
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.waiting import wait_until
from tui_gateway import profile_roster_cache as cache

@pytest.fixture(autouse=True)
def _clean_memo(monkeypatch):
    # Floor off: these tests measure signature freshness alone, without bounded staleness.
    monkeypatch.setattr(cache, "_MIN_RECOMPUTE_SECONDS", 0.0)
    cache.invalidate()
    yield
    cache.invalidate()

@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    # build_alias_map() scans Path.home()/.local/bin for `hermes*` wrappers — a dev box
    # has a node shim there whose realpath lands inside ~/.hermes, and the real-home
    # guard refuses to READ it (PATH dirs are exempt for metadata stats only). Aliases
    # are meaningless under a tmp HERMES_HOME; point the scan at an empty dir.
    monkeypatch.setattr("hermes_cli.profiles._get_wrapper_dir", lambda: tmp_path / "wrappers")
    (tmp_path / "profiles" / "bob").mkdir(parents=True)
    return tmp_path

def _seed(profile_dir, session_id: str, title: str, text: str = "hello") -> None:
    with open_persistence(profile_scope(home=profile_dir)) as db:
        seed_session(db, session_id, "cli", title=title)
        seed_messages(db, session_id, {"role": "user", "content": text})

def _settle(profile_dir, age_ns: int = 60 * 1_000_000_000) -> None:
    """Age the store files' mtime out of the racy window: the real sqlite write just left them
    VOLATILE, and these tests pin the SETTLED-signature contract (immediate visibility).
    The churned-store contract (serve-last, refresh off-path) is pinned below and in
    test_profile_roster_recompute_floor.py."""
    now = time.time_ns() - age_ns
    for name in ("state.db", "state.db-wal"):
        f = profile_dir / name
        if f.exists():
            os.utime(f, ns=(now, now))

def _expire_entries() -> None:
    """Open the stale-serving window WITHOUT a wall-clock sleep (HX013): the floor reads each
    entry's own monotonic stamp (t_6b58ad7b), so back-dating the stamps is exactly what crossing
    the floor does — deterministically, with no race against a loaded runner."""
    past = time.monotonic() - 60.0
    stale: list[dict] = [cache._SESSION_CACHE, cache._READER_SESSION_CACHE, cache._UI_META_CACHE]
    for entry_map in stale:
        for key, (sig, fields, _at) in list(entry_map.items()):
            entry_map[key] = (sig, fields, past)

def _rows(params=None):
    _resp = srv._methods["profiles.list"](1, params or {})
    if "result" not in _resp:
        raise RuntimeError(f"profiles.list errored: {_resp}")
    return _resp["result"]["profiles"]

def _row(name):
    return next(p for p in _rows() if p["name"] == name)

def test_a_new_session_shows_up_on_the_very_next_poll(home):
    bob = home / "profiles" / "bob"
    _seed(bob, "20260920_000001_a", "first chat")
    _settle(bob)
    assert _row("bob")["last_session"]["title"] == "first chat"

    _seed(bob, "20260920_000002_b", "second chat")
    _settle(bob)

    # The memo keys on the store's signature, so this must not be the cached answer.
    assert _row("bob")["last_session"]["title"] == "second chat"

def test_a_churning_store_shows_new_data_without_the_poll_paying_for_it(home, monkeypatch):
    """The VOLATILE-store contract (t_defe0b51): the poll is served the PREVIOUS value at once
    and new data lands from an off-request refresh moments later — a hot multi-GB store's read
    (0.7 s warm, tens of seconds cold on the Dec-11 box) may never sit on a polling request."""
    monkeypatch.setattr(cache, "_MIN_RECOMPUTE_SECONDS", 0.05)  # stale serving is on (floor > 0)
    bob = home / "profiles" / "bob"
    _seed(bob, "20260920_000001_a", "first chat")
    assert _row("bob")["last_session"]["title"] == "first chat"  # cold: computes inline

    _seed(bob, "20260920_000002_b", "second chat")  # deliberately NOT settled: the store churns
    _expire_entries()  # past the tiny floor by stamp (HX013): stale serving is live

    assert _row("bob")["last_session"]["title"] == "first chat", \
        "a poll was made to wait on the churning store's recompute"
    assert wait_until(lambda: _row("bob")["last_session"]["title"] == "second chat",
                      what="off-request refresh of the churning store")

def test_a_message_appended_to_an_existing_session_is_not_masked(home):
    bob = home / "profiles" / "bob"
    _seed(bob, "20260920_000001_a", "Bot Chat", text="first")
    _settle(bob)
    before = _row("bob")["canonical_session"]

    with open_persistence(profile_scope(home=bob)) as db:
        seed_messages(db, "20260920_000001_a", {"role": "assistant", "content": "a later reply"})
    _settle(bob)

    after = _row("bob")["canonical_session"]
    assert after != before, "an append inside the store was served from the memo"

def test_a_profile_without_a_store_is_not_memoised_and_picks_one_up(home):
    bare = home / "profiles" / "bare"
    bare.mkdir()
    (bare / "config.yaml").write_text("model:\n  provider: openai\n", encoding="utf-8")
    assert _row("bare")["last_session"] is None
    assert cache.store_signature(bare) is None  # nothing to key on, so nothing is cached

    _seed(bare, "20260920_000003_c", "now it exists")

    assert _row("bare")["last_session"]["title"] == "now it exists"

def _store_files(profile_dir, mtime_ns: int) -> None:
    for name in ("state.db", "state.db-wal"):
        (profile_dir / name).write_bytes(b"\0" * 4096)
        os.utime(profile_dir / name, ns=(mtime_ns, mtime_ns))

def test_a_same_tick_same_size_wal_rewrite_is_not_masked(tmp_path, monkeypatch):
    """A commit in the mtime tick the memo was filled in, rewriting the WAL in place at the same
    size (after a restart checkpoint), leaves every ``(mtime_ns, size)`` unchanged: a store that
    fresh must not be memoised."""
    monkeypatch.setattr(cache, "_MIN_RECOMPUTE_SECONDS", 0.05)  # stale serving is on (floor > 0)
    now = time.time_ns()
    _store_files(tmp_path, now)
    assert cache.cached_session_fields(tmp_path, lambda: {"session_count": 1}) == {"session_count": 1}

    (tmp_path / "state.db-wal").write_bytes(b"\1" * 4096)
    os.utime(tmp_path / "state.db-wal", ns=(now, now))
    _expire_entries()  # past the tiny floor by stamp (HX013): stale serving is live

    # The store reads VOLATILE: the reader is served the previous value at once (t_defe0b51)...
    assert cache.cached_session_fields(tmp_path, lambda: {"session_count": 2}) == {"session_count": 1}
    # ...and the rewrite lands via the background refresh — never kept from the earlier answer.
    assert wait_until(
        lambda: cache.cached_session_fields(tmp_path, lambda: {"session_count": 2})["session_count"] == 2,
        what="same-tick WAL rewrite landing off-path")

def test_a_settled_store_is_served_from_the_memo(tmp_path):
    _store_files(tmp_path, time.time_ns() - 60 * 1_000_000_000)
    calls = []

    def compute():
        calls.append(1)
        return {"session_count": len(calls)}

    first = cache.cached_session_fields(tmp_path, compute)
    second = cache.cached_session_fields(tmp_path, compute)

    assert second == first
    assert len(calls) == 1
