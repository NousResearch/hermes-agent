"""``profiles.list`` reuses a profile's session fields only while its session store has not moved.

The Bots roster polls this every 5s per connection and the session fields are a pure function of
the profile's ``state.db``, so an idle fleet re-opened every bot's store every five seconds. The
memo must be invisible: a write anywhere in the store has to show up on the very next poll, or the
roster silently paints a stale preview.
"""
from __future__ import annotations

import os
import sqlite3
import time
from contextlib import closing

import pytest

import tui_gateway.server as srv
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tui_gateway import profile_roster_cache as cache

@pytest.fixture(autouse=True)
def _clean_memo():
    cache.invalidate()
    yield
    cache.invalidate()

@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "profiles" / "bob").mkdir(parents=True)
    return tmp_path

def _seed(profile_dir, session_id: str, title: str, text: str = "hello") -> None:
    with open_persistence(profile_scope(home=profile_dir)) as db:
        seed_session(db, session_id, "cli", title=title)
        seed_messages(db, session_id, {"role": "user", "content": text})

def _rows(params=None):
    return srv._methods["profiles.list"](1, params or {})["result"]["profiles"]

def _row(name):
    return next(p for p in _rows() if p["name"] == name)

def test_a_new_session_shows_up_on_the_very_next_poll(home):
    bob = home / "profiles" / "bob"
    _seed(bob, "20260920_000001_a", "first chat")
    assert _row("bob")["last_session"]["title"] == "first chat"

    _seed(bob, "20260920_000002_b", "second chat")

    # The memo keys on the store's signature, so this must not be the cached answer.
    assert _row("bob")["last_session"]["title"] == "second chat"

def test_a_message_appended_to_an_existing_session_is_not_masked(home):
    bob = home / "profiles" / "bob"
    _seed(bob, "20260920_000001_a", "Bot Chat", text="first")
    before = _row("bob")["canonical_session"]

    with open_persistence(profile_scope(home=bob)) as db:
        seed_messages(db, "20260920_000001_a", {"role": "assistant", "content": "a later reply"})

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

def test_a_same_tick_same_size_wal_rewrite_is_not_masked(tmp_path):
    """A commit in the mtime tick the memo was filled in, rewriting the WAL in place at the same
    size (after a restart checkpoint), leaves every ``(mtime_ns, size)`` unchanged: a store that
    fresh must not be memoised."""
    now = time.time_ns()
    _store_files(tmp_path, now)
    assert cache.cached_session_fields(tmp_path, lambda: {"session_count": 1}) == {"session_count": 1}

    (tmp_path / "state.db-wal").write_bytes(b"\1" * 4096)
    os.utime(tmp_path / "state.db-wal", ns=(now, now))

    assert cache.cached_session_fields(tmp_path, lambda: {"session_count": 2}) == {"session_count": 2}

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


def test_a_write_to_a_linked_store_moves_the_roster_and_sidebar_keys(tmp_path):
    """SQLite keeps the WAL beside the real file, so a key that looks beside the link never moves."""
    from hermes_cli.web_routers.profiles import _sidebar_db_fingerprint

    home, elsewhere = tmp_path / "home", tmp_path / "elsewhere"
    home.mkdir()
    elsewhere.mkdir()
    link, wal = home / "state.db", elsewhere / "chats.db-wal"
    (elsewhere / "chats.db").touch()
    try:
        link.symlink_to(elsewhere / "chats.db")
    except OSError:
        pytest.skip("this system refuses links")
    with closing(sqlite3.connect(link, isolation_level=None)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("CREATE TABLE t (n)")
        settled = time.time() - 60  # a fresh file is never memoised
        for file in (elsewhere / "chats.db", wal):
            os.utime(file, (settled, settled))
        roster, sidebar = cache.store_signature(home), _sidebar_db_fingerprint(link)
        assert roster is not None

        writer.execute("INSERT INTO t VALUES (1)")
        os.utime(wal, (settled + 5, settled + 5))

        assert cache.store_signature(home) not in (None, roster)
        assert _sidebar_db_fingerprint(link) != sidebar
