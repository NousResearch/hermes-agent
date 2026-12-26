"""Newest-first session search reads only the newest matches and returns the plain statement's exact page."""

from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest
from hypothesis import example, given, settings, strategies as st

from persistence.conversation.search import SearchSort
from persistence.sqlite.conversation._store import search as store_search
from persistence_assembly import open_persistence, profile_scope

_SESSIONS = ("a", "b", "c")


@pytest.fixture(scope="module")
def home(tmp_path_factory):
    path = tmp_path_factory.mktemp("newest")
    with open_persistence(profile_scope(home=path), eager=True):
        pass
    with closing(sqlite3.connect(path / "state.db")) as conn:
        conn.executemany("INSERT INTO sessions(id, source, started_at) VALUES (?, 'cli', 0)", [(s,) for s in _SESSIONS])
        conn.commit()
    return path


def _fill(home, messages, carried=0):
    """One matching message per ``(session, time)`` in id order; then compaction carries *carried* old ones again."""
    with closing(sqlite3.connect(home / "state.db")) as conn:
        conn.execute("DELETE FROM messages")
        conn.executemany(
            "INSERT INTO messages(id, session_id, role, content, timestamp, message_uid) VALUES (?, ?, 'user', ?, ?, ?)",
            [(i, session, f"needle {i}", stamp, f"u{i}") for i, (session, stamp) in enumerate(messages, 1)])
        conn.execute("UPDATE messages SET active = 0, compacted = 1 WHERE id <= ?", (carried,))
        conn.execute("INSERT INTO messages(session_id, role, content, timestamp, message_uid) SELECT session_id, role, "
                     "content, 1000.0, message_uid FROM messages WHERE id <= ?", (carried,))
        conn.commit()


def _search(home, sort=SearchSort.NEWEST, **scope):
    with open_persistence(profile_scope(home=home)) as store:
        return store.search.search_messages("needle", sort=sort, **scope)


_RISING = [("ab"[i % 2], float(i)) for i in range(160)]
_PAIRS = [("ba"[i % 2], float(i // 2)) for i in range(120)]


@settings(max_examples=40)
@given(
    messages=st.lists(st.tuples(st.sampled_from(_SESSIONS), st.integers(0, 60).map(float)), max_size=80),
    carried=st.integers(0, 20), limit=st.integers(1, 6), offset=st.integers(0, 6),
    sessions=st.sampled_from([None, ["a"], ["a", "b"]]))
@example(messages=_RISING, carried=0, limit=5, offset=0, sessions=None)
@example(messages=_RISING, carried=20, limit=5, offset=5, sessions=None)
@example(messages=[("a", 999.0), *_RISING], carried=0, limit=5, offset=0, sessions=None)
@example(messages=_PAIRS, carried=0, limit=5, offset=0, sessions=["a", "b"])
@example(messages=_PAIRS, carried=0, limit=5, offset=5, sessions=["a", "b"])
@example(messages=_PAIRS, carried=0, limit=2**63 - 1, offset=0, sessions=None)
def test_the_page_is_the_plain_page(home, messages, carried, limit, offset, sessions):
    _fill(home, messages, min(carried, len(messages)))
    page = _search(home, limit=limit, offset=offset, session_ids=sessions)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(store_search, "read_newest_page", lambda *a, **k: None, raising=False)
        assert page == _search(home, limit=limit, offset=offset, session_ids=sessions)


def _work(home, **scope):
    """SQLite's steps for one search, in hundreds."""
    ticks = []
    in_one_read = store_search._in_one_read

    def counted(holder, read):
        def run(conn):
            conn.set_progress_handler(lambda: ticks.append(1) and None, 100)
            try:
                return read(conn)
            finally:
                conn.set_progress_handler(None, 0)
        return in_one_read(holder, run)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(store_search, "_in_one_read", counted)
        assert _search(home, **scope)
    return len(ticks)


def test_newest_first_does_a_fraction_of_the_work(home):
    """Oldest-first still reads every match, so it is the yardstick."""
    _fill(home, [("abc"[i % 3], float(i)) for i in range(3000)])
    assert 0 < _work(home, limit=10) * 4 < _work(home, sort=SearchSort.OLDEST, limit=10)


@pytest.mark.parametrize("matches", [85, 400, 1000])
@pytest.mark.parametrize("messages", [
    pytest.param(lambda n: [("a", 1000.0), *(("a", float(i)) for i in range(n - 1))], id="an-old-id-with-the-newest-time"),
    pytest.param(lambda n: [("a", float(n - i)) for i in range(n)], id="times-fall-as-ids-grow"),
])
def test_a_search_that_needs_the_plain_statement_stays_close_to_its_cost(home, monkeypatch, messages, matches):
    _fill(home, messages(matches))
    tried = _work(home, limit=20)
    monkeypatch.setattr(store_search, "read_newest_page", lambda *a, **k: None)
    assert tried <= _work(home, limit=20) * 1.5
