"""A newest-first LIKE search reads back only as far as its page needs and returns what one full pass returns.

``session_search(role_filter="tool")`` scans stored rows. On a store larger than the page cache the full pass
read every tool result from disk (10-20s on a 1.5 GB store) to return hits that sat among the newest rows.
"""

import random

import pytest

from persistence.conversation.search import SenderScope
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store import search as store_search
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.search import search_messages
from persistence.sqlite.conversation._store.sessions import create_session

T0 = 1_700_000_000.0


@pytest.fixture()
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(store_search, "_NEWEST_WINDOW_IDS", 8)
    holder = StoreHolder(db_path=tmp_path / "state.db")
    create_session(holder, "s", source="cli")
    yield holder
    holder.close()


def _tool(db, text, at, **kw):
    return append_message(db, "s", "tool", text, tool_name="terminal", timestamp=T0 + at, **kw)


def _full_pass(holder, where, params, *, limit, offset):
    return store_search._like_rows(holder, where, [*params, limit, offset],
                                   order_by=store_search._LIKE_NEWEST_ORDER_BY, limit_sql="LIMIT ? OFFSET ?")


def _windows_read(db, monkeypatch):
    """Lower id bound of every window the next searches read."""
    lows = []
    real = store_search._in_one_read

    class _Spy:
        def __init__(self, conn):
            self._conn = conn

        def execute(self, sql, params=()):
            if "m.id > ? AND m.id <= ?" in sql or "+shown.id > ? AND +shown.id <= ?" in sql:
                lows.append(params[-3])
            return self._conn.execute(sql, params)

    monkeypatch.setattr(store_search, "_in_one_read", lambda holder, read: real(holder, lambda conn: read(_Spy(conn))))
    return lows


def test_a_page_of_recent_hits_leaves_older_rows_unread(db, monkeypatch):
    ids = [_tool(db, f"needle {i}", i) for i in range(100)]
    lows = _windows_read(db, monkeypatch)

    hits = search_messages(db, "needle", role_filter=["tool"], limit=5, sort="newest")

    assert [h["id"] for h in hits] == ids[:-6:-1]
    assert lows == [ids[-1] - 8]


@pytest.mark.parametrize("narrow", [
    {"source_filter": ["cli"]}, {"after_ts": 0}, {"before_ts": 2**40}, {"session_ids": ["s"]},
    {"sender_scope": SenderScope(source="cli", user_id="u", chat_id="c")},
], ids=lambda narrow: next(iter(narrow)))
def test_a_search_that_picks_sessions_makes_no_pass_over_the_store(db, monkeypatch, narrow):
    # Those rows come from the session indexes; the windows' stop check would read every timestamp in the store.
    ids = [_tool(db, f"needle {i}", i) for i in range(30)]
    lows = _windows_read(db, monkeypatch)

    hits = search_messages(db, "needle", role_filter=["tool"], limit=2, sort="newest", **narrow)

    assert lows == []
    # The fixture's session has no stored user, so a sender's scope never admits it.
    assert [h["id"] for h in hits] == ([] if "sender_scope" in narrow else ids[:-3:-1])


@pytest.mark.parametrize("recent_hits", [0, 1])
def test_a_term_too_rare_to_fill_the_page_takes_the_full_pass_after_one_window(db, monkeypatch, recent_hits):
    # Later windows each scan the display index, so walking the whole store that way costs more than one pass.
    ids = [_tool(db, "needle" if i == 0 or i >= 100 - recent_hits else "hay", i) for i in range(100)]
    lows = _windows_read(db, monkeypatch)

    hits = search_messages(db, "needle", role_filter=["tool"], limit=50, sort="newest")

    assert [h["id"] for h in hits] == [*ids[100 - recent_hits:], ids[0]]
    assert lows == [ids[-1] - 8]


@pytest.mark.parametrize(("late", "windows"), [(0, 1), (85, 2)])
def test_a_late_row_that_does_not_match_is_reached_without_walking_the_store(db, monkeypatch, late, windows):
    # An unread row dated after the page's last hit could belong on it. Far back, one pass is cheaper than windows
    # down to it; close by, one more window ends at it.
    ids = [_tool(db, "hay" if i == late else "needle", 10_000 if i == late else i) for i in range(100)]
    lows = _windows_read(db, monkeypatch)

    hits = search_messages(db, "needle", role_filter=["tool"], limit=5, sort="newest")

    assert [h["id"] for h in hits] == ids[:-6:-1]
    assert lows == [ids[-1] - 8, ids[late] - 1][:windows]


def test_an_old_row_with_a_late_timestamp_still_leads_the_page(db):
    # Imported and restored rows can carry a timestamp newer than rows inserted after them.
    late = _tool(db, "needle imported", 10_000)
    recent = [_tool(db, f"needle {i}", i) for i in range(60)]

    hits = search_messages(db, "needle", role_filter=["tool"], limit=3, sort="newest")

    assert [h["id"] for h in hits] == [late, recent[-1], recent[-2]]


def test_a_rare_term_is_found_in_the_oldest_row(db):
    first = _tool(db, "needle once", 0)
    for i in range(1, 80):
        _tool(db, "hay", i)

    assert [h["id"] for h in search_messages(db, "needle", role_filter=["tool"], sort="newest")] == [first]
    assert search_messages(db, "absent", role_filter=["tool"], sort="newest") == []


@pytest.mark.parametrize("seed", range(6))
def test_pages_equal_one_full_pass(db, monkeypatch, seed):
    rng = random.Random(seed)
    uids = [f"{i:032x}" for i in range(1, 40)]
    for i in range(150):
        # Tied and out-of-order times, and copies that share a uid (compaction carries them forward).
        _tool(db, rng.choice(["needle row", "needle other", "hay"]), rng.randint(0, 60), message_uid=rng.choice([None, *uids]))
    left = rng.sample(range(1, 151), 90)  # compaction-archived rows, then rows removed from display altogether
    db._execute_write(lambda c: c.executemany("UPDATE messages SET active = 0, compacted = ? WHERE id = ?",
                                              [(int(n < 60), i) for n, i in enumerate(left)]))
    asked = [dict(limit=limit, offset=offset, include_inactive=audit)
             for limit in (1, 7, 40, 500) for offset in (0, 3, 25) for audit in (False, True)]

    windowed = [search_messages(db, "needle", role_filter=["tool"], sort=None, **page) for page in asked]
    monkeypatch.setattr(store_search, "_newest_like_rows", _full_pass)
    full = [search_messages(db, "needle", role_filter=["tool"], sort=None, **page) for page in asked]

    assert any(full)
    assert windowed == full


def test_damaged_timestamps_sort_as_sqlite_sorts_them(db, monkeypatch):
    ids = [_tool(db, f"needle {i}", i) for i in range(40)]
    db._execute_write(lambda c: c.executemany("UPDATE messages SET timestamp = ? WHERE id = ?",
                                              [("damaged", ids[3]), (b"damaged", ids[5])]))
    windowed = search_messages(db, "needle", role_filter=["tool"], limit=4, sort="newest", fields=["id", "timestamp"])
    monkeypatch.setattr(store_search, "_newest_like_rows", _full_pass)

    assert windowed == search_messages(db, "needle", role_filter=["tool"], limit=4, sort="newest", fields=["id", "timestamp"])
    assert [h["id"] for h in windowed] == [ids[5], ids[3], ids[39], ids[38]]


def test_rows_without_a_uid_and_with_ids_below_one_are_reached(db, monkeypatch):
    ids = [_tool(db, f"needle {i}", i) for i in range(30)]

    def rewrite(conn):
        # Explicit ids below one and wide gaps, as a hand-repaired store can have; absent uids, as old rows do.
        conn.executemany("UPDATE messages SET id = ? WHERE id = ?", [(-7, ids[0]), (0, ids[1]), (100_000, ids[29])])
        conn.executemany("UPDATE messages SET message_uid = ? WHERE id = ?", [(None, ids[4]), (None, ids[5]), ("", ids[6]), ("", ids[7])])

    db._execute_write(rewrite)
    windowed = search_messages(db, "needle", role_filter=["tool"], limit=100, sort="newest", fields=["id", "timestamp"])
    monkeypatch.setattr(store_search, "_newest_like_rows", _full_pass)

    assert windowed == search_messages(db, "needle", role_filter=["tool"], limit=100, sort="newest", fields=["id", "timestamp"])
    assert len(windowed) == 30 and [h["id"] for h in windowed[-2:]] == [0, -7]


def test_windows_find_their_rows_without_reading_removed_ones(db, monkeypatch):
    # A removed row's flags are stored after its text, so telling it apart in the table reads that text. The first
    # window is small enough to take that; the later, larger ones are not.
    for i in range(40):
        _tool(db, "needle", i)
    statements = []
    real = store_search._search_select_sql
    monkeypatch.setattr(store_search, "_search_select_sql", lambda *args: statements.append(real(*args)) or statements[-1])

    search_messages(db, "needle", role_filter=["tool"], limit=12, sort="newest")

    [_first, sql] = statements
    with db._read_ctx() as conn:
        plan = [row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + sql, [1] * sql.count("?"))]
    assert plan[0].startswith("SEARCH m USING INTEGER PRIMARY KEY (rowid=?)")
    assert any(step.startswith("SCAN shown USING") and "idx_messages_display_page" in step for step in plan)


def test_the_stop_check_answers_from_an_index(db):
    # A plain MIN(id) walks the table in id order and reads the text of every row it passes.
    with db._read_ctx() as conn:
        [step] = [row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + store_search._OLDEST_LATE_ID_SQL, (1, 1))]
    assert "COVERING INDEX" in step


@pytest.mark.parametrize("index", ["idx_messages_session_any_uid", "idx_messages_display_page"])
def test_a_store_without_an_index_the_windows_need_takes_the_full_pass(db, monkeypatch, index):
    ids = [_tool(db, f"needle {i}", i) for i in range(30)]
    db._execute_write(lambda c: c.execute(f"DROP INDEX {index}"))
    lows = _windows_read(db, monkeypatch)

    assert [h["id"] for h in search_messages(db, "needle", role_filter=["tool"], limit=12, sort="newest")] == ids[:-13:-1]
    assert lows == ([] if index == "idx_messages_session_any_uid" else [ids[-1] - 8])  # the first window needs only the uid one
