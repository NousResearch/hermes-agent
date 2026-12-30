"""The first gateway start on a store with history never blocks its writers for the length of that history (#175447)."""
import contextlib
import itertools
import sqlite3

from persistence.sqlite.conversation._store import rare_rows
from persistence.sqlite.conversation._store.messages import append_message, append_messages_batch
from persistence.sqlite.conversation._store.sessions import create_session
from persistence.sqlite.conversation._store.timeline import get_session_timeline
from persistence.sqlite.conversation._store.transcript_paging import get_messages_page
from persistence.sqlite.conversation._store.uid_projection import UID_INDEX_SQL
from persistence_assembly import open_persistence, profile_scope
from tests.persistence_sqlite.conversation_store.test_message_uid import _JSONL_CONVERTED_STORE_SQL

UID_ROWS_SQL = "SELECT session_id, message_uid, id FROM messages WHERE message_uid IS NOT NULL"


def _upgraded(home, rows):
    """A store holding *rows* messages as a release without the uid lookup left it."""
    home.mkdir()
    store = open_persistence(profile_scope(home=home))
    db = store.search._store.holder()
    create_session(db, "s", source="cli")
    append_messages_batch(db, "s", [{"role": ("user", "assistant")[i % 2], "content": f"m{i}"} for i in range(rows)])
    db._execute_write(lambda conn: conn.execute("DROP INDEX idx_messages_session_any_uid"))
    return store, db


def test_no_housekeeping_write_grows_with_the_history(tmp_path, monkeypatch):
    """SQLite allows one writer, so a write's length is every other writer's wait. Counted in VM steps, not time."""
    monkeypatch.setattr(rare_rows, "_BACKFILL_CHUNK", 100)

    def longest_write(rows):
        store, db = _upgraded(tmp_path / str(rows), rows)
        write, longest = db._execute_write, 0

        def counted(fn, *args, **kwargs):
            def run(conn):
                nonlocal longest
                steps = itertools.count()
                conn.set_progress_handler(lambda: next(steps) < 0, 10)
                try:
                    return fn(conn)
                finally:
                    conn.set_progress_handler(None, 0)
                    longest = max(longest, next(steps))
            return write(run, *args, **kwargs)

        try:
            monkeypatch.setattr(db, "_execute_write", counted)
            store.search.retry_deferred_search_recovery()
        finally:
            store.close()
        return longest

    assert longest_write(3200) < 2 * longest_write(400)


def test_the_uid_lookup_is_exact_when_messages_change_during_the_walk(tmp_path, monkeypatch):
    from persistence.sqlite.conversation._store import uid_rows

    monkeypatch.setattr(rare_rows, "_BACKFILL_CHUNK", 50)
    ticks = itertools.count()
    monkeypatch.setattr(rare_rows.time, "monotonic", lambda: next(ticks) * rare_rows._BACKFILL_STEP_S / 2)  # one chunk a step
    store, db = _upgraded(tmp_path / "home", 400)
    try:
        steps = 0
        while db._read_retrying_ioerr(uid_rows.uid_source) is None:
            uid_rows.backfill_uid_rows(db)
            steps += 1
            append_message(db, "s", "user", f"during {steps}")
            db._execute_write(lambda conn, n=steps: conn.execute("DELETE FROM messages WHERE id IN (?, ?)", (n, 400 - n)))
        assert steps > 3
        listed = {tuple(row) for row in db._read_all(f"SELECT * FROM {uid_rows.UID_ROWS_TABLE} WHERE session_id != ''")}
        assert listed == {tuple(row) for row in db._read_all(UID_ROWS_SQL)}
    finally:
        store.close()


def test_recall_on_a_store_with_history_answers_like_a_fresh_one(tmp_path):
    """Later prompts, one hit per archived message and hidden undone ones all need the uid lookup, which such a
    store only has as the side table."""
    store, db = _upgraded(tmp_path / "home", 12)
    try:
        with db._read_ctx() as conn:
            columns = ", ".join(row[1] for row in conn.execute("PRAGMA table_info(messages)") if row[1] not in ("id", "active", "compacted"))

        def archive(conn):  # two stored copies of the first four messages; the copies of m0 were then undone
            conn.execute("UPDATE messages SET active = 0, compacted = 1 WHERE id <= 4")
            conn.execute(f"INSERT INTO messages (active, compacted, {columns}) SELECT 0, id != 1, {columns} FROM messages WHERE id <= 4")

        db._execute_write(archive)
        store.search.retry_deferred_search_recovery()

        def recall():
            hits = store.search.search_messages("m0 OR m1 OR m2 OR m3", compacted_in_session="s")
            return (sorted(hit.message_id for hit in hits),
                    [m.content for m in store.messages.read_later_prompts("s", 5, limit=9)],
                    store.messages.nearest_recall_id("s", 0))

        answers = recall()
        assert answers == ([2, 3, 4], ["m6", "m8", "m10"], 2)
        db._execute_write(lambda conn: conn.execute(UID_INDEX_SQL))
        assert recall() == answers
    finally:
        store.close()


def test_a_converted_store_with_text_ids_shows_the_same_chat_after_the_walk(tmp_path):
    """Its ``id TEXT`` sorts as text: a walk by id skipped rows, then hid them as complete."""
    with contextlib.closing(sqlite3.connect(tmp_path / "state.db")) as conn:
        conn.executescript(_JSONL_CONVERTED_STORE_SQL)
        conn.execute("UPDATE messages SET id = rowid + 8")  # '9', '10', '11'
        conn.commit()
    store = open_persistence(profile_scope(home=tmp_path))
    db = store.search._store.holder()
    try:
        create_session(db, "s", source="cli")

        def shown():
            messages, *_ = get_messages_page(db, "s", include_compacted=True)
            return [m["id"] for m in messages], [e["row_id"] for e in get_session_timeline(db, "s")["entries"]]

        before = shown()
        assert [len(ids) for ids in before] == [3, 2]
        store.search.retry_deferred_search_recovery()
        assert shown() == before

        def as_an_older_release_left_it(conn):  # its walk by id missed rows and was marked complete
            conn.execute("DELETE FROM message_rare_rows WHERE session_id != ''")
            conn.execute("DELETE FROM state_meta WHERE key = 'message_rare_rows_by_rowid'")

        db._execute_write(as_an_older_release_left_it)
        assert shown() != before
        store.search.retry_deferred_search_recovery()
        assert shown() == before
    finally:
        store.close()
