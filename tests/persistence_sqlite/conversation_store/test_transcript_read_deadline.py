"""``TranscriptRead.deadline_s`` on the SQLite store interrupts a statement still running at the deadline, through the
holder's read deadline (a progress handler on the read connection), and the repository reports it as
``TranscriptReadTimedOut``; the handler is gone once the read ends."""

import sqlite3
import threading
import time
from contextlib import contextmanager

import pytest

from agent.compaction.context_compressor import (
    _MERGED_PRIOR_CONTEXT_HEADER,
    _MERGED_SUMMARY_DELIMITER,
    _SUMMARY_END_MARKER,
    SUMMARY_PREFIX,
)
from persistence import StoreContention, TransientStoreError
from persistence.conversation.messages import (
    NewMessage,
    TranscriptRead,
    TranscriptReadTimedOut,
    TranscriptTooLarge,
    TranscriptView,
)
from persistence.conversation.sessions import NewSession
from persistence.core.identity import SessionId
from persistence.sqlite import _holder as holder_module
from persistence.sqlite._state import readpool as _readpool
from persistence.sqlite._state.read_pins import read_deadline
from persistence.sqlite.conversation import messages as sqlite_messages
from persistence.sqlite.conversation._store import messages as store_messages
from persistence_assembly import open_persistence_reader
from session_rules.turns import STEER_DISPLAY_KIND

SESSION = SessionId("deadline-session")
# Runs for minutes unless interrupted.
_SLOW_SQL = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 2000000000) SELECT count(*) FROM n"

_BOUNDS = [{"max_bytes": 1_000_000}, {"deadline_s": 30.0}, {"max_bytes": 1_000_000, "deadline_s": 30.0}]
_LONG_SQL = _SLOW_SQL.replace("2000000000", "200000")


@pytest.fixture
def store(backend, scope_a):
    handle = backend.open(scope_a)
    handle.sessions.create(NewSession(session_id=SESSION, source="cli"))
    handle.messages.append(SESSION, NewMessage(role="user", content="hello", timestamp=1.0))
    return handle


def test_a_read_deadline_interrupts_a_running_statement(store):
    holder = store.holder()
    started = time.monotonic()
    with read_deadline(holder, started + 0.2), pytest.raises(sqlite3.OperationalError, match="interrupt"):
        holder._read_one(_SLOW_SQL)
    assert time.monotonic() - started < 5
    # The handler left with the block: the same pooled connection runs a statement long enough to have met it.
    assert holder._read_one(_LONG_SQL)[0] == 200000


def test_a_transcript_read_interrupted_at_its_deadline_raises_timed_out(store, monkeypatch):
    real_page = sqlite_messages.get_messages_page

    def slow_page(holder, *args, **kwargs):
        holder._read_one(_SLOW_SQL)
        return real_page(holder, *args, **kwargs)

    monkeypatch.setattr(sqlite_messages, "get_messages_page", slow_page)
    started = time.monotonic()
    with pytest.raises(TranscriptReadTimedOut) as timed_out:
        store.messages.read_transcript(SESSION, TranscriptRead(deadline_s=0.2))
    assert time.monotonic() - started < 5
    assert isinstance(timed_out.value.__cause__, Exception)
    monkeypatch.setattr(sqlite_messages, "get_messages_page", real_page)
    assert [row.content for row in store.messages.read_transcript(SESSION, TranscriptRead(deadline_s=30.0))] == ["hello"]


def _unindexed(store) -> None:
    """Two rows whose display slots a store written before the display index never had."""
    store.messages.append(SESSION, NewMessage(role="assistant", content="second", timestamp=2.0))
    store.holder()._execute_write(lambda conn: conn.execute(
        "UPDATE messages SET display_order = NULL, display_identity = NULL WHERE session_id = ?", (SESSION,)))


@pytest.mark.parametrize("bounds", _BOUNDS)
def test_a_bounded_display_read_of_an_unindexed_session_returns_its_history_the_first_time(store, bounds):
    _unindexed(store)
    bounded = store.messages.read_transcript(SESSION, TranscriptRead(view=TranscriptView.DISPLAY, **bounds))
    assert [row.content for row in bounded] == ["hello", "second"]
    assert bounded == store.messages.read_transcript(SESSION, TranscriptRead(view=TranscriptView.DISPLAY))


def test_a_pinned_display_read_of_an_unindexed_session_returns_its_history(store):
    _unindexed(store)
    with store.messages.read_snapshot() as consistent:
        rows = store.messages.read_transcript(SESSION, TranscriptRead(view=TranscriptView.DISPLAY))
        assert consistent.pinned and consistent()
    assert [row.content for row in rows] == ["hello", "second"]


@contextmanager
def _read_pool_exhausted(holder):
    """Every pooled reader of *holder* lent to another thread, as under eight concurrent reads."""
    release, lent = threading.Event(), threading.Semaphore(0)

    def borrow():
        with holder._read_ctx() as conn:
            conn.execute("SELECT 1")
            lent.release()
            release.wait(8)

    threads = [threading.Thread(target=borrow, daemon=True) for _ in range(_readpool._READ_POOL_MAX)]
    for thread in threads:
        thread.start()
    try:
        assert all(lent.acquire(timeout=10) for _ in threads)
        yield
    finally:
        release.set()
        for thread in threads:
            thread.join(10)


@pytest.fixture(params=["pooled", "pool exhausted", "read-only"])
def reading(request, store):
    """The message repository a bounded read runs on: a free pooled reader, none free, or a read-only handle."""
    if request.param == "read-only":
        with open_persistence_reader(store.holder().db_path) as reader:
            yield reader.messages
    elif request.param == "pool exhausted":
        with _read_pool_exhausted(store.holder()), store.messages.read_snapshot() as consistent:
            assert not consistent.pinned
            yield store.messages
    else:
        yield store.messages


def test_rows_committed_after_the_byte_count_are_not_in_the_read(store, reading, monkeypatch):
    count = sqlite_messages.transcript_body_bytes
    other = sqlite3.connect(store.holder().db_path, timeout=5)

    def count_then_commit(*args, **kwargs):
        counted = count(*args, **kwargs)
        with other:
            other.execute("INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'assistant', ?, 2.0)",
                          (SESSION, "y" * 4096))
        return counted

    monkeypatch.setattr(sqlite_messages, "transcript_body_bytes", count_then_commit)
    try:
        rows = reading.read_transcript(SESSION, TranscriptRead(max_bytes=128))
    finally:
        other.close()
    assert [row.content for row in rows] == ["hello"]
    monkeypatch.setattr(sqlite_messages, "transcript_body_bytes", count)
    with pytest.raises(TranscriptTooLarge):
        reading.read_transcript(SESSION, TranscriptRead(max_bytes=128))


@pytest.fixture
def folded(monkeypatch):
    """The content lengths of the rows the display index backfill loads."""
    lengths = []
    real = store_messages._display_dedupe_key

    def key(holder, row):
        lengths.append(len(row["content"]))
        return real(holder, row)

    monkeypatch.setattr(store_messages, "_display_dedupe_key", key)
    return lengths


_DISPLAY_128 = TranscriptRead(view=TranscriptView.DISPLAY, max_bytes=128)


def test_a_row_committed_before_the_display_backfill_is_refused_before_its_body_loads(store, folded, monkeypatch):
    _unindexed(store)
    folded.clear()
    count = sqlite_messages.transcript_body_bytes
    other = sqlite3.connect(store.holder().db_path, timeout=5)

    def count_then_commit(*args, **kwargs):
        counted = count(*args, **kwargs)
        with other:
            other.execute("INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'assistant', ?, 3.0)",
                          (SESSION, "y" * 4096))
        return counted

    monkeypatch.setattr(sqlite_messages, "transcript_body_bytes", count_then_commit)
    try:
        with pytest.raises(TranscriptTooLarge) as refused:
            store.messages.read_transcript(SESSION, _DISPLAY_128)
    finally:
        other.close()
    assert (refused.value.byte_count, refused.value.limit, folded) == (4107, 128, [])


def test_a_display_backfill_counts_the_removed_steers_it_walks(store, folded):
    _unindexed(store)
    store.holder()._execute_write(lambda conn: conn.execute(
        "INSERT INTO messages (session_id, role, content, timestamp, active, compacted, display_kind) "
        "VALUES (?, 'user', ?, 3.0, 0, 0, ?)", (SESSION, "y" * 4096, STEER_DISPLAY_KIND)))
    folded.clear()
    with pytest.raises(TranscriptTooLarge) as refused:
        store.messages.read_transcript(SESSION, _DISPLAY_128)
    assert (refused.value.byte_count, folded) == (4107, [])

    unbounded = store.messages.read_transcript(SESSION, TranscriptRead(view=TranscriptView.DISPLAY))
    assert [row.content for row in unbounded] == ["hello", "second"]
    # The index is there now, so the read no longer walks the steer and only the view counts.
    assert store.messages.read_transcript(SESSION, _DISPLAY_128) == unbounded


CHILD = SessionId("deadline-session-continued")


def _lineage(store, *, content: str, parent: str = "hello") -> None:
    """SESSION, holding *parent*, compressed into CHILD, whose one visible row is *content*."""
    store.holder()._execute_write(lambda conn: conn.execute(
        "UPDATE messages SET content = ? WHERE session_id = ?", (parent, SESSION)))
    store.sessions.end(SESSION, "compression")
    store.sessions.create(NewSession(session_id=CHILD, source="cli", parent_session_id=SESSION))
    store.messages.append(CHILD, NewMessage(role="user", content=content, timestamp=5.0))


def _removed(store, session_id, *, content: str, kind=None, identity=None, sidecars=(None, None, None)) -> None:
    store.holder()._execute_write(lambda conn: conn.execute(
        "INSERT INTO messages (session_id, role, content, timestamp, active, compacted, display_kind, display_identity, "
        "tool_calls, display_metadata, api_content) VALUES (?, 'user', ?, 3.0, 0, 0, ?, ?, ?, ?, ?)",
        (session_id, content, kind, identity, *sidecars)))


def _lineage_display(max_bytes=None) -> TranscriptRead:
    return TranscriptRead(view=TranscriptView.DISPLAY, include_lineage=True, max_bytes=max_bytes)


@pytest.mark.parametrize("segment", [SESSION, CHILD])
def test_a_lineage_display_read_counts_the_removed_steer_it_loads(store, reading, folded, segment):
    _lineage(store, content="second")
    _removed(store, segment, content="y" * 4096, kind=STEER_DISPLAY_KIND, identity=b"k")
    folded.clear()
    for limit in (128, 4106):
        with pytest.raises(TranscriptTooLarge) as refused:
            reading.read_transcript(CHILD, _lineage_display(limit))
        assert (refused.value.byte_count, folded) == (4107, [])
    rows = reading.read_transcript(CHILD, _lineage_display(4107))
    assert [row.content for row in rows] == ["hello", "second"]
    assert rows == reading.read_transcript(CHILD, _lineage_display())


def test_a_lineage_display_read_of_an_unindexed_tip_is_admitted_once_for_all_it_loads(store, folded):
    _lineage(store, parent="p" * 64, content="t" * 8)
    _removed(store, CHILD, content="y" * 64, kind=STEER_DISPLAY_KIND)
    store.holder()._execute_write(lambda conn: conn.execute(
        "UPDATE messages SET display_order = NULL, display_identity = NULL WHERE session_id = ?", (CHILD,)))
    missing = _missing_slots(store)
    folded.clear()
    with pytest.raises(TranscriptTooLarge) as refused:
        store.messages.read_transcript(CHILD, _lineage_display(100))
    assert (refused.value.byte_count, folded) == (136, [])

    rows = store.messages.read_transcript(CHILD, _lineage_display(136))
    assert [row.content for row in rows] == ["p" * 64, "t" * 8]
    assert sum(folded) <= 136
    # Like the unbounded read, it does not use the tip's index, so it does not build it.
    assert _missing_slots(store) == missing
    assert rows == store.messages.read_transcript(CHILD, _lineage_display())


@pytest.mark.parametrize(("identity", "counted"), [(None, 11 + 4096 + 2 + 7 + 5), (b"k", 11 + 2 + 7)])
def test_a_removed_row_counts_only_the_columns_a_lineage_display_read_loads(store, reading, identity, counted):
    """Its content and api content are loaded when no display identity was stored for it; its tool calls and
    display metadata always are."""
    _lineage(store, content="second")
    _removed(store, SESSION, content="y" * 4096, identity=identity, sidecars=("[]", '{"a":1}', "wire!"))
    with pytest.raises(TranscriptTooLarge) as refused:
        reading.read_transcript(CHILD, _lineage_display(counted - 1))
    assert refused.value.byte_count == counted
    assert reading.read_transcript(CHILD, _lineage_display(counted)) == reading.read_transcript(CHILD, _lineage_display())


@contextmanager
def _connection_held(holder):
    """*holder*'s own connection in use by a read on another thread."""
    held, release = threading.Event(), threading.Event()

    def hold():
        with holder._read_ctx() as conn:
            conn.execute("SELECT 1")
            held.set()
            release.wait(8)

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    try:
        assert held.wait(10)
        yield
    finally:
        release.set()
        thread.join(10)


def _reader_holder(reader):
    reader.messages.read_transcript(SESSION)
    return reader.messages._store.holder()


def test_a_deadline_ends_the_wait_for_a_connection_another_thread_holds(store):
    with open_persistence_reader(store.holder().db_path) as reader:
        with _connection_held(_reader_holder(reader)):
            started = time.monotonic()
            with pytest.raises(TranscriptReadTimedOut):
                reader.messages.read_transcript(SESSION, TranscriptRead(deadline_s=0.05))
            assert time.monotonic() - started < 2
        assert len(reader.messages.read_transcript(SESSION, TranscriptRead(deadline_s=30.0))) == 1


def test_a_held_connection_is_still_contention_before_the_deadline(store, monkeypatch):
    monkeypatch.setattr(holder_module, "_READ_WRITER_LOCK_TIMEOUT_S", 0.05)
    with open_persistence_reader(store.holder().db_path) as reader:
        with _connection_held(_reader_holder(reader)):
            for bounds in ({"deadline_s": 30.0}, {"max_bytes": 1000}):
                with pytest.raises(StoreContention):
                    reader.messages.read_transcript(SESSION, TranscriptRead(**bounds))


def test_a_deadline_ends_the_wait_for_a_free_pooled_reader(store, monkeypatch):
    holder = store.holder()
    with _read_pool_exhausted(holder), _connection_held(holder):
        monkeypatch.setattr(_readpool, "_READ_POOL_WAIT_S", 5.0)
        started = time.monotonic()
        with pytest.raises(TranscriptReadTimedOut):
            store.messages.read_transcript(SESSION, TranscriptRead(deadline_s=0.05))
        assert time.monotonic() - started < 2


def test_a_bounded_read_leaves_the_connection_as_it_found_it(store, reading):
    holder = store.holder() if reading is store.messages else reading._store.holder()

    def state():
        with holder._read_ctx() as conn:
            return conn.in_transaction, conn.execute("PRAGMA busy_timeout").fetchone()[0]

    before = state()
    with pytest.raises(TranscriptTooLarge):
        reading.read_transcript(SESSION, TranscriptRead(max_bytes=1, deadline_s=30.0))
    assert reading.read_transcript(SESSION, TranscriptRead(max_bytes=100, deadline_s=30.0))
    assert state() == before
    store.messages.append(SESSION, NewMessage(role="assistant", content="after", timestamp=3.0))
    assert len(reading.read_transcript(SESSION)) == 2


def test_the_byte_limit_counts_every_segment_a_display_read_shows(store, monkeypatch):
    """A display read also crosses the reset Hermes made when the chat ran out of room, so its count does too."""
    monkeypatch.setattr(store_messages, "is_overflow_reset", lambda holder, child, parent: True)
    store.sessions.end(SESSION, "session_reset")
    child = SessionId("deadline-session-after-reset")
    store.sessions.create(NewSession(session_id=child, source="cli", parent_session_id=SESSION))
    store.messages.append(child, NewMessage(role="user", content="again", timestamp=5.0))
    display = {"view": TranscriptView.DISPLAY, "include_lineage": True}
    assert [row.content for row in store.messages.read_transcript(child, TranscriptRead(**display))] == ["hello", "again"]
    with pytest.raises(TranscriptTooLarge) as refused:
        store.messages.read_transcript(child, TranscriptRead(max_bytes=7, **display))
    assert refused.value.byte_count == 10
    assert len(store.messages.read_transcript(child, TranscriptRead(include_lineage=True, max_bytes=7))) == 1


def _compacted_with_an_edit(store) -> None:
    """A reply that lives on in the merged summary row, and an edited message, whose display slot the edit cleared."""
    holder = store.holder()
    store_messages.append_messages_batch(holder, SESSION, [
        {"role": role, "content": content, "timestamp": at} for role, content, at in (
            ("assistant", "REPLY-ONE", 2.0), ("user", "turn two", 3.0), ("assistant", "REPLY-TWO", 4.0))])
    live = store_messages.get_messages_as_conversation(holder, SESSION, include_row_ids=True)
    carrier = {**live[1], "_compressed_summary": True, "content": (
        f"{_MERGED_PRIOR_CONTEXT_HEADER}\nREPLY-ONE\n\n{_MERGED_SUMMARY_DELIMITER}\n\n{SUMMARY_PREFIX}\nsummary\n\n"
        f"{_SUMMARY_END_MARKER}")}
    store_messages.archive_and_compact(holder, SESSION, [live[0], carrier, *live[2:]])
    edited = store.messages.append(SESSION, NewMessage(role="user", content="@file", timestamp=5.0))
    assert store.messages.set_user_message_content(SESSION, edited, "the file")


@pytest.mark.parametrize("bounds", _BOUNDS)
def test_a_bounded_display_read_after_an_edit_shows_what_the_unbounded_read_shows(store, bounds):
    _compacted_with_an_edit(store)
    bounded = store.messages.read_transcript(SESSION, TranscriptRead(view=TranscriptView.DISPLAY, **bounds))
    assert bounded == store.messages.read_transcript(SESSION, TranscriptRead(view=TranscriptView.DISPLAY))
    assert sum("REPLY-ONE" in str(row.content) for row in bounded) == 1


@pytest.mark.parametrize("bounds", _BOUNDS)
def test_a_read_only_bounded_display_read_shows_what_its_unbounded_read_shows(store, bounds):
    _compacted_with_an_edit(store)
    with open_persistence_reader(store.holder().db_path) as reader:
        bounded = reader.messages.read_transcript(SESSION, TranscriptRead(view=TranscriptView.DISPLAY, **bounds))
        assert bounded == reader.messages.read_transcript(SESSION, TranscriptRead(view=TranscriptView.DISPLAY))


def _missing_slots(store) -> int:
    return store.holder()._read_one("SELECT COUNT(*) FROM messages WHERE display_order IS NULL")[0]


def test_a_read_over_its_byte_limit_is_refused_before_the_index_backfill(store):
    _unindexed(store)
    with pytest.raises(TranscriptTooLarge):
        store.messages.read_transcript(SESSION, TranscriptRead(view=TranscriptView.DISPLAY, max_bytes=1))
    assert _missing_slots(store) == 2


def test_a_deadline_ends_the_index_backfill_and_stores_nothing(store, monkeypatch):
    _unindexed(store)
    real = store_messages.reconcile_display_orders

    def slow(holder, conn, session_id):
        real(holder, conn, session_id)
        conn.execute(_SLOW_SQL).fetchone()

    monkeypatch.setattr(store_messages, "reconcile_display_orders", slow)
    started = time.monotonic()
    with pytest.raises(TranscriptReadTimedOut):
        store.messages.read_transcript(SESSION, TranscriptRead(view=TranscriptView.DISPLAY, deadline_s=0.2))
    assert time.monotonic() - started < 5
    assert _missing_slots(store) == 2


def test_an_index_that_keeps_losing_slots_is_a_transient_failure_not_a_partial_page(store, monkeypatch):
    _unindexed(store)
    monkeypatch.setattr(store_messages, "reconcile_display_orders", lambda *args: None)
    with pytest.raises(TransientStoreError):
        store.messages.read_transcript(SESSION, TranscriptRead(view=TranscriptView.DISPLAY, max_bytes=1000))


def test_a_deadline_ends_the_wait_for_a_store_another_connection_locked(store):
    path = store.holder().db_path
    store.holder().close()
    other = sqlite3.connect(path, isolation_level=None)
    try:
        assert other.execute("PRAGMA journal_mode=DELETE").fetchone()[0] == "delete"
        with open_persistence_reader(path) as reader:
            holder = _reader_holder(reader)
            before = holder._conn.execute("PRAGMA busy_timeout").fetchone()[0]
            other.execute("BEGIN EXCLUSIVE")
            started = time.monotonic()
            with pytest.raises(TranscriptReadTimedOut):
                reader.messages.read_transcript(SESSION, TranscriptRead(deadline_s=0.1))
            assert time.monotonic() - started < 2
            other.execute("ROLLBACK")
            assert holder._conn.execute("PRAGMA busy_timeout").fetchone()[0] == before
    finally:
        other.close()


def test_a_read_whose_transaction_ends_early_raises_instead_of_mixing_generations(store, monkeypatch):
    count = sqlite_messages.transcript_body_bytes

    def count_then_lose_the_transaction(holder, *args, **kwargs):
        counted = count(holder, *args, **kwargs)
        holder._pinned_read_conn().execute("ROLLBACK")
        return counted

    monkeypatch.setattr(sqlite_messages, "transcript_body_bytes", count_then_lose_the_transaction)
    with pytest.raises(TransientStoreError):
        store.messages.read_transcript(SESSION, TranscriptRead(max_bytes=1000))


def test_a_bounded_lineage_read_does_not_wait_for_queued_token_writes(store, monkeypatch):
    holder = store.holder()
    monkeypatch.setattr(holder, "flush_token_counts", lambda *args, **kwargs: pytest.fail("waited for the token writer"))
    assert len(store.messages.read_transcript(SESSION, TranscriptRead(include_lineage=True, max_bytes=1000))) == 1
