"""``TranscriptRead.deadline_s`` on the SQLite store interrupts a statement still running at the deadline, through the
holder's read deadline (a progress handler on the read connection), and the repository reports it as
``TranscriptReadTimedOut``; the handler is gone once the read ends."""

import sqlite3
import time

import pytest

from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptReadTimedOut
from persistence.conversation.sessions import NewSession
from persistence.core.identity import SessionId
from persistence.sqlite.conversation import messages as sqlite_messages

SESSION = SessionId("deadline-session")
# Runs for minutes unless interrupted.
_SLOW_SQL = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 2000000000) SELECT count(*) FROM n"


@pytest.fixture
def store(backend, scope_a):
    handle = backend.open(scope_a)
    handle.sessions.create(NewSession(session_id=SESSION, source="cli"))
    handle.messages.append(SESSION, NewMessage(role="user", content="hello", timestamp=1.0))
    return handle


def test_a_read_deadline_interrupts_a_running_statement(store):
    holder = store.holder()
    started = time.monotonic()
    with holder.read_deadline(started + 0.2), pytest.raises(sqlite3.OperationalError, match="interrupt"):
        holder._read_one(_SLOW_SQL)
    assert time.monotonic() - started < 5
    # The handler left with the block: the same connection pool serves an unbounded read again.
    assert holder._read_one("SELECT 1")[0] == 1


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
