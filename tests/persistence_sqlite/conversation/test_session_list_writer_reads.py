"""Recording a write for the session list costs the writer the same in a long chat as in a short one."""

import re
import sqlite3
from contextlib import closing, nullcontext

import pytest

from persistence.conversation.messages import NewMessage, ReplaceMode
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope

T = 1_790_000_000.0


def _message(n, role=None, **kw):
    return NewMessage(role=role or ("user", "assistant")[n % 2], content=f"message {n}", timestamp=T + n, **kw)


@pytest.fixture
def store(tmp_path):
    (tmp_path / "config.yaml").write_text("{}\n", encoding="utf-8")
    with open_persistence(profile_scope(home=tmp_path)) as opened:
        yield opened


def _chat(store, sid, size, opening=None):
    """*size* messages and a prompt. ``opening="assistant"``: no earlier message gives the list a preview."""
    store.sessions.create(NewSession(session_id=sid, source="cli"))
    store.messages.append_batch(sid, [_message(n, opening) for n in range(size)])
    return store.messages.append_batch(sid, [NewMessage(role="user", content=f"last of {sid}", timestamp=T + size)]).outcomes[0]


def _edit(store, sid, row):
    store.messages.set_user_message_content(sid, row.id, "edited")


def _edit_with_metadata(store, sid, row):
    store.messages.set_user_message_content(sid, row.id, "edited", {"job_prompt": "a job"})


def _merge(store, sid, row):
    store.messages.merge_message_display_metadata(sid, row.id, display_kind=None, display_metadata={"k": 1})


def _hide(store, sid, row):
    store.messages.merge_message_display_metadata(sid, row.id, display_kind="hidden")


def _hide_by_content(store, sid, row):
    assert store.messages.set_latest_matching_message_display_kind(
        sid, role="user", content=f"last of {sid}", display_kind="hidden")


def _flush_edit(store, sid, row):
    store.messages.append_batch(sid, [NewMessage(
        role="user", content="edited", timestamp=row.timestamp, repair_target=row.id, db_row_snapshot=row.db_row_snapshot)])


def _worker_edit(store, sid, row):
    from persistence.sqlite.workers._lifecycle import worker_user_content
    holder = store.sessions._store.holder()
    holder._execute_write(lambda conn: worker_user_content(holder, conn, sid, {"row_id": row.id, "content": "edited"}))


def _steps(store, write):
    """SQLite instructions one write runs, in units of 10."""
    conn, steps = store.sessions._store.holder()._conn, []
    conn.set_progress_handler(lambda: steps.append(1), 10)
    try:
        write()
    finally:
        conn.set_progress_handler(None, 0)
    return len(steps)


@pytest.mark.parametrize("opening", [None, "assistant"])
@pytest.mark.parametrize("edit", [_edit, _edit_with_metadata, _merge, _hide, _hide_by_content, _worker_edit])
def test_an_edit_reads_no_more_in_a_long_chat(store, edit, opening):
    short, long = _chat(store, "short", 40, opening), _chat(store, "long", 4000, opening)
    edit(store, *("short", short))  # the first write of a kind also prepares its statements
    short = _chat(store, "short2", 40, opening)
    few = _steps(store, lambda: edit(store, "short2", short))
    many = _steps(store, lambda: edit(store, "long", long))
    assert many <= few * 1.5 + 20, (few, many)


@pytest.mark.parametrize("opening", [None, "assistant"])
def test_recording_a_flushed_edit_adds_no_more_in_a_long_chat(store, monkeypatch, opening):
    """The flush itself reads the chat's message ids; what the list adds to it stays the same."""
    from persistence.sqlite.conversation._store import transcript_repair
    guard, added = transcript_repair.journaled_message, {}
    _flush_edit(store, "warm", _chat(store, "warm", 40, opening))
    for size in (40, 4000):
        steps = []
        for name, used in (("plain", lambda *_: nullcontext()), ("recorded", guard)):
            sid = f"{name}{size}"
            row = _chat(store, sid, size, opening)
            monkeypatch.setattr(transcript_repair, "journaled_message", used)
            steps.append(_steps(store, lambda sid=sid, row=row: _flush_edit(store, sid, row)))
        added[size] = steps[1] - steps[0]
    assert 0 < added[4000] <= added[40] * 1.5 + 20, added


def _clear(store, sid):
    store.messages.clear_transcript(sid)


def _replace(store, sid):
    store.messages.replace_transcript(sid, [_message(0), _message(1)], ReplaceMode.DESTRUCTIVE)


def _replace_active(store, sid):
    store.messages.replace_transcript(sid, [_message(0), _message(1)], ReplaceMode.PRESERVE_EXISTING_ARCHIVE)


def _compact(store, sid):
    store.messages.compact(sid, [_message(0), _message(1)])


@pytest.mark.parametrize("rewrite", [_clear, _replace, _replace_active, _compact])
def test_a_rewrite_reads_no_message_text_for_the_list(store, rewrite):
    """Under the write lock, message text is read only by id."""
    _chat(store, "warm", 10)
    rewrite(store, "warm")
    _chat(store, "chat", 200)
    conn, seen, inside = store.sessions._store.holder()._conn, [], False
    conn.set_trace_callback(seen.append)
    try:
        rewrite(store, "chat")
    finally:
        conn.set_trace_callback(None)
    assert any(s.lstrip().upper().startswith("BEGIN") for s in seen)
    reads = []
    for sql in seen:
        head = sql.lstrip().upper()
        inside = head.startswith("BEGIN") or (inside and not head.startswith(("COMMIT", "ROLLBACK")))
        if inside and re.match(r"(SELECT|WITH)\b", head) and re.search(r"\bcontent\b", sql) and "messages" in sql:
            reads.append(sql)
    assert [s for s in reads if not re.search(r"(?<!s\.)\bid\s+(IN\s*\(|=)", s)] == []


def _revision(store, home):
    with closing(sqlite3.connect(home / "state.db")) as conn:
        return conn.execute("SELECT MAX(revision) FROM sessions_change_journal").fetchone()[0]


def test_what_a_rewrite_or_an_edit_records(store, tmp_path):
    def recorded(write):
        before = _revision(store, tmp_path)
        write()
        return _revision(store, tmp_path) - before

    row = _chat(store, "chat", 40)
    assert recorded(lambda: _edit(store, "chat", row)) == 0  # an earlier prompt gives the preview
    assert recorded(lambda: _hide(store, "chat", row)) == 0
    first = store.messages.read_transcript("chat")[0].id
    assert recorded(lambda: store.messages.set_user_message_content("chat", first, "new preview")) == 1
    assert recorded(lambda: _compact(store, "chat")) == 1  # its counters say it: nothing is added
    assert recorded(lambda: _compact(store, "chat")) == 1  # the same counters as before: added here
    assert recorded(lambda: _replace(store, "chat")) == 1
    assert recorded(lambda: _clear(store, "chat")) == 1
