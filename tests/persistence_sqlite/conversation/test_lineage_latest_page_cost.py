"""The newest page of a rotated lineage does not run the whole-lineage read (#164919).

Desktop opens a chat with ``GET /api/sessions/{id}/messages?include_compacted=true&limit=120&order=latest``,
which reads the compression lineage. That read ran the display dedupe over every row of every
segment before keeping one page, so a 34-segment chat took seconds per page and a burst of opens
held the gateway's default executor for minutes. The latest page is now read from the newest
segments only, and it must still be the page the whole-lineage read cuts.
"""

import json
from contextlib import contextmanager

import pytest

from persistence.conversation.messages import TranscriptView
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.compression import publish_compression_child
from persistence.sqlite.conversation._store import rare_rows, transcript_paging, usage
from persistence.sqlite.conversation._store.timeline import get_session_timeline
from persistence.sqlite.conversation._store.messages import append_messages_batch, deactivate_message
from persistence.sqlite.conversation._store.sessions import create_session
from persistence.sqlite.conversation._store.todo import get_latest_todo_result
from persistence.sqlite.conversation._store.transcript_paging import get_messages_page
from persistence.sqlite.conversation._store.usage import prompt_cache_generation

SEGMENTS = 6
TIP_ROWS = 40
CARRIED = 3
PAGE = 15


def _seed(db: StoreHolder, ancestor_rows: int) -> str:
    """A ``SEGMENTS``-segment rotated lineage: *ancestor_rows* messages per earlier segment, ``TIP_ROWS`` in the tip."""
    clock = 1_780_000_000.0
    sid = "seg-00"
    create_session(db, sid, source="desktop")
    for seg in range(SEGMENTS):
        rows = []
        for i in range(TIP_ROWS if seg == SEGMENTS - 1 else ancestor_rows):
            clock += 1.0
            rows.append({"role": "user" if i % 2 == 0 else "assistant", "content": f"s{seg} m{i} " + "x" * 300,
                         "timestamp": clock})
        append_messages_batch(db, sid, rows)
        if seg == SEGMENTS - 1:
            return sid
        child = f"seg-{seg + 1:02d}"
        tail = db._read_all("SELECT role, content, timestamp, message_uid FROM messages WHERE session_id = ? "
                            "ORDER BY id DESC LIMIT ?", (sid, CARRIED))
        publish_compression_child(db, parent_session_id=sid, child_session_id=child, source="desktop",
                                  messages=[dict(row) for row in reversed(tail)], require_compression_lease=False)
        sid = child
    return sid


def _page(db: StoreHolder, tip: str, before_cursor=None):
    return get_messages_page(db, tip, view=TranscriptView.DISPLAY, limit=PAGE, latest=True, include_ancestors=True,
                             before_cursor=before_cursor)


def _vm_steps(db: StoreHolder, read) -> int:
    """SQLite VM instructions *read* spends."""
    steps = 0

    def tick() -> int:
        nonlocal steps
        steps += 1
        return 0

    borrow = db._read_ctx

    @contextmanager
    def counted_read(**how):
        with borrow(**how) as conn:
            conn.set_progress_handler(tick, 1)
            try:
                yield conn
            finally:
                conn.set_progress_handler(None, 0)

    db._read_ctx = counted_read  # type: ignore[method-assign]
    try:
        read()
    finally:
        del db._read_ctx
    return steps


@pytest.fixture
def lineage(tmp_path):
    db = StoreHolder(tmp_path / "long.db")
    try:
        yield db, _seed(db, 400)
    finally:
        db.close()


def test_latest_page_does_not_run_the_whole_lineage_read(lineage):
    db, tip = lineage

    def latest_page():
        rows, has_more, _cursor = _page(db, tip)
        assert len(rows) == PAGE and has_more

    whole = _vm_steps(db, lambda: get_messages_page(db, tip, view=TranscriptView.DISPLAY, include_ancestors=True))
    # The earlier segments are probed for shared timestamps and uids only, never read and deduped.
    assert _vm_steps(db, latest_page) < 0.5 * whole


def _long_tip(tmp_path, rows: int) -> StoreHolder:
    """A rotated chat whose tip holds *rows* messages, the newest ones carried copies of archived rows."""
    db = StoreHolder(tmp_path / f"tip{rows}.db")
    create_session(db, "parent", source="desktop")
    append_messages_batch(db, "parent", [{"role": "user", "content": "first", "timestamp": 1.0}])
    publish_compression_child(db, parent_session_id="parent", child_session_id="tip", source="desktop",
                              messages=[{"role": "assistant", "content": "child", "timestamp": 2.0}],
                              require_compression_lease=False)
    create_session(db, "solo", source="desktop")
    for sid in ("solo", "tip"):
        append_messages_batch(db, sid, [{"role": "user" if i % 100 == 99 and i < 400 else "assistant",
                                         "content": f"m{i} " + "x" * 300, "timestamp": 10.0 + i} for i in range(rows)])
    carried = db._read_all("SELECT id, role, content, timestamp, message_uid FROM messages WHERE session_id = 'tip' "
                           "ORDER BY id DESC LIMIT 2", ())
    db._execute_write(lambda conn: conn.execute(
        "UPDATE messages SET active = 0, compacted = 1 WHERE session_id = 'tip'"))
    append_messages_batch(db, "tip", [{k: row[k] for k in ("role", "content", "timestamp", "message_uid")}
                                      for row in reversed(carried)])
    append_messages_batch(db, "tip", [{"role": "assistant", "content": f"new {i}", "timestamp": 1e6 + i}
                                      for i in range(4)])
    return db


@pytest.mark.parametrize("read", [
    lambda db: _page(db, "tip"), lambda db: get_latest_todo_result(db, "tip", max_chars=10_000),
    lambda db: get_session_timeline(db, "tip"), lambda db: get_session_timeline(db, "solo"),
], ids=["newest-page", "todo-plan", "prompt-timeline", "prompt-timeline-one-segment"])
def test_opening_a_chat_does_not_cost_more_as_its_tip_grows(tmp_path, read):
    """In-place compaction archives into one segment: a 45k-row chat took 12 s to resume, a 24k-row one 9 s to paint."""
    steps = []
    for rows in (400, 3200):
        db = _long_tip(tmp_path, rows)
        try:
            steps.append(_vm_steps(db, lambda db=db: read(db)))
        finally:
            db.close()
    assert steps[1] < 1.5 * steps[0]


def test_a_resume_counts_archived_rows_from_the_index(tmp_path):
    """The count is one index entry per archived row; the message bodies (stored before ``compacted``) stay unread."""
    db = _long_tip(tmp_path, 400)
    try:
        assert prompt_cache_generation(db, "tip") == 401
        with db._read_ctx() as conn:
            program = conn.execute("EXPLAIN " + usage._ARCHIVED_ROWS_SQL, ("tip",)).fetchall()
        table = next(row["p1"] for row in program if row["opcode"] == "OpenRead")
        assert not [row for row in program if row["opcode"] == "Column" and row["p1"] == table]
    finally:
        db.close()


def test_an_upgraded_store_restores_the_plan_at_every_point_of_the_walk(tmp_path, monkeypatch):
    """A store with history gets the rare-row table on the housekeeping tick, newest rows first; a plan is found
    whether the walk has reached it, not reached it, or it was written meanwhile."""
    db = _long_tip(tmp_path, 400)
    try:
        def plan(text: str, at: float) -> str:
            result = json.dumps({"todos": [{"id": "1", "content": text, "status": "pending"}], "revision": 1})
            call = {"id": text, "type": "function", "function": {"name": "todo", "arguments": "{}"}}
            append_messages_batch(db, "tip", [
                {"role": "assistant", "content": "", "tool_calls": [call], "timestamp": at},
                {"role": "tool", "content": result, "tool_name": "todo", "tool_call_id": text, "timestamp": at + 1}])
            return result

        def restored() -> str | None:
            return get_latest_todo_result(db, "tip", max_chars=10_000)

        old = plan("old", 2e6)
        append_messages_batch(db, "tip", [{"role": "user", "content": f"later {i}", "timestamp": 3e6 + i} for i in range(90)])
        db._execute_write(lambda conn: [conn.execute(sql) for sql in (
            "DROP TRIGGER messages_rare_rows_insert", "DROP TRIGGER messages_rare_rows_update", "DROP TABLE message_rare_rows")])
        assert restored() == old
        monkeypatch.setattr(rare_rows, "_BACKFILL_CHUNK", 50)
        ticks = iter(range(1000))
        monkeypatch.setattr(rare_rows.time, "monotonic", lambda: next(ticks))
        covered = []
        while not covered or covered[-1]:
            rare_rows.backfill_rare_rows(db, budget_s=2)  # one chunk a tick
            covered.append(db._read_retrying_ioerr(rare_rows.covered_from))
            assert restored() == old
        assert len(covered) > 3 and covered == sorted(covered, reverse=True)
        assert restored() == old
        new = plan("new", 4e6)
        assert restored() == new
    finally:
        db.close()


def test_a_walk_through_a_long_tip_is_the_whole_display(tmp_path):
    db = _long_tip(tmp_path, 400)
    try:
        whole, _more, _cursor = get_messages_page(db, "tip", view=TranscriptView.DISPLAY, include_ancestors=True)
        walked, cursor, more = [], None, True
        while more:
            rows, more, cursor = _page(db, "tip", cursor)
            walked[:0] = rows
        assert [(row["id"], row["content"]) for row in walked] == [(row["id"], row["content"]) for row in whole]
        assert len(whole) == 406
    finally:
        db.close()


def _recompacted_tip(tmp_path, rows: int) -> StoreHolder:
    """A chat compacted in place twice: each time the first messages of the tip are carried behind all it archived."""
    db = _long_tip(tmp_path, rows)
    for generation in range(2):
        head = db._read_all("SELECT role, content, timestamp, message_uid FROM messages WHERE session_id = 'tip' "
                            "AND timestamp BETWEEN 10 AND 17 GROUP BY message_uid ORDER BY MIN(id)", ())
        db._execute_write(lambda conn: conn.execute(
            "UPDATE messages SET active = 0, compacted = 1 WHERE session_id = 'tip' AND active = 1"))
        append_messages_batch(db, "tip", [dict(row) for row in head])
        append_messages_batch(db, "tip", [{"role": "assistant", "content": f"g{generation} {i}",
                                           "timestamp": 2e6 + 100 * generation + i} for i in range(6)])
    return db


def test_a_just_compacted_chat_opens_without_reading_all_of_it(tmp_path, monkeypatch):
    """The first messages a compaction carries to the end of the tip sent each page after it to the whole-lineage
    read: an 18k-row chat took 5-16 s to open, with "Reconnecting this chat" over the composer."""
    steps = []
    for rows in (400, 3200):
        db = _recompacted_tip(tmp_path, rows)
        try:
            steps.append(_vm_steps(db, lambda db=db: _page(db, "tip")))
            walks = []
            for reader in (transcript_paging.read_lineage_tail_page, lambda *_args, **_kwargs: None):
                with monkeypatch.context() as patched:
                    patched.setattr(transcript_paging, "read_lineage_tail_page", reader)
                    pages, cursor, more = [], None, True
                    while more:
                        page, more, cursor = _page(db, "tip", cursor)
                        pages.append(([(row["id"], row["timestamp"]) for row in page], cursor and cursor.encode()))
                walks.append(pages)
            assert walks[0] == walks[1]
        finally:
            db.close()
    assert steps[1] < 1.5 * steps[0]


def test_a_rewritten_message_an_old_rotation_trimmed_stays_on_its_page(tmp_path, monkeypatch):
    """The full read skips the tip's trimmed copy for the parent's original, so the rewrite owns a late slot. Judged by
    the tip alone it looked like a copy shown earlier, and no page held it."""
    db = StoreHolder(tmp_path / "trimmed.db")
    try:
        create_session(db, "parent", source="desktop")
        append_messages_batch(db, "parent", [{"role": "user", "content": "question", "timestamp": 1.0},
                                             {"role": "assistant", "content": "  answer  ", "timestamp": 2.0}])
        publish_compression_child(db, parent_session_id="parent", child_session_id="tip", source="desktop",
                                  messages=[{"role": "user", "content": "child", "timestamp": 3.0}],
                                  require_compression_lease=False)
        copy = {"role": "assistant", "timestamp": 2.0, "message_uid": _uid(db, "  answer  ")}
        append_messages_batch(db, "tip", [{**copy, "content": "answer"}, *(
            {"role": "assistant", "content": f"m{i}", "timestamp": 10.0 + i} for i in range(200))])
        db._execute_write(lambda conn: conn.execute(
            "UPDATE messages SET active = 0, compacted = 1 WHERE session_id = 'tip'"))
        append_messages_batch(db, "tip", [{**copy, "content": "rewritten"}, *(
            {"role": "assistant", "content": f"new {i}", "timestamp": 1e3 + i} for i in range(5))])
        walks = []
        for reader in (transcript_paging.read_lineage_tail_page, lambda *_args, **_kwargs: None):
            monkeypatch.setattr(transcript_paging, "read_lineage_tail_page", reader)
            shown, cursor, more = [], None, True
            while more:
                rows, more, cursor = _page(db, "tip", cursor)
                shown.append(([(row["id"], row["content"], row["timestamp"]) for row in rows], cursor and cursor.encode()))
            walks.append(shown)
        assert walks[0] == walks[1]
        assert [content for rows, _cursor in walks[0] for _id, content, _at in rows].count("rewritten") == 1
    finally:
        db.close()


def test_cursor_walk_from_the_tip_is_the_whole_lineage_display(lineage):
    db, tip = lineage
    whole, _more, _cursor = get_messages_page(db, tip, view=TranscriptView.DISPLAY, include_ancestors=True)
    assert len(whole) == (SEGMENTS - 1) * 400 + TIP_ROWS
    walked, cursor = [], None
    while True:
        rows, has_more, cursor = _page(db, tip, cursor)
        walked[:0] = rows
        if not has_more:
            break
    assert [(row["id"], row["content"]) for row in walked] == [(row["id"], row["content"]) for row in whole]


OMIT_PAGE = 40
PLAIN_TOOL_OUTPUTS = 420


def _plain_tool_output_rows(count: int, start: float) -> list[dict]:
    """``terminal`` is no card name, so ``omit_tool_outputs`` drops every one of these real tool results."""
    return [{"role": "tool", "content": "y" * 600 + f" output {n}", "tool_name": "terminal",
             "tool_call_id": f"call-{n}", "timestamp": start + n} for n in range(count)]


def _lineage_ending_in_tool_outputs(tmp_path) -> StoreHolder:
    """A rotated lineage whose tip ends in more plain tool outputs than the tail's first window holds, plus the
    one kept card result (``clarify``) ``is_plain_tool_output`` keeps."""
    db = StoreHolder(tmp_path / "tool-outputs.db")
    create_session(db, "parent", source="desktop")
    append_messages_batch(db, "parent", [{"role": "user" if i % 2 == 0 else "assistant",
                                          "content": f"p{i} " + "x" * 300, "timestamp": 1_000.0 + i}
                                         for i in range(160)])
    carried = db._read_all("SELECT role, content, timestamp, message_uid FROM messages WHERE session_id = 'parent' "
                           "ORDER BY id DESC LIMIT 3", ())
    publish_compression_child(db, parent_session_id="parent", child_session_id="tip", source="desktop",
                              messages=[dict(row) for row in reversed(carried)], require_compression_lease=False)
    append_messages_batch(db, "tip", [{"role": "user" if i % 2 == 0 else "assistant",
                                       "content": f"c{i} " + "x" * 300, "timestamp": 2_000.0 + i}
                                      for i in range(120)])
    append_messages_batch(db, "tip", _plain_tool_output_rows(PLAIN_TOOL_OUTPUTS, 3_000.0))
    append_messages_batch(db, "tip", [
        {"role": "assistant", "content": "", "timestamp": 4_000.0,
         "tool_calls": [{"id": "card-1", "type": "function",
                         "function": {"name": "clarify", "arguments": "{}"}}]},
        {"role": "tool", "content": json.dumps({"question": "keep me", "options": ["a", "b"]}),
         "tool_name": "clarify", "tool_call_id": "card-1", "timestamp": 4_001.0}])
    append_messages_batch(db, "tip", [{"role": "user" if i % 2 == 0 else "assistant", "content": f"new {i}",
                                      "timestamp": 5_000.0 + i} for i in range(6)])
    return db


def _omitting_walk(db: StoreHolder, *, tool_preview_chars=None) -> list[tuple]:
    """The whole walk, oldest first, as ``(id, role, tool_name, content, timestamp)`` per shown message."""
    pages, cursor, more = [], None, True
    while more:
        rows, more, cursor = get_messages_page(db, "tip", view=TranscriptView.DISPLAY, limit=OMIT_PAGE, latest=True,
                                               include_ancestors=True, before_cursor=cursor,
                                               omit_tool_outputs=True, tool_preview_chars=tool_preview_chars)
        pages[:0] = [(row["id"], row["role"], row["tool_name"], row["content"], row["timestamp"]) for row in rows]
    return pages


@pytest.mark.parametrize("tool_preview_chars", [None, 2048], ids=["whole-outputs", "preview"])
def test_latest_page_with_omit_tool_outputs_uses_bounded_tail_and_matches_whole_lineage(
        tmp_path, monkeypatch, tool_preview_chars):
    """``omit_tool_outputs=True`` pages through the bounded tail even when the tip's newest rows are all plain tool
    outputs, and every page is the one the whole-lineage read cuts."""
    db = _lineage_ending_in_tool_outputs(tmp_path)
    try:
        with monkeypatch.context() as mp:
            mp.setattr(transcript_paging, "read_lineage_tail_page", lambda *_args, **_kwargs: None)
            whole = _omitting_walk(db, tool_preview_chars=tool_preview_chars)
        # The 420 plain tool results are gone; the card result stays.
        kept = [row for row in whole if row[1] == "tool"]
        assert [(row[2], row[3]) for row in kept] == [
            ("clarify", json.dumps({"question": "keep me", "options": ["a", "b"]}))]
        with monkeypatch.context() as mp:
            mp.setattr(
                transcript_paging,
                "_display_set",
                lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("fell back to whole lineage")),
            )
            first, more, _cursor = get_messages_page(
                db, "tip", view=TranscriptView.DISPLAY, limit=OMIT_PAGE, latest=True,
                include_ancestors=True, omit_tool_outputs=True, tool_preview_chars=tool_preview_chars,
            )
        assert more and len(first) == OMIT_PAGE
        assert [(row["id"], row["role"], row["tool_name"], row["content"], row["timestamp"])
                for row in first] == whole[-OMIT_PAGE:]
        walked = _omitting_walk(db, tool_preview_chars=tool_preview_chars)
        assert len(walked) > 2 * OMIT_PAGE
        assert walked == whole
    finally:
        db.close()


def _uid(db: StoreHolder, content: str) -> str:
    return db._read_one("SELECT message_uid FROM messages WHERE content = ?", (content,))[0]


def _carrier_on_a_parent_uid(db: StoreHolder) -> None:
    """A summary carrier holding its parent message's uid, with its own timestamp: it folds onto that row."""
    append_messages_batch(db, "child", [
        {"role": "user", "content": "wrapped", "timestamp": 102.0, "message_uid": _uid(db, "original"),
         "_compressed_summary": True},
        {"role": "assistant", "content": "child3", "timestamp": 103.0}])


def _copies_of_a_rewound_row(db: StoreHolder) -> None:
    """Two copies of a rewound row's uid: both messages take its durable id, and a cursor on the newer one
    stops at the older, which shares a parent timestamp."""
    append_messages_batch(db, "child", [{"role": "user", "content": "rewound", "timestamp": 102.0}])
    uid = _uid(db, "rewound")
    deactivate_message(db, "child", db._read_one("SELECT id FROM messages WHERE content = 'rewound'", ())[0])
    append_messages_batch(db, "child", [
        {"role": "assistant", "content": "older copy", "timestamp": 100.0, "message_uid": uid},
        *({"role": "user", "content": f"between {n}", "timestamp": 103.0 + n} for n in range(3)),
        {"role": "assistant", "content": "newer copy", "timestamp": 106.0, "message_uid": uid},
        {"role": "user", "content": "newest", "timestamp": 107.0}])


def _walk(db: StoreHolder) -> list:
    pages, cursor = [], None
    while True:
        rows, has_more, cursor = get_messages_page(db, "child", view=TranscriptView.DISPLAY, limit=2, latest=True,
                                                   include_ancestors=True, before_cursor=cursor)
        pages.append(([row["content"] for row in rows], has_more, cursor and cursor.encode()))
        if not has_more or len(pages) > 8:  # a cursor that steps back never ends the walk
            return pages


@pytest.mark.parametrize("shape", [_carrier_on_a_parent_uid, _copies_of_a_rewound_row])
def test_a_latest_page_walk_is_the_whole_lineage_reads_walk(tmp_path, monkeypatch, shape):
    """Rows the whole-lineage dedupe links across segments by uid, or by a durable id, not by a timestamp."""
    db = StoreHolder(tmp_path / "lineage.db")
    try:
        create_session(db, "parent", source="desktop")
        append_messages_batch(db, "parent", [{"role": "user", "content": "original", "timestamp": 100.0}])
        publish_compression_child(db, parent_session_id="parent", child_session_id="child", source="desktop",
                                  messages=[{"role": "assistant", "content": "child1", "timestamp": 101.0}],
                                  require_compression_lease=False)
        shape(db)
        walked = _walk(db)
        monkeypatch.setattr(transcript_paging, "read_lineage_tail_page", lambda *_args, **_kwargs: None)
        assert walked == _walk(db)
    finally:
        db.close()
