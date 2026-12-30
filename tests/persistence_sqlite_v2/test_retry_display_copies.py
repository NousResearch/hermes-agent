"""``/retry`` after a compaction shows the re-asked question once: the archived copy (in place) or the parent's copy
(rotation) of the exchange it replaced stays hidden in the full read and in every page; copies are told apart by
``message_uid``, so an equal message elsewhere stays.

Ported from legacy's ``tests/persistence_sqlite/conversation_store/test_retry_display_copies.py`` (main 8128cc95203,
af666e3dc2e, de11e0cfe66, a68e6584ef2, d7b26cd3e20) through the storage protocol, without its ``uid_index`` cases and
its SQLite-step case, which are legacy's own. The full read is ``read_conversation(view=DISPLAY, include_lineage=True)``
and the pages are ``read_transcript_page(view=DISPLAY, latest=True, limit=2, include_lineage=True)`` walked to the
start; the retry is ``replace_transcript(ARCHIVE_DROPPED)`` (legacy's ``replace_messages(archive_dropped=True)``, the
admission's rewrite being main's C4).
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pytest

import persistence_assembly
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import (
    ConversationRequest, NewMessage, ReplaceMode, TranscriptRead, TranscriptView,
)
from persistence.conversation.sessions import NewSession
from persistence.sqlite_v2 import _registry
from persistence.sqlite_v2._backend import SQLiteV2Backend
from persistence.sqlite_v2.conversation import _messages_display
from tests.persistence_sqlite_v2.test_stmt_budgets import store  # noqa: F401 -- the sqlite-v2 store fixture

CALL = [{"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]
OLD = [("user", "continue"), ("assistant", "first"), ("user", "look"), ("assistant", "looking"), ("tool", "output"),
       ("assistant", "done")]
LAST = [("user", "continue"), ("assistant", "old answer")]  # the same words as the first question
SUMMARY = {"role": "user", "content": "[CONTEXT SUMMARY] earlier work"}
NOTED = {"role": "assistant", "content": "[CONTEXT SUMMARY] noted"}


def _message(role: str, content: str) -> dict:
    return {"role": role, "content": content, **({"tool_calls": CALL} if content == "looking" else {}),
            **({"tool_call_id": "c1", "tool_name": "terminal"} if role == "tool" else {})}


def _new(rows: list[dict]) -> list[NewMessage]:
    return [NewMessage.from_live(dict(row)) for row in rows]


def _shown(rows: Any) -> list[tuple]:
    return [(row.role, row.content) for row in rows if "SUMMARY" not in str(row.content)]


def _pages(store: Any, sid: str) -> list[tuple]:
    rows: list[Any] = []
    cursor = None
    while True:
        page = store.messages.read_transcript_page(sid, TranscriptRead(
            view=TranscriptView.DISPLAY, limit=2, latest=True, include_lineage=True, before_cursor=cursor))
        rows[:0] = page.rows
        if not page.has_more:
            return _shown(rows)
        cursor = page.next_cursor


def _full(store: Any, sid: str) -> list[tuple]:
    return _shown(store.messages.read_conversation(sid, ConversationRequest(view=TranscriptView.DISPLAY,
                                                                            include_lineage=True)))


def _live(store: Any, sid: str, **request: Any) -> list[dict]:
    return [m.as_openai_message() for m in store.messages.read_conversation(
        sid, ConversationRequest(include_row_ids=True, **request))]


def _retry(store: Any, sid: str) -> None:
    store.messages.replace_transcript(sid, _new(_live(store, sid)[:-2]), ReplaceMode.ARCHIVE_DROPPED)


def _stored(store: Any, sids: set[str]) -> set[int]:
    return {int(row.id) for sid in sids for row in store.messages.read_transcript(
        sid, TranscriptRead(view=TranscriptView.ALL))}


def _rotate(store: Any, parent: str, child: str, messages: list[dict]) -> None:
    store.lineage.publish_compression_child(parent, CompressionChild(session_id=child, source="test"), _new(messages),
                                            require_compression_lease=False)


@pytest.mark.parametrize("compaction", ["in_place", "rotated", None])
def test_retry_does_not_revive_the_replaced_exchange(store: Any, compaction: Any):
    sid = "s"
    store.sessions.create(NewSession(sid, "test"))
    store.messages.append_batch(sid, _new([_message(*row) for row in OLD + LAST]))
    carried = _live(store, sid)
    if compaction == "in_place":
        store.messages.compact(sid, _new([SUMMARY, *carried[2:]]), carried_tail_count=len(carried) - 2)
    elif compaction == "rotated":
        sid = "child"
        _rotate(store, "s", sid, [SUMMARY, *carried[2:]])
    assert _full(store, sid) == _pages(store, sid) == OLD + LAST
    stored = _stored(store, {"s", sid})

    _retry(store, sid)
    assert _full(store, sid) == _pages(store, sid) == OLD
    store.messages.append(sid, NewMessage("user", "continue"))
    store.messages.append(sid, NewMessage("assistant", "new answer"))

    assert _full(store, sid) == _pages(store, sid) == [*OLD, ("user", "continue"), ("assistant", "new answer")]
    model = _shown(store.messages.read_conversation(sid, ConversationRequest()))
    assert model == [*(OLD[2:] if compaction else OLD), ("user", "continue"), ("assistant", "new answer")]
    # Nothing stored is deleted: the replaced exchange is only marked removed, as /undo marks it.
    assert stored <= _stored(store, {"s", sid})


@pytest.mark.parametrize("uids", ["carried", "new"])
def test_every_lineage_read_shows_a_carried_message_once(store: Any, uids: str):
    """The pages, the timeline and the jump to a prompt of a chat an older release split, its copied tail stored under
    the same uids or, by a still older one, under new ones."""
    store.sessions.create(NewSession("parent", "test"))
    store.messages.append_batch("parent", _new([_message(*row) for row in OLD + LAST]))
    tail = _live(store, "parent")[-2:]
    if uids == "new":
        tail = [{key: row[key] for key in ("role", "content", "timestamp")} for row in tail]
    _rotate(store, "parent", "child", [{**SUMMARY, "_compressed_summary": True}, *tail])
    store.messages.append("child", NewMessage("user", "next"))
    assert _pages(store, "child") == [*OLD, *LAST, ("user", "next")]
    active = store.messages.read_transcript("child", TranscriptRead(view=TranscriptView.ACTIVE, include_lineage=True,
                                                                    latest=True, limit=500))
    assert [row.content for row in active].count(LAST[0][1]) == 2      # asked twice, in OLD and in LAST

    prompts = [text for role, text in [*OLD, *LAST, ("user", "next")] if role == "user"]
    timeline = store.messages.read_session_timeline("child")
    assert [e.preview for e in timeline.entries] == prompts and timeline.total == len(prompts)
    paged, after = [], 0
    while (step := store.messages.read_session_timeline("child", limit=1, after_row_id=after)).entries:
        paged += [e.preview for e in step.entries]
        if (after := step.next_cursor) is None:
            break
    assert paged == prompts
    jump = store.messages.read_prompt_page("child", timeline.entries[-2].row_id, limit=2)
    assert [m.content for m in jump.messages] == [text for _role, text in LAST]
    display = store.messages.read_transcript("child", TranscriptRead(view=TranscriptView.DISPLAY, include_lineage=True))
    assert (jump.offset, jump.total, jump.has_newer) == (len(OLD), len(display), True)


def test_removing_a_merged_question_takes_its_archived_parts_back(store: Any):
    """Two unanswered questions restored as one merged row: retrying it hides both archived originals, in the pages
    as in the full read, and an equal question with its own uid stays."""
    store.sessions.create(NewSession("s", "test"))
    store.messages.append_batch("s", _new([_message(*row) for row in [
        ("user", "part two"), ("assistant", "first"), ("user", "part one"), ("user", "part two"), ("assistant", "old")]]))
    merged = _live(store, "s", repair_alternation=True)[2:]
    assert merged[0]["_absorbed_message_uids"]
    store.messages.compact("s", _new([SUMMARY, *merged]), carried_tail_count=0)
    _retry(store, "s")
    assert _full(store, "s") == _pages(store, "s") == [("user", "part two"), ("assistant", "first")]


@pytest.mark.parametrize("copied", [False, True])
def test_retry_keeps_an_equal_question_asked_in_the_same_second(store: Any, copied: bool):
    """Two equal questions of one segment on one clock tick (coarse imported history) are two messages: taking the
    second back keeps the first. *copied*: the child holds the parent's rows under new uids, as rotations stored
    them before the uid was carried; the parent's copy of only the replaced exchange goes too."""
    turns = [{"role": role, "content": content, "timestamp": 1780000000}
             for role, content in [*OLD[:2], ("user", "middle"), ("assistant", "second"), *LAST]]
    before = [{"role": "user", "content": "origin", "timestamp": 1779999990}]
    store.sessions.create(NewSession("parent", "test"))
    store.messages.append_batch("parent", _new(before + turns if copied else before))
    _rotate(store, "parent", "child", [SUMMARY, NOTED])
    store.messages.append_batch("child", _new(turns))
    kept = [(row["role"], row["content"]) for row in before + turns[:-2]]
    assert _pages(store, "child") == kept + LAST

    _retry(store, "child")
    assert _full(store, "child") == _pages(store, "child") == kept
    store.messages.append_batch("child", _new([_message("user", "continue"), _message("assistant", "new answer")]))
    assert _full(store, "child") == _pages(store, "child") == [*kept, ("user", "continue"), ("assistant", "new answer")]


def test_retry_keeps_a_new_equal_exchange_stored_before_the_carried_one(store: Any):
    """The child's own exchange precedes the parent's carried one, equal and on the same clock tick: the carried
    uid keeps the parent's number, so taking it back hides both of its copies and never the child's own."""
    exchange = [{"role": role, "content": content, "timestamp": 1780000000} for role, content in LAST]
    store.sessions.create(NewSession("parent", "test"))
    store.messages.append_batch("parent", _new([{"role": "user", "content": "origin", "timestamp": 1779999990},
                                                *exchange]))
    carried = _live(store, "parent")[1:]
    _rotate(store, "parent", "child", [SUMMARY, NOTED, *exchange, *carried])
    parent, child = ([row.message_uid for row in store.messages.read_transcript(sid)] for sid in ("parent", "child"))
    assert child[-2:] == parent[-2:] and not set(child[-4:-2]) & set(parent)  # child-only first, then carried

    _retry(store, "child")
    assert _full(store, "child") == _pages(store, "child") == [("user", "origin"), *LAST]
    store.messages.append_batch("child", _new([_message("user", "continue"), _message("assistant", "new answer")]))
    assert _full(store, "child") == _pages(store, "child") == [
        ("user", "origin"), *LAST, ("user", "continue"), ("assistant", "new answer")]


@contextmanager
def _opened(home: Path) -> Iterator[Any]:
    """A sqlite-v2 store over a fresh profile home (the ``store`` fixture's own steps), one per measured size."""
    home.mkdir()
    backend = SQLiteV2Backend({persistence_assembly.profile_scope(home=home).hermes_home_key: home / "state.db"})
    handle = backend.open(persistence_assembly.profile_scope(home=home))
    handle.ready()
    try:
        yield handle
    finally:
        backend.close()
        _registry.close_all()


def test_numbering_equal_messages_does_not_restart_for_each_one(tmp_path: Path):
    """Four times the equal messages on one clock tick cost about four times the work, not sixteen (bytecode steps
    of the numbering, not a clock), when a child carries them."""
    def steps(count: int) -> int:
        with _opened(tmp_path / str(count)) as handle:
            handle.sessions.create(NewSession("parent", "test"))
            handle.messages.append_batch("parent", _new([
                {"role": role, "content": content, "timestamp": 1780000000} for _ in range(count) for role, content in LAST]))
            carried = _live(handle, "parent")
            _rotate(handle, "parent", "child", [SUMMARY, *carried[count:]])
            _retry(handle, "child")
            total = [0]
            numbering = _messages_display.DigestCopies.__call__.__code__

            def trace(frame: Any, event: str, arg: Any) -> Any:
                if frame.f_code is not numbering:
                    return None
                frame.f_trace_opcodes = True
                total[0] += event == "opcode"
                return trace

            previous = sys.gettrace()
            sys.settrace(trace)
            try:
                page = handle.messages.read_transcript_page("child", TranscriptRead(
                    view=TranscriptView.DISPLAY, limit=4 * count, latest=True, include_lineage=True))
            finally:
                sys.settrace(previous)
            assert _shown(page.rows) == LAST * (count - 1)
            return total[0]

    small = steps(40)
    assert 0 < steps(160) < 8 * small
