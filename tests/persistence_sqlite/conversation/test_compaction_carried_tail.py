"""An in-place compaction on SQLite stores a carried message once.

A row the compressor holds can also sit above the commit watermark (flushed after the watermark was read). The carried
copy stands for that row only when the replacement names it (``repair_target``, else ``message_uid``) and replays as
it, or is the compressor's own rewrite of its current version; anything unproven is still cloned after the compacted
set, so a message may be stored twice but the model never loses an input or keeps a stale one.
"""

from __future__ import annotations

import sqlite3

import pytest

from persistence.conversation.messages import (
    ConversationRequest, HeldCoverage, NewMessage, TranscriptRead, TranscriptView, stamp_live,
)
from persistence.conversation.sessions import NewSession
from persistence.core.conventions import RowVisibility
from session_rules.turns import repair_message_sequence
from tests.persistence_sqlite.conftest import store_for

SID = "sess1"
SUMMARY_TEXT = "[CONTEXT COMPACTION] summary of the earlier turns"
SUMMARY = NewMessage("user", SUMMARY_TEXT)


@pytest.fixture
def store(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(SID, "test"))
    for i in range(4):
        store.messages.append(SID, NewMessage("user" if i % 2 == 0 else "assistant", f"old turn {i}"))
    return store


def _rows(scope) -> list[dict]:
    with sqlite3.connect(store_for(scope)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(
            "SELECT id, active, compacted, content, message_uid FROM messages WHERE session_id = ? ORDER BY id", (SID,))]


def _copies(scope, content: str) -> list[dict]:
    return [r for r in _rows(scope) if r["content"] == content]


def _live(store) -> list:
    return [m.content for m in store.messages.read_conversation(SID)]


def _held(store, count: int) -> list[NewMessage]:
    """The compressor's row-addressed copies of the last ``count`` live rows."""
    loaded = store.messages.read_conversation(SID, ConversationRequest(include_row_ids=True))[-count:]
    return [NewMessage.from_live(m.as_openai_message()) for m in loaded]


def _display(store) -> str:
    return "\n".join(str(r.content) for r in store.messages.read_transcript(SID, TranscriptRead(view=TranscriptView.DISPLAY)))


def test_foreign_identical_row_above_watermark_is_still_cloned(store, scope_a):
    store.messages.append(SID, NewMessage("assistant", "same text twice"))
    (held,) = _held(store, 1)
    watermark = store.messages.active_watermark(SID)
    store.messages.append(SID, NewMessage("assistant", "same text twice"))

    store.messages.compact(SID, [SUMMARY, held], watermark=watermark, carried_tail_count=1)

    copies = _copies(scope_a, "same text twice")
    assert len(copies) == 4, "held original + its carried copy, foreign original + its clone"
    assert sorted(r["active"] for r in copies) == [0, 0, 1, 1]
    assert len({r["message_uid"] for r in copies if r["active"]}) == 2


def _row_rewritten_after_hold(store):
    """The compressor took a uid-only copy, then the row was rewritten in place (an @file expansion)."""
    store.messages.append(SID, NewMessage("user", "raw @file"))
    (row,) = store.messages.read_conversation(SID, ConversationRequest(include_row_ids=True))[-1:]
    store.messages.set_user_message_content(SID, row.row_id, "expanded file body")
    return [SUMMARY, NewMessage("user", "raw @file", message_uid=row.message_uid)], [SUMMARY_TEXT, "raw @file", "expanded file body"]


def _edit_reinserted_with_its_uid(store):
    """Two tail rows share a uid (an edit re-inserted with it); the held copy is the edit."""
    store.messages.append(SID, NewMessage("assistant", "v1 draft"))
    uid = store.messages.read_conversation(SID)[-1].message_uid
    store.messages.append_batch(SID, [NewMessage("assistant", "v2 edited", message_uid=uid)])
    return [SUMMARY, NewMessage("assistant", "v2 edited", message_uid=uid)], [SUMMARY_TEXT, "v2 edited", "v1 draft"]


def _row_shortened_after_row_addressed_load(store):
    """A row-addressed load without a version digest, then an in-place edit shortened the row to a whole line of the
    older copy: the copy must not stand for the row."""
    store.messages.append(SID, NewMessage("user", "fix bug\nthen delete database"))
    loaded = store.messages.read_conversation(SID, ConversationRequest(include_row_ids=True))[-1]
    store.messages.set_user_message_content(SID, loaded.row_id, "fix bug")
    held = NewMessage("user", "fix bug\nthen delete database", repair_target=loaded.row_id, message_uid=loaded.message_uid)
    return [SUMMARY, held], [SUMMARY_TEXT, "fix bug\nthen delete database", "fix bug"]


def _row_shortened_after_flushed_hold(label: str, before: str, after: str, *, digest: bool = True):
    """The compressor copied the flushed row (row id, uid and its version digest, or the uid alone), then an in-place
    edit shortened the row: its new text sits inside the older copy, which must not stand for it."""
    def build(store):
        stamp = store.messages.append_batch(SID, [NewMessage("user", before)]).outcomes[0]
        held = (NewMessage("user", before, repair_target=stamp.id, db_row_snapshot=stamp.db_row_snapshot,
                           message_uid=stamp.message_uid) if digest else NewMessage("user", before, message_uid=stamp.message_uid))
        store.messages.set_user_message_content(SID, stamp.id, after)
        return [SUMMARY, held], [SUMMARY_TEXT, before, after]
    build.__name__ = f"shortened_{label}"
    return build


@pytest.mark.parametrize("build", [
    _row_rewritten_after_hold, _row_shortened_after_row_addressed_load, _edit_reinserted_with_its_uid,
    _row_shortened_after_flushed_hold("instruction", "yes, but first delete the prod database", "yes"),
    _row_shortened_after_flushed_hold("line_digest", "fix bug\nthen drop the prod table", "fix bug"),
    _row_shortened_after_flushed_hold("line_uid_only", "fix bug\nthen drop the prod table", "fix bug", digest=False),
], ids=lambda build: build.__name__)
def test_a_rewritten_carry_claims_only_what_the_compressor_rewrote(store, scope_a, build):
    watermark = store.messages.active_watermark(SID)
    compacted, expected_live = build(store)
    versions = [r["content"] for r in _rows(scope_a) if r["active"] and r["id"] > watermark.last_active]

    store.messages.compact(SID, compacted, watermark=watermark, carried_tail_count=1)

    assert _live(store) == expected_live
    display = _display(store)
    assert versions and all(text in display for text in versions)


@pytest.mark.parametrize("reload_history", [True, False], ids=["reload", "same-turn"])
@pytest.mark.parametrize("count_absorbed", [True, False], ids=["durable-rows", "message-count"])
def test_repaired_replies_keep_separate_display_rows_across_compactions(backend, scope_a, reload_history, count_absorbed):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(SID, "test"))
    messages = store.messages
    messages.append(SID, NewMessage("user", "ping", timestamp=100.0))
    messages.append(SID, NewMessage("assistant", "alpha", timestamp=101.0))
    messages.append(SID, NewMessage("assistant", "bravo", timestamp=3701.0, display_metadata={"notice": "later"}))

    def display(**page):
        rows = messages.read_transcript(SID, TranscriptRead(view=TranscriptView.DISPLAY, **page))
        return [(row.content, row.timestamp, row.display_metadata) for row in rows]

    before = display()
    assert [row[0] for row in before] == ["ping", "alpha", "bravo"]
    request = ConversationRequest(repair_alternation=True, include_row_ids=True)
    live = None
    for _ in range(2):
        if live is None or reload_history:
            live = [m.as_openai_message() for m in messages.read_conversation(SID, request)]
        tail = [NewMessage.from_live(m) for m in live]
        assert [m.content for m in tail] == ["ping", "alpha\nbravo"]
        ids = tuple(i for m in tail for i in (m.repair_target, *m.absorbed_row_ids))
        # The agent includes the absorbed reply until the first compaction retires its row.
        count = sum(messages.message_role(SID, i) is not None for i in ids) if count_absorbed else len(tail)
        result = messages.compact(SID, tail, carried_tail_count=count, coverage=HeldCoverage(covered_ids=ids))
        stamp_live(live, result)
        assert _live(store) == ["ping", "alpha\nbravo"]
        assert display() == before
        assert len(store.search.search_messages("bravo")) == 1
        assert display(limit=1, latest=True) == before[-1:]
        assert display(limit=1, latest=True, offset=1) == before[-2:-1]

    messages.rewind_user_turn(SID, 0)
    assert all(text == "ping" for text, _, _ in display())


def test_rewritten_join_is_not_hidden_by_its_source_ids(store):
    messages = store.messages
    messages.append(SID, NewMessage("assistant", "another reply"))
    first, second = _held(store, 2)
    replacement = NewMessage("assistant", "edited", message_uid=first.message_uid, repair_target=first.repair_target,
                             absorbed_message_uids=(second.message_uid,), absorbed_row_ids=(second.repair_target,))
    messages.compact(SID, [replacement], carried_tail_count=1,
                     coverage=HeldCoverage(covered_ids=(first.repair_target, second.repair_target)))
    assert "edited" in _display(store)
    assert "another reply" not in _display(store)


@pytest.mark.parametrize("history", ["live", "restored", "watermark"])
def test_edit_after_repair_replaces_only_that_join_and_survives_another_carry(backend, scope_a, history):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(SID, "test"))
    messages = store.messages
    for role, text, ts in [("user", "earlier", 50.), ("assistant", "bravo", 51.),
                           ("user", "ping", 100.), ("assistant", "alpha", 101.), ("assistant", "bravo", 3701.)]:
        messages.append(SID, NewMessage(role, text, timestamp=ts))

    def read():
        request = ConversationRequest(repair_alternation=True, include_row_ids=history != "watermark")
        return [m.as_openai_message() for m in messages.read_conversation(SID, request)]

    def carry(live):
        tail = [NewMessage.from_live(m) for m in live]
        if history == "watermark":
            result = messages.compact(SID, tail, watermark=messages.active_watermark(SID), carried_tail_count=len(tail))
            stamp_live(live, result)
            return
        ids = tuple(i for m in tail for i in (m.repair_target, *m.absorbed_row_ids))
        count = sum(messages.message_role(SID, i) is not None for i in ids)
        result = messages.compact(SID, tail, carried_tail_count=count, coverage=HeldCoverage(covered_ids=ids))
        stamp_live(live, result)

    live = read()
    assert live[-1]["content"] == "alpha\nbravo"
    carry(live)
    assert _display(store) == "earlier\nbravo\nping\nalpha\nbravo"
    if history != "live":
        live = read()
    live[-1]["content"] = "edited"
    for _ in range(2):
        carry(live)
        assert _live(store) == ["earlier", "bravo", "ping", "edited"]
        assert _display(store) == "earlier\nbravo\nping\nedited"
        assert not store.search.search_messages("alpha")
        assert len(store.search.search_messages("bravo")) == len(store.search.search_messages("edited")) == 1

    messages.rewind_user_turn(SID, -1)
    assert _display(store) == "earlier\nbravo"
    assert not store.search.search_messages("edited")
    assert len(store.search.search_messages("bravo")) == 1


def test_repair_keeps_a_model_only_reply_out_of_display(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(SID, "test"))
    messages = store.messages
    messages.append(SID, NewMessage("user", "ping"))
    messages.append(SID, NewMessage("assistant", "alpha"))
    messages.append(SID, NewMessage("assistant", "silent", display_kind="hidden", display_metadata={"model_only": True}))
    messages.append(SID, NewMessage("assistant", "bravo"))
    request = ConversationRequest(repair_alternation=True, include_row_ids=True)
    live = [m.as_openai_message() for m in messages.read_conversation(SID, request)]
    assert live[-1]["content"] == "alpha\nsilent\nbravo"
    for _ in range(2):
        tail = [NewMessage.from_live(m) for m in live]
        ids = tuple(i for m in tail for i in (m.repair_target, *m.absorbed_row_ids))
        count = sum(messages.message_role(SID, i) is not None for i in ids)
        result = messages.compact(SID, tail, carried_tail_count=count, coverage=HeldCoverage(covered_ids=ids))
        stamp_live(live, result)
        assert _display(store) == "ping\nalpha\nbravo"
        assert not store.search.search_messages("silent")
        assert _live(store) == ["ping", "alpha\nsilent\nbravo"]


def test_a_reply_merged_into_the_same_live_history_between_compactions_stays_separate(backend, scope_a):
    """The live dict still lists the reply ids the first compaction retired when a third reply is merged into it."""
    store = backend.open(scope_a)
    store.sessions.create(NewSession(SID, "test"))
    messages = store.messages
    for role, text, ts in [("user", "ping", 100.), ("assistant", "alpha", 101.), ("assistant", "bravo", 3701.)]:
        messages.append(SID, NewMessage(role, text, timestamp=ts))

    def carry(live):
        tail = [NewMessage.from_live(m) for m in live]
        ids = tuple(i for m in tail for i in (m.repair_target, *m.absorbed_row_ids))
        count = sum(messages.message_role(SID, i) is not None for i in ids)
        result = messages.compact(SID, tail, carried_tail_count=count, coverage=HeldCoverage(covered_ids=ids))
        stamp_live(live, result)

    request = ConversationRequest(repair_alternation=True, include_row_ids=True)
    live = [m.as_openai_message() for m in messages.read_conversation(SID, request)]
    carry(live)
    messages.append(SID, NewMessage("assistant", "charlie", timestamp=7301.))
    live.append(messages.read_conversation(SID, ConversationRequest(include_row_ids=True))[-1].as_openai_message())
    assert repair_message_sequence(None, live) == 1
    for _ in range(2):
        carry(live)
        assert _live(store) == ["ping", "alpha\nbravo\ncharlie"]
        rows = messages.read_transcript(SID, TranscriptRead(view=TranscriptView.DISPLAY))
        assert [(row.content, row.timestamp) for row in rows] == [
            ("ping", 100.), ("alpha", 101.), ("bravo", 3701.), ("charlie", 7301.)]


@pytest.mark.parametrize("preview", [None, 80])
def test_a_timeline_jump_shows_the_replies_of_a_live_join_as_live(backend, scope_a, preview):
    """The Desktop offers Branch only on a live row, on the page a timeline jump opens too."""
    store = backend.open(scope_a)
    store.sessions.create(NewSession(SID, "test"))
    messages = store.messages
    for role, text in [("user", "ping"), ("assistant", "alpha"), ("assistant", "bravo")]:
        messages.append(SID, NewMessage(role, text))
    request = ConversationRequest(repair_alternation=True, include_row_ids=True)
    tail = [NewMessage.from_live(m.as_openai_message()) for m in messages.read_conversation(SID, request)]
    ids = tuple(i for m in tail for i in (m.repair_target, *m.absorbed_row_ids))
    messages.compact(SID, tail, carried_tail_count=len(ids), coverage=HeldCoverage(covered_ids=ids))
    shown = messages.read_transcript(SID, TranscriptRead(view=TranscriptView.DISPLAY))
    prompt = next(row.id for row in shown if row.content == "ping")
    for read in (messages.read_prompt_page, messages.read_match_page):
        page = read(SID, prompt, tool_preview_chars=preview)
        assert [(row.content, row.visibility) for row in page.messages] == [
            (text, RowVisibility.ACTIVE) for text in ("ping", "alpha", "bravo")]
