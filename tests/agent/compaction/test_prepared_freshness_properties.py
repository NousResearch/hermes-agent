"""A prepared summary splices only over the text it summarised (``agent.compaction.modes.prepared``).

Real modules, real session store, no mocks. A window is planned on a persisted transcript (every row carries
its durable ``message_uid``); the summary is then offered to ``PreparedCompaction.take`` live, or saved on the
session row by ``save`` and loaded by the next state's ``restore`` before ``take``.

* A user or assistant row edited under the SAME uid, live or in the store before ``restore``: refused.
* The unchanged transcript, live or across the store: adopted.
* A tool result rewritten under its uid (prune or archive stub): adopted, the body is not what was said.
* Rows appended after the window's end: adopted, they join the tail.
* A rewind that truncates the window, or rewinds and retypes inside it under new uids: refused.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, Phase, given, settings, strategies as st

from agent.compaction.modes import prepared
from agent.compaction.context_compressor import ContextCompressor
from persistence.conversation.messages import NewMessage, ReplaceMode
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session

SETTINGS = settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
# Each draw opens its own store on a fresh home, so a failure is reported unshrunk: shrinking would reopen a
# store per candidate for minutes. The live properties above shrink the same cases cheaply.
DB_SETTINGS = settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow],
                       phases=(Phase.explicit, Phase.reuse, Phase.generate))
_SESSION = "S-FRESH"
_SUMMARY = "S."  # far smaller than any window, so the no-grow check never decides a case
_STUB = "[Tool output archived]"
_word = st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=1, max_size=12)


# --- transcripts -------------------------------------------------------------------------------------------


@st.composite
def _turns(draw: st.DrawFn) -> list[dict[str, Any]]:
    """User/assistant turns, some with a tool round; every row long enough that a window outweighs the summary."""
    rows: list[dict[str, Any]] = []
    for turn in range(draw(st.integers(2, 6))):
        rows.append({"role": "user", "content": f"user {turn} {draw(_word)} " + "u" * 300})
        if draw(st.booleans()):
            call = f"call{turn}"
            rows.append({"role": "assistant", "content": f"checking {turn}", "tool_calls": [
                {"id": call, "type": "function", "function": {"name": "read_file", "arguments": '{"path": "x"}'}}]})
            rows.append({"role": "tool", "tool_call_id": call, "name": "read_file",
                         "content": f"result {turn} {draw(_word)} " + "r" * 300})
        rows.append({"role": "assistant", "content": f"answer {turn} {draw(_word)} " + "a" * 300})
    return rows


def _persisted(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """*rows* as a live agent holds them after its first persist: each with its own durable uid."""
    return [{**row, "message_uid": f"uid-{idx}"} for idx, row in enumerate(rows)]


@st.composite
def _planned(draw: st.DrawFn, *, persisted: bool = True) -> tuple[list[dict[str, Any]], int, int]:
    """(transcript, window start, window end); the window starts at a user row so it is never just a stub."""
    rows = draw(_turns())
    rows = _persisted(rows) if persisted else rows
    users = [idx for idx, row in enumerate(rows) if row["role"] == "user"]
    start = draw(st.sampled_from(users[:-1] or users))
    end = draw(st.integers(start + 1, len(rows)))
    return rows, start, end


def _entry(rows: list[dict[str, Any]], start: int, end: int) -> prepared.PreparedSummary:
    """The summary a pass publishes for ``rows[start:end]``: the window identities ``maybe_prepare`` records."""
    return prepared.PreparedSummary(_SESSION, start, end, prepared.prefix_identities(rows, end), _SUMMARY, "body")


def _take_live(entry: prepared.PreparedSummary, live: list[dict[str, Any]]) -> prepared.PreparedSummary | None:
    state = prepared.PreparedCompaction()
    state._entry = entry  # what a completed pass leaves held
    return state.take(live, _SESSION, entry.compress_start, eligible=True)


def _edit_targets(rows: list[dict[str, Any]], start: int, end: int) -> list[int]:
    return [idx for idx in range(start, end) if rows[idx]["role"] in ("user", "assistant")]


def _tool_targets(rows: list[dict[str, Any]], start: int, end: int) -> list[int]:
    return [idx for idx in range(start, end) if rows[idx]["role"] == "tool"]


# --- live take() -------------------------------------------------------------------------------------------


@SETTINGS
@given(planned=_planned(), data=st.data())
def test_same_uid_edit_of_a_summarised_user_or_assistant_row_refuses_the_stale_summary(planned, data):
    rows, start, end = planned
    entry = _entry(rows, start, end)
    idx = data.draw(st.sampled_from(_edit_targets(rows, start, end)))
    live = [dict(row) for row in rows]
    live[idx]["content"] = f"{live[idx]['content']} edited {data.draw(_word)}"
    assert live[idx]["message_uid"] == rows[idx]["message_uid"]
    assert _take_live(entry, live) is None


@SETTINGS
@given(planned=_planned(), persisted=st.booleans(), suffix=_turns())
def test_unchanged_transcript_and_any_appended_suffix_adopt_the_summary(planned, persisted, suffix):
    rows, start, end = planned
    if not persisted:
        rows = [{k: v for k, v in row.items() if k != "message_uid"} for row in rows]
    entry = _entry(rows, start, end)
    taken = _take_live(entry, [dict(row) for row in rows])
    assert taken is not None and taken.summary == _SUMMARY
    # Rows after the window's end (and after the transcript it was planned on) join the tail.
    grown = [dict(row) for row in rows] + [{**row, "message_uid": f"new-{i}"} for i, row in enumerate(suffix)]
    taken = _take_live(entry, grown)
    assert taken is not None and (taken.compress_start, taken.compress_end) == (start, end)


@SETTINGS
@given(planned=_planned(), data=st.data())
def test_rows_after_the_window_may_change_freely(planned, data):
    rows, start, end = planned
    live = [dict(row) for row in rows]
    for idx in range(end, len(live)):
        live[idx]["content"] = f"rewritten tail {idx} {data.draw(_word)}"
    assert _take_live(_entry(rows, start, end), live) is not None


@SETTINGS
@given(planned=_planned(), data=st.data())
def test_tool_result_stubbed_under_its_uid_still_adopts(planned, data):
    rows, start, end = planned
    targets = _tool_targets(rows, start, end)
    picked = data.draw(st.lists(st.sampled_from(targets), unique=True)) if targets else []
    live = [dict(row) for row in rows]
    for idx in picked:
        live[idx]["content"] = data.draw(st.sampled_from([_STUB, "", f"pruned {idx} " + "p" * 20]))
    assert _take_live(_entry(rows, start, end), live) is not None


@SETTINGS
@given(planned=_planned(), data=st.data())
def test_rewind_truncating_the_window_refuses(planned, data):
    rows, start, end = planned
    cut = data.draw(st.integers(0, end - 1))
    assert _take_live(_entry(rows, start, end), [dict(row) for row in rows[:cut]]) is None


@SETTINGS
@given(planned=_planned(), data=st.data(), same_text=st.booleans())
def test_rewind_and_retype_inside_the_window_refuses(planned, data, same_text):
    """The rows from the rewind point are new rows: new uids, the same roles and shape, the same or new text."""
    rows, start, end = planned
    point = data.draw(st.integers(start, end - 1))
    retyped = [dict(row) for row in rows[:point]]
    for idx, row in enumerate(rows[point:], start=point):
        content = row["content"] if same_text else f"{row['content']} retyped"
        retyped.append({**row, "content": content, "message_uid": f"retyped-{idx}"})
    assert _take_live(_entry(rows, start, end), retyped) is None


# --- across the session store -------------------------------------------------------------------------------


def _compressor(db) -> tuple[ContextCompressor, prepared.PreparedCompaction]:
    """A compressor bound to the stored session, with its prepared state."""
    cc = ContextCompressor(model="test/model", config_context_length=40960, quiet_mode=True)
    cc.bind_session_state(db, _SESSION, persistence=db)
    state = prepared.PreparedCompaction()
    cc.prepared_compaction = state
    return cc, state


def _seeded(home: Path, rows: list[dict[str, Any]]):
    db = open_persistence(profile_scope(home=home))
    seed_session(db, _SESSION, "test")
    seed_messages(db, _SESSION, *rows)
    return db


def _close_with_summary(db, start: int, end: int) -> list[dict[str, Any]]:
    """Plan on the stored transcript, publish the summary, close the chat (saved on the row); returns the plan."""
    planned = conversation(db, _SESSION)
    closing, state = _compressor(db)
    state._entry = _entry(planned, start, end)
    state.save(closing, "chat closed", "chat_closed")
    assert db.sessions.get_model_config_value(_SESSION, prepared.SAVED_SUMMARY_KEY) is not None
    return planned


def _rewrite_in_store(db, planned: list[dict[str, Any]], idx: int, content: str) -> None:
    """Rewrite one stored row's text in place: the store keeps its uid."""
    replaced = [{**row, "content": content} if i == idx else row for i, row in enumerate(planned)]
    db.messages.replace_transcript(_SESSION, [NewMessage.from_live(row) for row in replaced], ReplaceMode.DESTRUCTIVE)


def _take_restored(db, start: int) -> tuple[prepared.PreparedSummary | None, list[dict[str, Any]]]:
    """The next agent of the session: restore the saved summary, then take it against the stored transcript."""
    reopened, state = _compressor(db)
    state.restore(reopened)
    live = conversation(db, _SESSION)
    taken = state.take(live, _SESSION, start, eligible=True)
    assert db.sessions.get_model_config_value(_SESSION, prepared.SAVED_SUMMARY_KEY) is None, "consumed once"
    return taken, live


@DB_SETTINGS
@given(planned=_planned(persisted=False))
def test_unchanged_transcript_adopts_the_summary_restored_from_the_store(planned):
    rows, start, end = planned
    with tempfile.TemporaryDirectory() as home:
        db = _seeded(Path(home), rows)
        try:
            _close_with_summary(db, start, end)
            taken, _live = _take_restored(db, start)
            assert taken is not None and taken.restored and taken.summary == _SUMMARY
        finally:
            db.close()


@DB_SETTINGS
@given(planned=_planned(persisted=False), data=st.data())
def test_same_uid_edit_in_the_store_before_restore_refuses_the_saved_summary(planned, data):
    rows, start, end = planned
    idx = data.draw(st.sampled_from(_edit_targets(rows, start, end)))
    edited = f"{rows[idx]['content']} edited {data.draw(_word)}"
    with tempfile.TemporaryDirectory() as home:
        db = _seeded(Path(home), rows)
        try:
            planned_rows = _close_with_summary(db, start, end)
            if rows[idx]["role"] == "user" and data.draw(st.booleans()):
                row_ids = [row.id for row in db.messages.read_transcript(_SESSION)]
                assert db.messages.set_user_message_content(_SESSION, row_ids[idx], edited)
            else:
                _rewrite_in_store(db, planned_rows, idx, edited)
            taken, live = _take_restored(db, start)
            assert live[idx]["message_uid"] == planned_rows[idx]["message_uid"], "the edit kept the row's uid"
            assert live[idx]["content"] == edited
            assert taken is None
        finally:
            db.close()


@DB_SETTINGS
@given(planned=_planned(persisted=False), data=st.data())
def test_tool_result_stubbed_in_the_store_still_adopts_the_restored_summary(planned, data):
    rows, start, end = planned
    targets = _tool_targets(rows, start, end)
    with tempfile.TemporaryDirectory() as home:
        db = _seeded(Path(home), rows)
        try:
            planned_rows = _close_with_summary(db, start, end)
            for idx in data.draw(st.lists(st.sampled_from(targets), unique=True)) if targets else []:
                _rewrite_in_store(db, planned_rows, idx, _STUB)
                planned_rows = conversation(db, _SESSION)
            taken, _live = _take_restored(db, start)
            assert taken is not None and taken.restored
        finally:
            db.close()


@DB_SETTINGS
@given(planned=_planned(persisted=False), data=st.data())
def test_rewound_store_refuses_the_restored_summary(planned, data):
    rows, start, end = planned
    with tempfile.TemporaryDirectory() as home:
        db = _seeded(Path(home), rows)
        try:
            planned_rows = _close_with_summary(db, start, end)
            point = data.draw(st.integers(start, end - 1))
            kept = [NewMessage.from_live(row) for row in planned_rows[:point]]
            retype = data.draw(st.booleans())  # rewind, then the user types the same turns again as new rows
            again = [NewMessage.from_live({k: v for k, v in row.items() if k != "message_uid"})
                     for row in rows[point:]] if retype else []
            db.messages.replace_transcript(_SESSION, [*kept, *again], ReplaceMode.DESTRUCTIVE)
            taken, _live = _take_restored(db, start)
            assert taken is None
        finally:
            db.close()


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_store_edit_under_the_same_uid_is_refused_with_text_changed(tmp_path, role):
    """A concrete witness: the restored summary is dropped as ``text_changed``, not adopted."""
    rows = [
        {"role": "user", "content": "please refactor the parser " + "u" * 300},
        {"role": "assistant", "content": "refactored the parser " + "a" * 300},
        {"role": "user", "content": "now add tests " + "u" * 300},
        {"role": "assistant", "content": "added tests " + "a" * 300},
    ]
    db = _seeded(tmp_path, rows)
    try:
        planned_rows = _close_with_summary(db, 0, 2)
        idx = 0 if role == "user" else 1
        _rewrite_in_store(db, planned_rows, idx, "something else entirely")
        reopened, state = _compressor(db)
        state.restore(reopened)
        live = conversation(db, _SESSION)
        held = state._entry
        assert held is not None and held.restored
        miss = prepared._mismatch(held, live, _SESSION, 0)
        assert miss is not None and miss.code == "text_changed"
        assert state.take(live, _SESSION, 0, eligible=True) is None
    finally:
        db.close()
