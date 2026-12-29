"""The compactor's continuation marker belongs in front of a model call that is in flight: it is not
added after a finished reply, no transcript shows it as a message, and no handoff quotes it as one.

A request re-stated on the summary carrier by a mid-turn compaction leaves no human row for a later
compaction to restore. Compacted between turns (session hygiene, the idle and cache-expiry compactions),
such a chat got the marker after its last reply: drawn as a message the user sent, read by the model as
the opening of the next message, and listed in the next handoff among the user's verbatim messages.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.compaction.context_compressor import COMPRESSION_CONTINUATION_USER_CONTENT
from agent.compaction.conversation_compression import _ensure_compressed_has_user_turn, _fold_todo_snapshot
from persistence.conversation.messages import NewMessage
from session_rules.turns import (
    SUMMARY_PREFIX, _LEGACY_COMPRESSION_CONTINUATION_USER_CONTENT, _SUMMARY_END_MARKER,
    project_compaction_message_for_display,
)
from tests.agent.test_compaction_inflight_restatement_display import _surface_texts
from tests.agent.test_in_place_preflight_rewind import _aux_llm
from tests.agent.test_split_turn_compaction import _make_compressor, _oversized_active_turn, _tool_group
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.todo_tool import TodoStore


@pytest.fixture
def db(tmp_path):
    from persistence_assembly import open_persistence, profile_scope

    store = open_persistence(profile_scope(home=tmp_path))
    yield store
    store.close()


def _markers(messages):
    return [m for m in messages if m.get("role") == "user" and m.get("content") == COMPRESSION_CONTINUATION_USER_CONTENT]


def test_marker_is_added_only_while_a_model_call_is_in_flight(monkeypatch):
    """A mid-turn compaction re-states the request on the carrier and the turn finishes: the next
    compaction, between turns, has no human row to restore and no call to continue. A turn a background
    process then wakes in the same chat is in flight when it compacts, and still gets the marker."""
    monkeypatch.setattr("agent.compaction.context_compressor.call_llm", _aux_llm)
    compressor = _make_compressor()
    turn = _oversized_active_turn()
    mid_turn = compressor.compress(turn, current_tokens=90_000, force=True)
    assert _ensure_compressed_has_user_turn(turn, mid_turn) == "already_present"  # the request rides the carrier
    finished = [*mid_turn, {"role": "assistant", "content": "Every shard is inspected."}]

    between_turns = compressor.compress(finished, current_tokens=90_000, force=True)

    assert _ensure_compressed_has_user_turn(finished, between_turns) == "nothing_in_flight"
    assert not _markers(between_turns)

    # A live todo list leaves a snapshot row after the reply; the chat is read back from the store (the row
    # loses its runtime flag) and compacts again an hour later, still between turns.
    store = TodoStore()
    store.write([{"id": "1", "content": "ship it", "status": "in_progress"}])
    _fold_todo_snapshot(SimpleNamespace(_todo_store=store, _repair_message_sequence=lambda _m: None), between_turns)
    reloaded = [{k: v for k, v in m.items() if k != "_todo_snapshot_synthetic"} for m in between_turns]
    assert reloaded[-1]["role"] == "user"
    later = compressor.compress(reloaded, current_tokens=90_000, force=True)
    assert _ensure_compressed_has_user_turn(reloaded, later) == "nothing_in_flight"
    assert not _markers(later)

    call = {"id": "wake_1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
    woken = [
        *between_turns,
        {"role": "user", "content": "[IMPORTANT: Background process proc_1 completed normally (exit code 0).]",
         "display_kind": "process_complete"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "wake_1", "content": "ok"},
    ]
    in_flight = compressor.compress(woken, current_tokens=90_000, force=True)

    assert _ensure_compressed_has_user_turn(woken, in_flight) == "placeholder_appended"
    assert _markers(in_flight) == [in_flight[-1]]

    # The woken turn goes on and compacts again with the marker in the summarised region: the handoff
    # quotes what the user typed, and the marker is nobody's words.
    longer = [*in_flight, *(row for index in range(10) for row in _tool_group(index))]
    assert COMPRESSION_CONTINUATION_USER_CONTENT not in str(compressor.compress(longer, current_tokens=90_000, force=True))


@pytest.mark.parametrize("merged", [False, True], ids=["own-row", "merged-into-next"])
@pytest.mark.parametrize("marker", [COMPRESSION_CONTINUATION_USER_CONTENT, _LEGACY_COMPRESSION_CONTINUATION_USER_CONTENT])
def test_stored_marker_row_is_a_message_on_no_transcript(db, marker, merged):
    """Rows stored before the rule above, and the ones a turn in flight still gets: the model keeps
    reading them, and every transcript read leaves them out while showing the messages around them. A
    later alternation repair stored some as the opening of the next message: that message shows as sent."""
    typed = "thanks, anything left to do?"
    rows = ({"role": "user", "content": f"{marker}\n\n{typed}"},) if merged else (
        {"role": "user", "content": marker}, {"role": "user", "content": typed})
    seed_session(db, "sid", "cli")
    seed_messages(db, "sid", {"role": "user", "content": "run the long job"}, {"role": "assistant", "content": "working"})
    db.messages.compact("sid", [NewMessage.from_live(m) for m in (
        {"role": "user", "content": f"{SUMMARY_PREFIX}\n## Goal\nthe long job\n\n{_SUMMARY_END_MARKER}",
         "_compressed_summary": True},
        {"role": "assistant", "content": "The long job is finished."},
        *rows,
        {"role": "assistant", "content": "Nothing left."},
    )])

    model = [m.as_openai_message() for m in db.messages.read_resume_conversations("sid").model]
    assert any(marker in str(m.get("content")) for m in model)
    for surface, texts in _surface_texts(db, "sid").items():
        assert not any("compressed conversation context above" in text for text in texts), surface
        assert [text for text in texts if "anything left" in text] == ["thanks, anything left to do?"], surface
    # The merge separator goes; the message's own indentation (a code block) stays.
    code = {"role": "user", "content": f"{marker}\n\n    print('hello')"}
    shown = project_compaction_message_for_display(code)
    assert shown is not None and shown["content"] == "    print('hello')"
