"""The archived checkpoint rewind is owner-exact, guarded, and preserves raw surviving payloads."""
import pytest

from persistence import CompressionInProgress, RowVisibility, SessionId, TurnLeaseLost
from persistence.conversation.messages import (
    CheckpointRestoreRejected, CONTENT_REFUSED_DISPLAY_KIND, NewMessage,
    TranscriptRead, TranscriptView,
)
from persistence.conversation.sessions import NewSession
from tests.contracts.conversation.test_messages import totals

SID = SessionId("checkpoint-restore")
OTHER = SessionId("checkpoint-other")


def seed(store):
    store.sessions.create(NewSession(session_id=SID, source="tui"))
    rows = [
        NewMessage("user", "first", timestamp=1, api_content="first\nwire context"),
        NewMessage("assistant", "reading", timestamp=2, reasoning_content="analysis",
                   tool_calls=({"id": "call-1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},)),
        NewMessage("tool", "file bytes", timestamp=3, tool_call_id="call-1", tool_name="read_file"),
        NewMessage("assistant", "finished", timestamp=4),
        NewMessage("user", "checkpoint", timestamp=5),
        NewMessage("assistant", "discarded", timestamp=6),
        NewMessage("user", "later", timestamp=7),
        NewMessage("assistant", "later reply", timestamp=8),
    ]
    ids = tuple(store.messages.append(SID, row) for row in rows)
    # Compaction archives the original rows. The tail summary must not survive the rewind.
    store.messages.compact(SID, [NewMessage("user", "future summary", timestamp=9, compressed_summary=True)])
    return ids


def snapshot(store):
    return store.messages.read_transcript(SID, TranscriptRead(view=TranscriptView.ALL)), store.sessions.get(SID)


@pytest.mark.parametrize("generations", [1, 2])
def test_restore_prefix_and_retire_suffix(backend, scope_a, generations):
    store = backend.open(scope_a)
    ids = seed(store)
    if generations == 2:
        store.messages.compact(SID, [NewMessage("user", "future summary 2", timestamp=10, compressed_summary=True)])
    restored = store.messages.restore_compacted_prefix(SID, ids[4], user_ordinal=1, confirm_deep=True)
    assert restored is not None
    assert [row["content"] for row in restored.prefix] == ["first", "reading", "file bytes", "finished"]
    assert restored.prefix[0]["api_content"] == "first\nwire context"
    assert restored.prefix[1]["reasoning_content"] == "analysis"
    assert restored.prefix[1]["tool_calls"][0]["id"] == restored.prefix[2]["tool_call_id"] == "call-1"
    assert restored.row_ids[ids[4]] is None
    assert restored.row_ids[ids[0]] == restored.prefix[0]["_row_id"]
    assert restored.archived_user_turns == 2
    visible = store.messages.read_transcript(SID, TranscriptRead(view=TranscriptView.DISPLAY))
    assert [row.content for row in visible] == ["first", "reading", "file bytes", "finished"]
    assert totals(backend, scope_a, SID).rewind_count == 1
    assert totals(backend, scope_a, SID).message_count == 4
    assert totals(backend, scope_a, SID).tool_call_count == 1
    all_rows = store.messages.read_transcript(SID, TranscriptRead(view=TranscriptView.ALL))
    assert all(next(row for row in all_rows if row.id == id_).visibility is RowVisibility.REWOUND for id_ in ids)
    assert store.messages.restore_compacted_prefix(SID, ids[4], confirm_empty=True, confirm_deep=True) is None


@pytest.mark.parametrize("case", ["missing", "foreign", "ordinal", "deep", "empty", "lease", "compression"])
def test_failed_restore_is_nonmutating(backend, scope_a, case):
    store = backend.open(scope_a)
    ids = seed(store)
    target = ids[4]
    kwargs = {"confirm_deep": True, "user_ordinal": 1}
    if case == "missing":
        target = 999999999
    elif case == "foreign":
        store.sessions.create(NewSession(session_id=OTHER, source="tui"))
        target = store.messages.append(OTHER, NewMessage("user", "foreign"))
    elif case == "ordinal":
        kwargs["user_ordinal"] = 2
    elif case == "deep":
        kwargs["confirm_deep"] = False
    elif case == "empty":
        target = ids[0]
        kwargs["user_ordinal"] = 0
    elif case == "lease":
        assert store.coordination.try_acquire_turn_lease(session_id=SID, holder="worker", ttl_seconds=300)
    elif case == "compression":
        assert store.coordination.try_acquire_compression_lock(session_id=SID, holder="compressor", ttl_seconds=300)
    before = snapshot(store)
    if case in {"ordinal", "deep", "empty"}:
        with pytest.raises(CheckpointRestoreRejected) as refused:
            store.messages.restore_compacted_prefix(SID, target, **kwargs)
        assert refused.value.reason == case
    elif case == "lease":
        with pytest.raises(TurnLeaseLost):
            store.messages.restore_compacted_prefix(SID, target, **kwargs)
    elif case == "compression":
        with pytest.raises(CompressionInProgress):
            store.messages.restore_compacted_prefix(SID, target, **kwargs)
    else:
        assert store.messages.restore_compacted_prefix(SID, target, **kwargs) is None
    assert snapshot(store) == before


def test_safety_refused_prefix_stays_display_only(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id=SID, source="tui"))
    store.messages.append(SID, NewMessage("user", "earlier"))
    store.messages.append(SID, NewMessage("assistant", "reply"))
    refused_id = store.messages.append(SID, NewMessage("user", "refused ask"))
    assert store.messages.retain_refused_turn_for_display(SID, boundary_row_id=refused_id, notice="refused")
    target = store.messages.append(SID, NewMessage("user", "checkpoint"))
    store.messages.append(SID, NewMessage("assistant", "reply"))
    store.messages.compact(SID, [NewMessage("user", "future summary", compressed_summary=True)])
    restored = store.messages.restore_compacted_prefix(SID, target, user_ordinal=1, confirm_deep=True)
    assert restored is not None
    assert [row["content"] for row in restored.prefix] == ["earlier", "reply"]
    display = store.messages.read_transcript(SID, TranscriptRead(view=TranscriptView.DISPLAY))
    refused = next(row for row in display if row.content == "refused ask")
    assert refused.visibility is RowVisibility.COMPACTION_ARCHIVED
    assert refused.display_kind == CONTENT_REFUSED_DISPLAY_KIND
    assert restored.row_ids[refused_id] == refused.id


@pytest.mark.parametrize("kind", ["standalone", "carrier", "target-carrier"])
def test_restore_preserves_earlier_handoff_and_rejects_superseded_copy(backend, scope_a, kind):
    from session_rules.turns import SUMMARY_PREFIX, _SUMMARY_END_MARKER

    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id=SID, source="tui"))
    summary = f"{SUMMARY_PREFIX}\nEarlier context\n{_SUMMARY_END_MARKER}"
    rows = [NewMessage("user", "first", timestamp=1),
            NewMessage("assistant", "reply", timestamp=2),
            NewMessage("user", "checkpoint", timestamp=3),
            NewMessage("assistant", "later reply", timestamp=4)]
    if kind == "standalone":
        rows.insert(0, NewMessage("user", summary, timestamp=0.1, compressed_summary=True))
    elif kind == "carrier":
        rows[0] = NewMessage("user", summary + "\n\nfirst", timestamp=1, compressed_summary=True)
    else:
        rows[2] = NewMessage("user", summary + "\n\ncheckpoint", timestamp=3, compressed_summary=True)
    ids = tuple(store.messages.append(SID, row) for row in rows)
    # Copy the protected earlier prefix, preserving logical message UIDs, but omit checkpoint.
    earlier = store.messages.read_transcript(SID)
    target_idx = len(rows) - 2
    from persistence.conversation.messages import NewMessage as Msg
    protected = [Msg.from_live(row.as_wire_row()) for row in earlier[:target_idx]]
    store.messages.compact(SID, [*protected, Msg("user", "future summary", compressed_summary=True)])
    old_display = store.messages.read_transcript(SID, TranscriptRead(view=TranscriptView.DISPLAY))
    target = ids[target_idx]
    assert store.messages.restore_compacted_prefix(SID, ids[0], confirm_empty=True, confirm_deep=True) is None
    restored = store.messages.restore_compacted_prefix(SID, target, user_ordinal=1, confirm_deep=True)
    assert restored is not None
    contents = [row["content"] for row in restored.prefix]
    assert all("future summary" not in str(text) and "checkpoint" not in str(text) for text in contents)
    assert any("Earlier context" in text for text in contents)
    assert any("first" in text for text in contents)
    assert any("reply" == text for text in contents)
    first = next(row for row in restored.prefix if "first" in row["content"])
    assert store.messages.restore_compacted_prefix(SID, target, confirm_empty=True, confirm_deep=True) is None
    # Second normal rewind cannot resurrect the abandoned future generation.
    store.messages.rewind_user_turn(SID, 0)
    assert all(row.content not in {"checkpoint", "later reply"} for row in store.messages.read_transcript(
        SID, TranscriptRead(view=TranscriptView.DISPLAY)))
