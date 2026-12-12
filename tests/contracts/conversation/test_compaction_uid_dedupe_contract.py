"""Contract regressions for compaction message_uid deduplication, timestamp carry, and coverage (#155151).

Verifies SQLite and in-memory reference parity across:
- concurrent active-row re-id race (guarded ``by_uid`` fallback in carried-tail coverage),
- pre-archive ``_carry_parent_timestamps`` with ``(role, message_uid)`` matching and the #121064 restatement guard,
- ``_resolve_carried_row_ids`` unique ``(message_uid, identity)`` fallback and ``NewMessage.from_live`` tool ``name`` fallback,
- non-tool ``message_uid`` read-side display deduplication (single-segment and multi-segment lineage) without collapsing distinct active rows or breaking compacted tool-result painting.
"""

from __future__ import annotations

import time

import pytest

from persistence import RowVisibility
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import (
    ConversationRequest,
    HeldMessage,
    NewMessage,
    ReplaceMode,
    TranscriptRead,
    TranscriptView,
)
from persistence.conversation.sessions import NewSession
from persistence.core.identity import SessionId
from session_rules.turns import _INFLIGHT_TASK_REPLAY_HEADER

SID = SessionId("uid-dedupe-contract")
SUMMARY_TEXT = "[CONTEXT COMPACTION] summary of earlier turns"
DISPLAY = TranscriptRead(view=TranscriptView.DISPLAY)
ALL = TranscriptRead(view=TranscriptView.ALL)


def _seed_session(store, sid: SessionId = SID, turns: int = 4) -> None:
    store.sessions.create(NewSession(sid, "cli"))
    rows = [
        NewMessage(
            "user" if i % 2 == 0 else "assistant",
            f"turn {i}",
            timestamp=1_700_000_000.0 + i * 10.0,
        )
        for i in range(turns)
    ]
    store.messages.append_batch(sid, rows)


def test_concurrent_replace_reissuing_row_ids_does_not_create_active_duplicates(backend, scope_a):
    """Guarded ``by_uid`` fallback prevents 1/1 active duplicates when another surface replaces active rows mid-compaction."""
    store = backend.open(scope_a)
    _seed_session(store, turns=4)
    watermark = store.messages.active_watermark(SID)
    held_raw = store.messages.read_conversation(SID, ConversationRequest(include_row_ids=True))[-2:]
    held = [NewMessage.from_live(m.as_openai_message()) for m in held_raw]
    assert all(m.repair_target is not None and m.message_uid for m in held)

    # Concurrent surface rewrites active rows preserving archive -> fresh physical ids, same message_uids.
    current = [NewMessage.from_live(m.as_openai_message()) for m in store.messages.read_conversation(SID)]
    store.messages.replace_transcript(SID, current, ReplaceMode.PRESERVE_EXISTING_ARCHIVE)

    store.messages.compact(
        SID,
        [NewMessage("user", SUMMARY_TEXT, timestamp=1_700_000_200.0), *held],
        watermark=watermark,
        carried_tail_count=2,
    )

    active = store.messages.read_transcript(SID, TranscriptRead(view=TranscriptView.ACTIVE))
    # turn 2 and turn 3 were claimed by uid fallback (no 1/1 duplicate clones alongside held);
    # only the non-carried rows re-issued above the watermark (turn 0, turn 1) were cloned.
    assert [row.content for row in active] == [SUMMARY_TEXT, "turn 2", "turn 3", "turn 0", "turn 1"]
    uids = [row.message_uid for row in active]
    assert len(uids) == len(set(uids))


def test_still_active_row_id_never_steals_a_different_active_row_by_uid(backend, scope_a):
    """When a held dict's ``repair_target`` is still active below the watermark, it must not claim a distinct row above it."""
    store = backend.open(scope_a)
    _seed_session(store, turns=2)
    store.messages.append_batch(SID, [NewMessage("assistant", "shared body", timestamp=1_700_000_050.0)])
    (held_msg,) = store.messages.read_conversation(SID, ConversationRequest(include_row_ids=True))[-1:]
    held = NewMessage.from_live(held_msg.as_openai_message())
    watermark = store.messages.active_watermark(SID)
    # Independent active row above watermark reusing the same uid while the original row below watermark is still active.
    store.messages.append_batch(
        SID,
        [NewMessage("assistant", "shared body", timestamp=1_700_000_060.0, message_uid=held.message_uid)],
    )

    store.messages.compact(
        SID,
        [NewMessage("user", SUMMARY_TEXT, timestamp=1_700_000_200.0), held],
        watermark=watermark,
        carried_tail_count=1,
    )

    active = store.messages.read_transcript(SID, TranscriptRead(view=TranscriptView.ACTIVE))
    assert [row.content for row in active] == [SUMMARY_TEXT, "shared body", "shared body"]


def test_in_place_compaction_carries_parent_timestamps_by_uid_and_guards_restatement(backend, scope_a):
    """``_carry_parent_timestamps`` runs before archiving, matches ``(role, message_uid)`` first, and respects #121064."""
    store = backend.open(scope_a)
    store.sessions.create(NewSession(SID, "cli"))
    t0, t1, t2 = 1_700_000_100.0, 1_700_000_200.0, 1_700_000_300.0
    store.messages.append_batch(SID, [
        NewMessage("user", "inflight ask", timestamp=t0),
        NewMessage("assistant", "prior reply  ", timestamp=t1),
        NewMessage("tool", "tool output", timestamp=t2, tool_call_id="c1", tool_name="terminal"),
    ])
    loaded = store.messages.read_conversation(SID, ConversationRequest(include_row_ids=True))
    uid_user, uid_asst, uid_tool = (m.message_uid for m in loaded)

    before = time.time()
    # Gateway strips timestamps on prior assistant/tool rows and trims trailing whitespace on reload.
    # A restated in-flight user turn and a summary carrier reuse uid_user without a timestamp (#121064).
    summary_carrier = NewMessage(
        "user",
        f"{SUMMARY_TEXT}\n\n[SUMMARY]",
        compressed_summary=True,
        message_uid=uid_user,
    )
    restated = NewMessage(
        "user",
        f"{_INFLIGHT_TASK_REPLAY_HEADER}\ninflight ask",
        message_uid=uid_user,
    )
    carried_asst = NewMessage("assistant", "prior reply", message_uid=uid_asst)
    carried_tool = NewMessage("tool", "tool output", tool_call_id="c1", tool_name="terminal", message_uid=uid_tool)

    store.messages.compact(SID, [summary_carrier, restated, carried_asst, carried_tool], carried_tail_count=2)

    active = store.messages.read_transcript(SID, TranscriptRead(view=TranscriptView.ACTIVE))
    by_content = {row.content: row for row in active}
    assert by_content["prior reply"].timestamp == pytest.approx(t1)
    assert by_content["tool output"].timestamp == pytest.approx(t2)
    assert by_content[summary_carrier.content].timestamp >= before - 1.0
    assert by_content[restated.content].timestamp >= before - 1.0


def test_restated_inflight_turn_and_summary_keep_compaction_timestamp_on_second_compaction(backend, scope_a):
    """#121064 across 2 compactions: byte-identical restated/summary text must not adopt the 1st compaction's timestamp."""
    store = backend.open(scope_a)
    store.sessions.create(NewSession(SID, "cli"))
    t0 = 1_700_000_000.0
    t1 = 1_700_000_100.0
    restated_text = f"{_INFLIGHT_TASK_REPLAY_HEADER}\ndo X"
    summary_text = f"{SUMMARY_TEXT}\n## Summary\ndeterministic"

    # Compaction 1 persisted restated turn + summary at t1, followed by intervening progress at t1 + 50.
    store.messages.append_batch(SID, [
        NewMessage("user", "do X", timestamp=t0),
        NewMessage("user", summary_text, timestamp=t1, compressed_summary=True),
        NewMessage("user", restated_text, timestamp=t1),
        NewMessage("assistant", "step 1 done", timestamp=t1 + 50.0),
    ])
    loaded = store.messages.read_conversation(SID)
    uid_restated = loaded[2].message_uid

    before_second = time.time()
    # Compaction 2 re-emits byte-identical summary & restated text without timestamps (timestamp popped by compressor).
    store.messages.compact(SID, [
        NewMessage("user", summary_text, compressed_summary=True),
        NewMessage("user", restated_text, message_uid=uid_restated),
        NewMessage("assistant", "step 1 done", timestamp=t1 + 50.0),
    ], carried_tail_count=1)

    active = store.messages.read_transcript(SID, TranscriptRead(view=TranscriptView.ACTIVE))
    by_content = {row.content: row for row in active}
    assert by_content[summary_text].timestamp > t1 + 50.0
    assert by_content[summary_text].timestamp >= before_second - 1.0
    assert by_content[restated_text].timestamp > t1 + 50.0
    assert by_content[restated_text].timestamp >= before_second - 1.0


def test_resolve_carried_row_ids_falls_back_to_unique_uid_and_identity(backend, scope_a):
    """Carried rows without row_id or timestamp resolve via unique ``(message_uid, identity)``, never mismatched content."""
    store = backend.open(scope_a)
    _seed_session(store, turns=4)
    loaded = store.messages.read_conversation(SID)
    u2, a3 = loaded[2], loaded[3]

    # Exact identity + uid (no row_id, no timestamp) rewinds turn 2; mismatched content + uid leaves turn 3 archived.
    carried = [
        HeldMessage(role="user", content="turn 2", message_uid=u2.message_uid),
        HeldMessage(role="assistant", content="turn 3 rewritten", message_uid=a3.message_uid),
    ]
    store.messages.compact(
        SID,
        [
            NewMessage("user", SUMMARY_TEXT, timestamp=1_700_000_200.0),
            NewMessage("user", "turn 2", message_uid=u2.message_uid),
            NewMessage("assistant", "turn 3 rewritten", message_uid=a3.message_uid),
        ],
        carried=carried,
    )

    all_rows = store.messages.read_transcript(SID, ALL)
    orig_u2 = [r for r in all_rows if r.content == "turn 2" and r.visibility is not RowVisibility.ACTIVE]
    orig_a3 = [r for r in all_rows if r.content == "turn 3" and r.visibility is not RowVisibility.ACTIVE]
    assert [r.visibility for r in orig_u2] == [RowVisibility.REWOUND]
    assert [r.visibility for r in orig_a3] == [RowVisibility.COMPACTION_ARCHIVED]


def test_from_live_falls_back_to_name_for_tool_rows_only():
    """``NewMessage.from_live`` uses ``name`` as ``tool_name`` fallback for tool rows, matching session persistence."""
    assert NewMessage.from_live({"role": "tool", "name": "terminal", "content": "ok", "tool_call_id": "c1"}).tool_name == "terminal"
    assert NewMessage.from_live({"role": "tool", "tool_name": "read_file", "name": "terminal", "content": "ok"}).tool_name == "read_file"
    assert NewMessage.from_live({"role": "assistant", "name": "hermes", "content": "hi"}).tool_name is None


def test_non_tool_archived_and_live_copies_sharing_uid_paint_once_in_chronological_order(backend, scope_a):
    """Drifted ``(0,1)+(1,0)`` and ``(0,1)+(0,1)`` non-tool copies sharing ``message_uid`` paint once at the original slot."""
    store = backend.open(scope_a)
    store.sessions.create(NewSession(SID, "cli"))
    store.messages.append_batch(SID, [
        NewMessage("user", "head prompt  ", timestamp=100.0),
        NewMessage("assistant", "head reply  ", timestamp=110.0),
        NewMessage("user", "middle ask", timestamp=120.0),
        NewMessage("assistant", "middle reply", timestamp=130.0),
    ])
    loaded = store.messages.read_conversation(SID)
    uid_u0, uid_a0 = loaded[0].message_uid, loaded[1].message_uid

    # Compaction 1: head stays (0,1) while live copies have whitespace trimmed -> display_identity differs, same uid.
    store.messages.compact(SID, [
        NewMessage("user", "head prompt", timestamp=100.0, message_uid=uid_u0),
        NewMessage("assistant", "head reply", timestamp=110.0, message_uid=uid_a0),
        NewMessage("user", SUMMARY_TEXT, timestamp=200.0, compressed_summary=True),
    ])

    paged = store.messages.read_transcript(SID, DISPLAY)
    assert [r.content for r in paged] == ["head prompt", "head reply", "middle ask", "middle reply", SUMMARY_TEXT]
    assert all(r.visibility is RowVisibility.ACTIVE for r in paged[:2])
    assert store.messages.display_count(SID) == len(paged)
    assert [e.preview for e in store.messages.read_session_timeline(SID).entries] == ["head prompt", "middle ask"]
    assert [m.content for m in store.messages.read_resume_conversations(SID).display] == [
        "head prompt", "head reply", "middle ask", "middle reply", SUMMARY_TEXT,
    ]
    prompt_page = store.messages.read_prompt_page(SID, paged[0].id)
    assert prompt_page is not None
    assert [m.content for m in prompt_page.messages] == [r.content for r in paged]

    # Compaction 2: prior live head becomes (0,1) beside original (0,1) -> newest (0,1) copy still paints once.
    store.messages.compact(SID, [NewMessage("user", "[CONTEXT COMPACTION] summary 2", timestamp=300.0)])
    paged2 = store.messages.read_transcript(SID, DISPLAY)
    assert [r.content for r in paged2] == [
        "head prompt", "head reply", "middle ask", "middle reply", SUMMARY_TEXT, "[CONTEXT COMPACTION] summary 2",
    ]
    assert store.messages.display_count(SID) == len(paged2)


def test_lineage_rotation_drifted_non_tool_copy_paints_once(backend, scope_a):
    """Cross-segment rotation copy with whitespace drift sharing ``message_uid`` paints once in lineage DISPLAY."""
    store = backend.open(scope_a)
    parent = SessionId("rot-parent")
    child = SessionId("rot-child")
    store.sessions.create(NewSession(parent, "cli"))
    store.messages.append_batch(parent, [
        NewMessage("user", "q1  ", timestamp=100.0),
        NewMessage("assistant", "a1  ", timestamp=110.0),
    ])
    loaded = store.messages.read_conversation(parent)
    uid_u, uid_a = loaded[0].message_uid, loaded[1].message_uid

    store.lineage.publish_compression_child(
        parent,
        CompressionChild(session_id=child, source="cli"),
        [
            NewMessage("user", SUMMARY_TEXT, timestamp=200.0),
            NewMessage("user", "q1", timestamp=100.0, message_uid=uid_u),
            NewMessage("assistant", "a1", timestamp=110.0, message_uid=uid_a),
        ],
        require_compression_lease=False,
    )

    lineage_rows = store.messages.read_transcript(child, TranscriptRead(view=TranscriptView.DISPLAY, include_lineage=True))
    uids = [row.message_uid for row in lineage_rows]
    assert len(uids) == len(set(uids))
    assert [row.content for row in lineage_rows] == ["q1", "a1", SUMMARY_TEXT]
    resume_display = store.messages.read_resume_conversations(child).display
    assert [m.content for m in resume_display] == ["q1", "a1", SUMMARY_TEXT]


def test_mismatched_timestamp_compacted_tool_copy_paints_once_as_full_original(backend, scope_a):
    """A compacted tool copy sharing ``(message_uid, tool_call_id)`` with a different timestamp still paints once as its full archived original."""
    store = backend.open(scope_a)
    store.sessions.create(NewSession(SID, "cli"))
    full_output = "FULL TOOL PAYLOAD " * 50
    stub_output = "[read_file] pruned stub"
    store.messages.append_batch(SID, [
        NewMessage("user", "read file", timestamp=100.0),
        NewMessage("assistant", "", timestamp=101.0,
                   tool_calls=({"id": "call-1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},)),
        NewMessage("tool", full_output, timestamp=102.0, tool_call_id="call-1", tool_name="read_file"),
        NewMessage("assistant", "done", timestamp=103.0),
    ])
    loaded = store.messages.read_conversation(SID)
    uid_tool = loaded[2].message_uid

    # Re-insert tool copy with a mismatched later timestamp (simulating pre-fix gateway re-stamp).
    store.messages.compact(SID, [
        NewMessage("user", SUMMARY_TEXT, timestamp=200.0, compressed_summary=True),
        NewMessage("tool", stub_output, timestamp=205.0, tool_call_id="call-1", tool_name="read_file", message_uid=uid_tool),
    ])

    paged = store.messages.read_transcript(SID, DISPLAY)
    assert [r.content for r in paged if r.role == "tool"] == [full_output]
    assert store.messages.display_count(SID) == len(paged)
    assert [m.content for m in store.messages.read_resume_conversations(SID).display if m.role == "tool"] == [full_output]
    assert [m.content for m in store.messages.read_conversation(SID, ConversationRequest(view=TranscriptView.DISPLAY)) if m.role == "tool"] == [full_output]
