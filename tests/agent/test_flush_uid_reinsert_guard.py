"""Regression test: restored rows must not be re-INSERTed by the flush.

Production defect (estate state.db receipts, 2026-10-07): a message dict rebuilt
from durable rows — crash/failed-turn history restore, resume, repaired sequence —
carries its durable ``message_uid`` (identity restoration) but neither the
``_DB_PERSISTED_MARKER`` nor ``_row_id``, so the append-only flush treated it as a
new message and INSERTed a second copy of an already-durable logical message.

Receipts in production state.db: 24k+ re-inserted shadow rows across 47 sessions
(2026-10-01 .. 2026-10-07), each preserving the original uid while landing at a
later timestamp with display metadata lost — e.g. session 20261007_121708_c6c63054
held uid 8f651719 as a durable row at 12:37 and again as a fresh insert at 15:18,
four hours later, from the same logical assistant message.

The fix consults the durable uid set in ``resolve_and_repair_transcript_batch``
(the append's write transaction): a candidate without a row address or CAS
snapshot whose uid already names an ACTIVE durable row is stamped
``_DB_PERSISTED_MARKER`` and skipped — append-only state, no rewrites. Dicts
that still carry ``DB_ROW_SNAPSHOT`` are excluded (the CAS path rewrites their
row in place — a live edit must reach the row, never be skipped), and the
probe runs inside the ``BEGIN IMMEDIATE`` so the active set cannot change
between the read and the INSERT.

This file reproduces the exact signature end-to-end: restore the history from the
DB (fresh dicts, uids preserved, no markers), then flush again — the old code
doubled every row; the fixed code inserts nothing.
"""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from agent.compaction.context_compressor import _DB_PERSISTED_MARKER
from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptRead, TranscriptView
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import conversation, transcript_rows
from tests.fixtures.storage_seed import seed_messages

_REPAIRED = ConversationRequest(repair_alternation=True)


@pytest.fixture()
def store(tmp_path):
    """A storage interface handle on a temp state.db, closed after the test."""
    handle = open_persistence(profile_scope(home=tmp_path))
    yield handle
    handle.close()


def _make_agent(store, tmp_path):
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            model="test/model",
            quiet_mode=True,
            session_db=store,
            persistence=store,
            session_id="dup-reinsert-001",
            skip_context_files=True,
            skip_memory=True,
            cwd=str(tmp_path),
        )
    agent._ensure_db_session()
    return agent


def _row_count(store, session_id):
    return len(transcript_rows(store, session_id, TranscriptRead(view=TranscriptView.ALL)))


def test_restored_history_rows_are_not_reinserted(store, tmp_path):
    """The production signature: flush a turn, rebuild the dicts from the durable
    rows (restore/resume), flush again — zero new rows may land."""
    agent = _make_agent(store, tmp_path)
    sid = agent.session_id

    # Turn one: a user message and an assistant reply, flushed durably.
    turn_one = [
        {"role": "user", "content": "first turn", "timestamp": 1000.0},
        {"role": "assistant", "content": "first reply", "timestamp": 1001.0},
    ]
    agent._flush_messages_to_session_db(turn_one)
    n_after_turn_one = _row_count(store, sid)
    assert n_after_turn_one == 2

    # Restore: the gateway reloads the history from the DB after a failed turn /
    # crash, then the dicts cross a boundary that strips the underscore-prefixed
    # persistence marker (_rows_to_conversation stamps "born durable", but
    # transports strip `_db_persisted` before the wire — the marker is in-memory
    # state, the uid is durable identity that survives EVERY projection).
    # This is the exact production shape: uid preserved, marker gone, no _row_id.
    restored = conversation(store, sid)
    assert len(restored) >= 2
    for m in restored:
        m.pop(_DB_PERSISTED_MARKER, None)  # the wire strip
    assert all(not m.get(_DB_PERSISTED_MARKER) for m in restored)
    restored_uids = [m.get("message_uid") for m in restored]
    assert all(isinstance(u, str) and u for u in restored_uids), (
        "restore must preserve durable uids for this test to reproduce the defect"
    )

    # Re-flush the restored history exactly as the recovered process does —
    # WITHOUT conversation_history (the identity-seed arg): a wire-crossing
    # handoff carries no history reference.
    agent._flush_messages_to_session_db(restored)

    n_after_restore = _row_count(store, sid)
    assert n_after_restore == n_after_turn_one, (
        "flush after restore re-inserted durable rows: "
        f"{n_after_turn_one} -> {n_after_restore}"
    )


def test_rotation_copied_replay_notice_never_becomes_a_durable_result(store, tmp_path):
    """A partial batch reloads with a projected UNKNOWN notice for the unanswered call. Compaction's
    rotation copy (``_fresh_compaction_message_copy``) drops the persist marker; the next flush must
    still not append the notice as a real tool row, which coverage would then skip."""
    from agent.compaction.context_compressor import _fresh_compaction_message_copy

    agent = _make_agent(store, tmp_path)
    sid = agent.session_id

    def call(cid):
        return {"id": cid, "type": "function", "function": {"name": "terminal", "arguments": "{}"}}

    agent._flush_messages_to_session_db([
        {"role": "user", "content": "go", "timestamp": 1000.0},
        {"role": "assistant", "content": "", "tool_calls": [call("a"), call("b")], "timestamp": 1001.0},
        {"role": "tool", "tool_call_id": "a", "content": "result a", "timestamp": 1002.0},
        {"role": "user", "content": "next", "timestamp": 1003.0},
    ])
    before = _row_count(store, sid)
    restored = conversation(store, sid, _REPAIRED)
    assert [m["tool_call_id"] for m in restored if m.get("_projected_orphan")] == ["b"]

    agent._flush_messages_to_session_db([_fresh_compaction_message_copy(m) for m in restored])

    assert _row_count(store, sid) == before
    reloaded = conversation(store, sid, _REPAIRED)
    assert [m["tool_call_id"] for m in reloaded if m.get("role") == "tool" and not m.get("_projected_orphan")] == ["a"]


def test_restored_snapshot_rewrite_still_lands(store, tmp_path):
    """The reviewer's blocker (134799 review, 2026-10-07): a restored dict that
    still carries its ``_db_row_snapshot`` is the CAS repair path's client —
    ``_active_logical_message_row`` finds the active row by (session_id, role,
    message_uid) and rewrites it in place. The durable-uid re-insert guard must
    never stamp-and-skip such a dict: a live edit on it would be silently lost.
    """
    agent = _make_agent(store, tmp_path)
    sid = agent.session_id

    turn_one = [
        {"role": "user", "content": "q", "timestamp": 5000.0},
        {"role": "assistant", "content": "old answer", "timestamp": 5001.0},
    ]
    agent._flush_messages_to_session_db(turn_one)
    assert _row_count(store, sid) == 2

    # restore with repair_alternation=True: fresh dicts stamped snapshot + marker
    restored = conversation(store, sid, _REPAIRED)
    assert len(restored) == 2
    assert all(isinstance(m.get("_db_row_snapshot"), str) for m in restored), (
        "repair_alternation=True read-back must stamp the CAS digest for this test to pin the rewrite path"
    )
    # strip ONLY the persistence marker (underscore-prefixed; the wire strip) —
    # the snapshot and uid stay: this dict is still row-addressable by CAS
    for m in restored:
        m.pop(_DB_PERSISTED_MARKER, None)

    # the live edit that must reach the durable row
    restored[-1]["content"] = "new answer"
    agent._flush_messages_to_session_db(restored)

    final = conversation(store, sid, _REPAIRED)
    contents = [m.get("content") for m in final]
    assert contents == ["q", "new answer"], (
        "live edit on a snapshot-carrying restored dict was silently dropped: "
        f"final contents {contents}"
    )
    assert _row_count(store, sid) == 2, "the rewrite must not add rows"

_READ_CALL = [{"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"a.txt\"}"}}]


@pytest.mark.parametrize("turn, strip_all", [
    pytest.param([{"role": "user", "content": "q"}, {"role": "assistant", "content": "Answer line.\n"}], False,
                 id="assistant-trailing-newline"),
    pytest.param([{"role": "user", "content": "  please do X\n"}, {"role": "assistant", "content": "done"}], False,
                 id="user-edge-whitespace"),
    pytest.param([{"role": "user", "content": "<memory-context>\nfact: likes tea\n</memory-context>\n\nwhat do I like?"},
                  {"role": "assistant", "content": "tea"}], False, id="user-memory-context-block"),
    pytest.param(None, False, id="compaction-summary-row"),
    pytest.param([{"role": "user", "content": "read it"},
                  {"role": "assistant", "content": "Reading.", "tool_calls": _READ_CALL, "finish_reason": "tool_calls"},
                  {"role": "tool", "content": "line1", "tool_call_id": "call_1"},
                  {"role": "assistant", "content": "one line"}], True, id="tool-call-row-underscore-fields-lost"),
])
def test_restore_normalised_rows_are_not_reinserted_but_edits_land(store, tmp_path, turn, strip_all):
    """Restore hands back text sanitized and stripped, no summary flag and (across a wire) no underscore
    identity maps: the guard compares through that lens, so the copy is skipped while an edit still lands."""
    agent = _make_agent(store, tmp_path)
    sid = agent.session_id
    if turn is None:
        seed_messages(store, sid, {"role": "user", "content": "q0"}, {"role": "assistant", "content": "a1"})
        store.messages.compact(sid, [NewMessage.from_live(m) for m in (
            {"role": "user", "content": "[CONTEXT COMPACTION] summary", "_compressed_summary": True},
            {"role": "assistant", "content": "a1"})])
        live = conversation(store, sid)
    else:
        live = [{**m, "timestamp": 1000.0 + i} for i, m in enumerate(turn)]
    agent._flush_messages_to_session_db(live)
    active = lambda: len(transcript_rows(store, sid))
    stored = active()

    restored = [{k: v for k, v in m.items() if not (k.startswith("_") if strip_all else k == _DB_PERSISTED_MARKER)}
                for m in conversation(store, sid)]
    agent._flush_messages_to_session_db(live + restored)
    assert active() == stored, "a restored copy of a durable row was inserted again"

    edited = {k: v for k, v in conversation(store, sid)[-1].items() if k != _DB_PERSISTED_MARKER}
    edited["content"] += " (edited)"
    agent._flush_messages_to_session_db(live + restored + [edited])
    assert edited["content"] in [m["content"] for m in conversation(store, sid)]


@pytest.mark.parametrize("field, before, after", [
    ("api_content", "wire bytes v1", "wire bytes v2"),
    ("codex_reasoning_items", [{"type": "reasoning", "encrypted_content": "enc-v1"}],
     [{"type": "reasoning", "encrypted_content": "enc-v2"}]),
], ids=["api_content", "codex_reasoning_items"])
def test_restored_row_with_a_new_replay_sidecar_is_stored(store, tmp_path, field, before, after):
    """The re-insert guard skips only a copy that replays exactly like its row: a restored dict whose wire
    sidecar or encrypted reasoning changed carries a new model input, so the flush stores it."""
    agent = _make_agent(store, tmp_path)
    sid = agent.session_id
    agent._flush_messages_to_session_db([{"role": "user", "content": "q", "timestamp": 1.0},
                                         {"role": "assistant", "content": "answer", "timestamp": 2.0, field: before}])
    restored = [{k: v for k, v in m.items() if not k.startswith("_")} for m in conversation(store, sid)]
    assert restored[-1].get(field) == before

    restored[-1][field] = after
    agent._flush_messages_to_session_db(restored)

    assert after in [m.get(field) for m in conversation(store, sid)]


@pytest.mark.parametrize("rewound", [False, True], ids=["restart", "rewind"])
def test_a_fresh_agent_saves_only_what_is_new_beside_reloaded_history(store, tmp_path, rewound):
    """#176819: an agent that never wrote these rows (restart, cache rebuild, rewind) is handed them without their
    private fields. They stay single, while this turn's own messages are saved even when they repeat an old one."""
    writer = _make_agent(store, tmp_path)
    sid = writer.session_id
    writer._flush_messages_to_session_db([
        {"role": "user", "content": "again"}, {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "undone"}, {"role": "assistant", "content": "undone reply"}])
    if rewound:
        store.messages.rewind_user_turn(sid, 1, adopt_row_ids=True)
    before = [r["content"] for r in transcript_rows(store, sid)]
    assert len(before) == (2 if rewound else 4)

    for reload in range(1, 3):
        history = [{k: v for k, v in m.items() if not k.startswith("_")} for m in conversation(store, sid)]
        fresh = _make_agent(store, tmp_path)
        # The turn's input even copies an old message's uid: it is still a new message.
        staged = {"role": "user", "content": "again", "message_uid": history[0]["message_uid"]}
        fresh._current_turn_staged = staged
        assert fresh._flush_messages_to_session_db([*history, staged, {"role": "assistant", "content": "ok"}]) is True
        assert [r["content"] for r in transcript_rows(store, sid)] == before + ["again", "ok"] * reload
