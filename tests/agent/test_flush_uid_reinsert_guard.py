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
import sqlite3
from unittest.mock import patch

import pytest

from agent.compaction.context_compressor import _DB_PERSISTED_MARKER
from agent.message_metadata import DB_ROW_SNAPSHOT
from agent.runtime_session_store import RuntimeSessionStore
from agent.turn_context import _stage_turn_user_message
from persistence import StoreQuarantined, StoreReplaced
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
    restored = _wire(conversation(store, sid))
    assert restored[-1].get(field) == before

    restored[-1][field] = after
    agent._flush_messages_to_session_db(restored)

    assert after in [m.get(field) for m in conversation(store, sid)]


def _wire(history):
    return [{k: v for k, v in msg.items() if not k.startswith("_")} for msg in history]


def test_fresh_agent_after_restart_does_not_reinsert_wire_stripped_history(store, tmp_path):
    """#176819: a freshly constructed agent (gateway restart / cache eviction) flushing
    wire-stripped restored dicts must not duplicate active rows in state.db."""
    agent_a = _make_agent(store, tmp_path)
    sid = agent_a.session_id
    agent_a._flush_messages_to_session_db([
        {"role": "user", "content": "first turn", "timestamp": 1000.0},
        {"role": "assistant", "content": "first reply", "timestamp": 1001.0},
    ])
    before = [(r["role"], r["message_uid"], r["timestamp"]) for r in transcript_rows(store, sid)]
    assert len(before) == 2

    for _ in range(2):
        stripped = _wire(conversation(store, sid))
        fresh = _make_agent(store, tmp_path)
        assert fresh._flush_messages_to_session_db(stripped) is True
        assert all(m.get(_DB_PERSISTED_MARKER) is True for m in stripped)
        assert all("_row_id" not in m and DB_ROW_SNAPSHOT not in m for m in stripped)

    after = [(r["role"], r["message_uid"], r["timestamp"]) for r in transcript_rows(store, sid)]
    assert after == before
    assert _row_count(store, sid) == 2


def test_fresh_agent_mixed_restored_prefix_and_new_turn_appends_only_new_rows(store, tmp_path):
    """Cold-cache fresh agent flushing wire-stripped history plus a new turn stores only the new turn."""
    agent_a = _make_agent(store, tmp_path)
    sid = agent_a.session_id
    agent_a._flush_messages_to_session_db([
        {"role": "user", "content": "q1", "timestamp": 1000.0},
        {"role": "assistant", "content": "a1", "timestamp": 1001.0},
    ])
    stripped = _wire(conversation(store, sid))

    fresh = _make_agent(store, tmp_path)
    assert fresh._flush_messages_to_session_db([
        *stripped,
        {"role": "user", "content": "q2", "timestamp": 1002.0},
        {"role": "assistant", "content": "a2", "timestamp": 1003.0},
    ]) is True

    assert [(r["role"], r["content"]) for r in transcript_rows(store, sid)] == [
        ("user", "q1"), ("assistant", "a1"), ("user", "q2"), ("assistant", "a2"),
    ]
    assert _row_count(store, sid) == 4


def test_fresh_agent_edited_and_rewound_restored_rows_still_land(store, tmp_path):
    """Hydration skips only unchanged ACTIVE rows: edits and deactivated rows still insert."""
    agent_a = _make_agent(store, tmp_path)
    sid = agent_a.session_id
    agent_a._flush_messages_to_session_db([
        {"role": "user", "content": "q1", "timestamp": 1000.0},
        {"role": "assistant", "content": "a1", "timestamp": 1001.0},
    ])

    edited = _wire(conversation(store, sid))
    edited[-1]["content"] = "a1 (edited)"
    fresh_edit = _make_agent(store, tmp_path)
    assert fresh_edit._flush_messages_to_session_db(edited) is True
    assert [r["content"] for r in transcript_rows(store, sid)] == ["q1", "a1", "a1 (edited)"]

    # Deactivate the edited row; a fresh agent handing back its wire copy inserts it again.
    rows = transcript_rows(store, sid)
    rewound_copy = {
        "role": rows[-1]["role"],
        "content": rows[-1]["content"],
        "timestamp": rows[-1]["timestamp"],
        "message_uid": rows[-1]["message_uid"],
    }
    assert store.messages.deactivate_message(sid, rows[-1]["id"]) is True
    assert [r["content"] for r in transcript_rows(store, sid)] == ["q1", "a1"]

    fresh_rewound = _make_agent(store, tmp_path)
    assert fresh_rewound._flush_messages_to_session_db([rewound_copy]) is True
    assert [r["content"] for r in transcript_rows(store, sid)] == ["q1", "a1", "a1 (edited)"]


@pytest.mark.parametrize("error", [
    sqlite3.OperationalError("database is locked"), StoreReplaced("replaced"), StoreQuarantined("quarantined"),
])
def test_failed_identity_read_keeps_new_work_for_recovery(store, tmp_path, monkeypatch, error):
    agent = _make_agent(store, tmp_path)
    sid = agent.session_id
    assert agent._flush_messages_to_session_db([{"role": "user", "content": "question"}])
    batch = _wire(conversation(store, sid)) + [{"role": "assistant", "content": "pending answer"}]
    fresh = _make_agent(store, tmp_path)

    def refuse(*args):
        raise error

    monkeypatch.setattr(type(store.messages), "active_replay_identities", refuse)
    assert fresh._flush_messages_to_session_db(batch) is False
    assert _row_count(store, sid) == 1
    assert all(_DB_PERSISTED_MARKER not in msg for msg in batch)
    rescue = tmp_path / "sessions" / f"{sid}.jsonl"
    if isinstance(error, (StoreReplaced, StoreQuarantined)):
        assert "pending answer" in rescue.read_text(encoding="utf-8")
    else:
        assert not rescue.exists()


@pytest.mark.parametrize("with_history", [False, True])
@pytest.mark.parametrize(("timestamp", "event"), [(2.0, "p2"), (1.0, "p1")])
def test_staged_input_with_a_copied_uid_is_new_even_beside_the_original(store, tmp_path, with_history, timestamp, event):
    agent = _make_agent(store, tmp_path)
    sid = agent.session_id
    first = {"role": "user", "content": "again", "timestamp": 1.0, "platform_message_id": "p1"}
    assert agent._flush_messages_to_session_db([first, {"role": "assistant", "content": "old answer"}])
    history = _wire(conversation(store, sid)) if with_history else []
    fresh = _make_agent(store, tmp_path)
    fresh._pending_cli_user_message = {"role": "user", "content": "again", "message_uid": first["message_uid"]}
    second, _ = _stage_turn_user_message(fresh, "again", None, timestamp, event, None, None)
    assert fresh._flush_messages_to_session_db([*history, second, {"role": "assistant", "content": "new answer"}])
    assert [(r["content"], r["platform_message_id"]) for r in transcript_rows(store, sid)] == [
        ("again", "p1"), ("old answer", None), ("again", event), ("new answer", None)]


def test_normal_turn_skips_identity_lookups(store, tmp_path, monkeypatch):
    agent = _make_agent(store, tmp_path)

    def unexpected_read(*args):
        pytest.fail("normal turns must not read history for deduplication")

    monkeypatch.setattr(type(store.messages), "active_replay_identities", unexpected_read)
    monkeypatch.setattr(type(store.messages), "read_transcript", unexpected_read)
    user, _ = _stage_turn_user_message(agent, "read", None, None, None, None, None)
    assert agent._flush_messages_to_session_db([user, {"role": "assistant", "content": "done"}])


def test_managed_worker_recognizes_its_own_history_without_a_second_read(store, tmp_path):
    agent = _make_agent(store, tmp_path)
    sid = agent.session_id
    assert agent._flush_messages_to_session_db([
        {"role": "user", "content": "first"}, {"role": "assistant", "content": "reply"}])
    scope = dict(epoch=store.runtime.begin_epoch(instance_id="fixture"), execution_id="w", session_id=sid, generation=0)
    store.worker_executions.register(**scope, kind="compute", adoption_secret="secret")
    operations = []

    def owner(method, **params):
        operations.append(params["operation"])
        return store.worker_executions.persist_operation(**params)

    worker = RuntimeSessionStore(owner, scope, tmp_path / "outbox")
    try:
        history = _wire(worker.get_messages_as_conversation(sid, repair_alternation=True))
        fresh = _make_agent(store, tmp_path)
        fresh._session_db, fresh.persistence = worker, None
        assert fresh._flush_messages_to_session_db(history)
        assert operations == ["compression.history", "transcript.append"]
        assert [r["content"] for r in transcript_rows(store, sid)] == ["first", "reply"]
    finally:
        worker.close()
