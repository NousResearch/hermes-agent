"""Read-side recovery of sessions an older build (or a mixed-version worker) already rotated.

Compaction no longer publishes continuation sessions, but a stored parent ended with ``end_reason='compression'``
must still be handled: a turn on it adopts the live continuation's transcript before building context, a compaction
under the lease adopts that continuation instead of summarizing the closed parent, and an orphan (no continuation,
no live compression lease) is reopened. Real AIAgent and SQLite store; only the summary call is stubbed.
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

from agent.conversation_compression import compress_context, recover_rotated_compression_session
from persistence import CompressionClosed
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence.core.identity import SessionId
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import storage_handle

PARENT, CHILD = "OLD_BUILD_PARENT", "OLD_BUILD_CHILD"
_PARENT_ROWS = [{"role": ("user", "assistant")[i % 2], "content": f"parent {i} " + "x" * 400} for i in range(12)]
_CHILD_ROWS = [{"role": "user", "content": "[CONTEXT COMPACTION] child summary"},
               {"role": "assistant", "content": "child tail"}]


def _agent(db, session_id):
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
                        quiet_mode=True, persistence=db, session_id=session_id, skip_context_files=True,
                        skip_memory=True)
    agent.context_compressor = MagicMock(compression_count=1, last_prompt_tokens=0, last_completion_tokens=0,
                                         _last_summary_error=None, _last_compress_aborted=False,
                                         _last_aux_model_failure_model=None, _last_aux_model_failure_error=None)
    agent.context_compressor.compress.return_value = [{"role": "user", "content": "[CONTEXT COMPACTION] new"}]
    agent._compression_feasibility_checked = True  # the probe would resolve a real auxiliary provider
    agent._session_db_created = True
    return agent


def _published_by_an_older_build(db):
    """A parent closed by compression with its live continuation, written the way older releases stored it."""
    seed_session(db, PARENT, "cli")
    seed_messages(db, PARENT, *_PARENT_ROWS)
    holder = "older-build"
    assert db.coordination.try_acquire_compression_lock(session_id=PARENT, holder=holder)
    try:
        db.lineage.publish_compression_child(
            PARENT, CompressionChild(session_id=SessionId(CHILD), source="cli", model="test/model"),
            [NewMessage.from_live(m) for m in _CHILD_ROWS], compression_lock_holder=holder)
    finally:
        db.coordination.release_compression_lock(session_id=PARENT, holder=holder)


@pytest.fixture
def db(tmp_path):
    return storage_handle(tmp_path)


def test_turn_start_adopts_the_live_continuation_and_its_transcript(db):
    _published_by_an_older_build(db)
    agent = _agent(db, PARENT)

    recovered = recover_rotated_compression_session(agent)

    assert recovered is not None and agent.session_id == CHILD
    assert [m["content"] for m in recovered] == [m["content"] for m in _CHILD_ROWS]
    assert agent._flushed_db_message_session_id == CHILD and agent._last_flushed_db_idx == len(recovered)
    assert len(conversation(db, PARENT)) == len(_PARENT_ROWS)  # the closed parent is untouched


def test_compaction_under_the_lease_adopts_the_continuation_without_summarizing(db):
    _published_by_an_older_build(db)
    agent = _agent(db, PARENT)  # a long-lived agent still on the parent when an older worker rotated it

    held = conversation(db, PARENT)
    compressed, _prompt = compress_context(agent, held, approx_tokens=120_000, system_message="sys")

    agent.context_compressor.compress.assert_not_called()
    assert agent.session_id == CHILD
    assert [m["content"] for m in compressed] == [m["content"] for m in _CHILD_ROWS]
    assert len(conversation(db, PARENT)) == len(_PARENT_ROWS)  # never rewritten
    assert db.sessions.get(PARENT).end_reason == "compression"
    assert not db.coordination.get_compression_lock_holder(session_id=PARENT)  # the lease was released


def test_compaction_on_a_closed_parent_without_a_continuation_sits_out(db):
    seed_session(db, PARENT, "cli")
    seed_messages(db, PARENT, *_PARENT_ROWS)
    db.sessions.end(PARENT, "compression")
    agent = _agent(db, PARENT)

    held = conversation(db, PARENT)
    compressed, _prompt = compress_context(agent, held, approx_tokens=120_000, system_message="sys")

    agent.context_compressor.compress.assert_not_called()
    assert compressed == held and agent.session_id == PARENT
    assert len(conversation(db, PARENT)) == len(_PARENT_ROWS)


def test_turn_start_reopens_an_orphan_so_its_turns_are_saved(db):
    seed_session(db, PARENT, "cli")
    seed_messages(db, PARENT, {"role": "user", "content": "before the crash"})
    db.sessions.end(PARENT, "compression")
    agent = _agent(db, PARENT)

    assert recover_rotated_compression_session(agent) is None
    assert agent.session_id == PARENT and db.sessions.get(PARENT).ended_at is None
    seed_messages(db, PARENT, {"role": "user", "content": "after recovery"})


def test_turn_start_keeps_an_orphan_closed_while_a_compression_lease_is_live(db, monkeypatch):
    from agent.compaction import conversation_compression_recovery as recovery

    monkeypatch.setattr(recovery, "_LEASED_PARENT_POLLS", 1)
    seed_session(db, PARENT, "cli")
    db.sessions.end(PARENT, "compression")
    assert db.coordination.try_acquire_compression_lock(session_id=PARENT, holder="publishing-worker")
    agent = _agent(db, PARENT)

    assert recover_rotated_compression_session(agent) is None
    assert db.sessions.get(PARENT).ended_at is not None
    with pytest.raises(CompressionClosed):
        seed_messages(db, PARENT, {"role": "user", "content": "must stay closed"})


def test_an_open_session_is_left_alone(db):
    seed_session(db, PARENT, "cli")
    agent = _agent(db, PARENT)

    assert recover_rotated_compression_session(agent) is None
    assert agent.session_id == PARENT
