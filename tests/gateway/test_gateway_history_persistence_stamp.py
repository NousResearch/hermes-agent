from types import SimpleNamespace

from agent.compaction.modes import prepared as pc
from agent.session_persistence import _db_flush_collect
from gateway.run import _build_gateway_agent_history
from persistence.conversation.messages import ConversationRequest
from tests.agent.test_image_replay import _live_turn
from tests.agent.test_prepared_compaction import _grow, _messages, _summary_row
from tests.agent.test_prepared_compaction_saved import _stub_summaries
from tests.agent.test_prepared_compaction_would_grow import _agent
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def test_db_flush_collect_does_not_recollect_gateway_history_rows():
    """Verify tool turn flushes do not re-append rebuilt user/assistant rows to state.db (#123462)."""
    stored = [
        {"role": "user", "content": "first", "_db_persisted": True, "timestamp": 1.0},
        {"role": "assistant", "content": "reply", "_db_persisted": True},
    ]
    history, _ = _build_gateway_agent_history(stored)
    new = {"role": "user", "content": "new"}

    agent = SimpleNamespace(
        session_id="s",
        _flushed_db_message_ids=None,
        _last_flushed_db_idx=0,
        _db_flush_scan_prefix=None,
        _persist_user_message_idx=None,
        _pending_cli_user_message=None,
    )
    _rows, msgs = _db_flush_collect(agent, list(history) + [new], None)

    assert msgs == [new]


def test_gateway_reuses_summary_prepared_before_picture_replay(tmp_path):
    db = storage_handle(tmp_path)
    sid = "picture-replay"
    seed_session(db, sid, "telegram")
    agent, calls = _agent(db, sid), []
    _stub_summaries(agent, calls)
    live = _messages(30)[1:]
    live[6], _ = _live_turn(tmp_path, "picture.png", live[6]["content"])
    agent._flush_messages_to_session_db(live, [])
    thread = pc.maybe_prepare(agent, live, origin="tool-batch")
    assert thread is not None
    thread.join(5.0)
    assert calls == [True]
    entry = agent.context_compressor.prepared_compaction._entry
    assert entry is not None and entry.compress_start <= 6 < entry.compress_end

    stored = conversation(db, sid, ConversationRequest(repair_alternation=True))
    history, _ = _build_gateway_agent_history(stored)
    assert history[6]["content"].endswith("[screenshot]")
    compressed, _ = agent._compress_context(_grow(history, 6), "sys", approx_tokens=21_000, task_id=sid)
    assert calls == [True]
    assert "PREPARED summary" in _summary_row(compressed)["content"]
