"""A local compaction write failure is not evidence the model cannot fit the conversation."""
import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.error_classifier import FailoverReason
from agent.turn_overflow import recover_from_overflow
from agent.turn_retry_state import TurnRetryState
from persistence.conversation.messages import NewMessage
from persistence.core.errors import StoreContention, StoreUnavailable
from tests.fixtures.storage_read import transcript_rows
from tests.gateway.test_local_post_delivery import _owner, _viewer


def _recover_local_turn(db, sid, messages, publication, attempts, monkeypatch):
    from run_agent import AIAgent

    monkeypatch.setattr("agent.context_compressor.get_model_context_length", lambda *a, **kw: 64000)
    agent = AIAgent(
        base_url="http://127.0.0.1:1/v1", provider="custom", api_key="unused-local-fixture",
        model="local-fixture", quiet_mode=True, enabled_toolsets=[], persistence=db, session_id=sid,
        platform="local", skip_context_files=True, skip_memory=True,
    )
    agent.compression_in_place = False
    agent._compression_feasibility_checked = True
    compressor = agent.context_compressor
    compressor.context_length = 64000
    compressor._last_compress_aborted = False
    compressor._last_summary_server_failure = False
    compressor._last_summary_fallback_used = False
    compressor._last_feasibility_skip = False
    history = list(messages)

    def summarize(*args, **kwargs):
        attempts.append("summary")
        if publication == "no-shrink":
            return list(messages)
        return [{"role": "user", "content": "[CONTEXT COMPACTION] short summary"}, *history[-2:]]

    monkeypatch.setattr(compressor, "compress", summarize)
    if publication in {"busy", "unavailable"}:
        error = StoreContention if publication == "busy" else StoreUnavailable

        def fail_publication(*args, **kwargs):
            attempts.append("failed-publication")
            raise error("synthetic SQLite publication failure")

        monkeypatch.setattr(db.lineage, "publish_compression_child", fail_publication)
    # The two-second pause is unrelated to the successful-compaction control.
    monkeypatch.setattr("agent.turn_overflow.time", SimpleNamespace(sleep=Mock()))
    retry = TurnRetryState()
    overflow = "The prompt is too long (64001 input tokens)."
    verdict = recover_from_overflow(
        agent, RuntimeError(overflow), SimpleNamespace(reason=FailoverReason.context_overflow), retry,
        status_code=400, error_msg=overflow, wrapped_output_cap_budget=None, messages=messages,
        api_messages=messages, system_message="system fixture", active_system_prompt="system fixture",
        conversation_history=history, approx_tokens=64001, compression_attempts=0, max_compression_attempts=3,
        api_call_count=1, effective_task_id="synthetic",
    )
    return verdict, retry, agent.session_id


@pytest.mark.asyncio
@pytest.mark.parametrize("publication", ["busy", "unavailable", "success", "no-shrink"])
async def test_auto_compaction_publication_outcomes(tmp_path, monkeypatch, publication):
    from gateway.session_local import create_local_session

    runner, authority, db = await _owner(tmp_path, monkeypatch)
    try:
        ref = create_local_session(authority, _viewer(), {
            "request_id": "test", "source": "gui", "model": "local-fixture", "toolsets": [],
            "cwd": str(tmp_path),
        })
        sid = ref.session_id
        live = authority.sessions[sid]
        entry = runner.session_store.get_or_create_session(live.source)
        db.sessions.set_title(sid, "Keep my conversation")
        messages = [
            {"role": "user" if i % 2 == 0 else "assistant",
             "content": f"history-{i} " + "locally generated text. " * 700}
            for i in range(20)
        ]
        db.messages.append_batch(sid, [NewMessage.from_live(msg) for msg in messages])
        before = [row["content"] for row in transcript_rows(db, sid)]
        for message in messages:
            message["_db_persisted"] = True

        attempts = []
        verdict, retry, active_sid = await asyncio.to_thread(
            _recover_local_turn, db, sid, messages, publication, attempts, monkeypatch,
        )
        if publication == "success":
            assert attempts == ["summary"]
            assert verdict.action == "break" and retry.restart_with_compressed_messages
            assert active_sid != sid
            assert db.sessions.get(active_sid).parent_session_id == sid
            return

        assert verdict.action == "return" and verdict.result
        assert active_sid == sid and [row["content"] for row in transcript_rows(db, sid)] == before
        response, kept = await runner._hmwa_compression_exhaustion_reset(
            verdict.result, verdict.result["final_response"], entry, live.route, live.source,
        )
        target = runner.session_store.peek_session_id(live.route)
        if publication == "no-shrink":
            assert attempts == ["summary"]
            assert verdict.result.get("compression_exhausted")
            assert kept.session_id == target != sid
            return
        assert attempts == ["summary", "failed-publication"]
        assert kept.session_id == target == sid
        assert db.sessions.get_title(sid) == "Keep my conversation"
        assert [row["content"] for row in transcript_rows(db, sid)] == before
        assert verdict.result.get("compression_deferred") and "temporarily paused" in response
    finally:
        db.close()
