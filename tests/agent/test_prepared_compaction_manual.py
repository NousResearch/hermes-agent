"""A plain manual ``/compress`` splices the summary ``compression.prepare_ahead`` prepared.

The summary was prepared for exactly this compaction, so a plain ``/compress`` uses it (or waits for the
running pass) instead of paying for a second one; ``/compress <focus>`` and ``/compress here [N]`` ask for a
summary of their own and still write a new one. Driven through ``compress_now`` on a real agent, with only
the summary model stubbed.
"""
from __future__ import annotations

import os
import threading
from unittest.mock import MagicMock, patch

import pytest

from agent.compaction.modes import prepared as pc
from agent.compaction.modes.manual import compress_now, parse_compress_args
from agent.compaction.modes.prepared import PreparedCompaction
from tests.agent.test_compaction_offload import _transcript


@pytest.mark.parametrize(("args", "pass_state", "fresh"), [
    ("", "completed", False), ("", "running", False),
    ("keep the codenames", "completed", True), ("here 1", "completed", True),
], ids=["plain", "plain-pass-running", "focus", "here"])
def test_plain_manual_compress_splices_the_prepared_summary(tmp_path, monkeypatch, args, pass_state, fresh):
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent
    from tests.fixtures.storage_read import conversation
    from tests.fixtures.storage_seed import seed_messages, seed_session

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    gate, calls = threading.Event(), []

    def _summary_model(**_kw):
        prepared = threading.current_thread().name == "compaction-prepare"
        if prepared and pass_state == "running":
            assert gate.wait(10), "the compaction never waited on the running pass"
        calls.append("pass" if prepared else "inline")
        response = MagicMock()
        response.choices = [MagicMock()]
        response.choices[0].message.content = f"## Goal\nSummary {len(calls)} by the {calls[-1]} call."
        return response

    real_await = PreparedCompaction._await

    def _await(self, pending):  # the pass finishes only once the compaction waits on it
        gate.set()
        return real_await(self, pending)

    db = open_persistence(profile_scope(home=tmp_path), eager=True)
    try:
        seed_session(db, "sid", "cli", model="test/model")
        seed_messages(db, "sid", *_transcript()[1:])
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
            agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
                            quiet_mode=True, session_db=db, persistence=db, session_id="sid", skip_context_files=True,
                            skip_memory=True)
        agent._compression_feasibility_checked = True
        cc = agent.context_compressor
        cc.prepared_compaction = cc.prepared_compaction or PreparedCompaction()
        cc.last_prompt_tokens = cc.threshold_tokens - 1
        history = conversation(db, "sid")
        with (patch("agent.compaction.context_compressor.call_llm", side_effect=_summary_model),
              patch.object(PreparedCompaction, "_await", _await)):
            thread = pc.maybe_prepare(agent, history, origin="turn-end")
            assert thread is not None
            if pass_state == "completed":
                thread.join(10)
                assert cc.prepared_compaction._entry is not None
            result = compress_now(agent, history, parse_compress_args(args), system_message="")
            thread.join(10)
            from agent.compaction.conversation_compression import finalize_context_engine_compression_notification
            assert bool(db.sessions.get_model_config_value("sid", pc.SAVED_SUMMARY_KEY)) is not fresh
            finalize_context_engine_compression_notification(agent, committed=result.committed)
            assert db.sessions.get_model_config_value("sid", pc.SAVED_SUMMARY_KEY) is None
    finally:
        db.close()

    assert result.committed
    summary = next(m["content"] for m in result.after_messages if "## Goal" in str(m.get("content")))
    assert calls == (["pass", "inline"] if fresh else ["pass"])
    assert ("by the inline call" if fresh else "Summary 1 by the pass call") in summary
    assert cc.prepared_compaction._entry is None and cc.prepared_compaction._pending is None
