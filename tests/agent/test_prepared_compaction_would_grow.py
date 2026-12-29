"""A prepared summary that would grow the transcript never splices (``compression.prepare_ahead``).

The pass plans its window when it runs; by the compaction the transcript has grown and the fresh window
is larger. A summary no smaller than its own window would be refused at the commit as growing the
transcript, and that refusal strikes the anti-thrash breaker. Instead the compaction misses the splice
and summarises its fresh window inline in the same call, with no strike.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

from agent.compaction.modes import prepared as pc
from agent.compaction.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY
from tests.agent.test_prepared_compaction import _grow, _messages
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def _agent(db, session_id: str):
    from run_agent import AIAgent

    Path(os.environ["HERMES_HOME"], "config.yaml").write_text("compression:\n  prepare_ahead: true\n", encoding="utf-8")
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        agent = AIAgent(
            api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model", quiet_mode=True,
            persistence=db, session_id=session_id, skip_context_files=True, skip_memory=True,
        )
    agent._compression_feasibility_checked = True
    cc = agent.context_compressor
    cc.context_length, cc.threshold_tokens, cc.tail_token_budget = 40960, 20000, 2500
    cc.protect_first_n, cc.protect_last_n = 3, 5
    cc.last_prompt_tokens = 19500
    return agent


@pytest.mark.parametrize("pass_state", ["completed", "running"])
def test_a_prepared_summary_that_would_grow_falls_through_to_an_inline_summary(tmp_path, pass_state):
    db = storage_handle(tmp_path)
    seed_session(db, "S-GROW", "test")
    agent = _agent(db, "S-GROW")
    cc = agent.context_compressor
    release = threading.Event()
    if pass_state == "completed":
        release.set()

    def summarise(turns, focus_topic=None, **_):
        if threading.current_thread().name == "compaction-prepare":
            assert release.wait(5.0)
            return cc._with_summary_prefix("PREPARED " + "w" * 60_000)  # larger than its window
        return cc._with_summary_prefix(f"INLINE summary of {len(turns)} turns.")

    cc._generate_summary = summarise
    real_await = pc.PreparedCompaction._await

    def _await(self, pending):  # the running pass finishes once the compaction waits on it
        release.set()
        return real_await(self, pending)

    events = []
    msgs = _messages(30)[1:]
    with (
        patch.object(pc, "_record", side_effect=lambda event, **dims: events.append((event, dims.get("reason")))),
        patch.object(pc.PreparedCompaction, "_await", _await),
    ):
        thread = pc.maybe_prepare(agent, msgs, origin="tool-batch")
        assert thread is not None
        if pass_state == "completed":
            thread.join(5.0)
        grown = _grow(msgs, 6)
        compressed, _ = agent._compress_context(grown, "sys", approx_tokens=21_000, task_id="S-GROW")
        thread.join(5.0)

    summaries = [m["content"] for m in compressed if m.get(COMPRESSED_SUMMARY_METADATA_KEY)]
    assert len(summaries) == 1 and "INLINE summary" in summaries[0]  # committed in the same call
    assert cc._ineffective_compression_count == 0
    assert [e for e in events if e[0] in {"used", "discarded"}] == [("discarded", "would_grow")]
