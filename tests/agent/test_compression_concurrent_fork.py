"""Agent builder kept for an importer outside this file.

The tests that lived here are replaced by
``tests/agent/compaction/test_compaction_r1_agent_properties/test_concurrent_fork_and_fences_properties.py``.
``_build_agent_with_db`` stays because ``tests/agent/test_idle_compaction_lock_and_guards.py`` imports it; rehome it
and delete this module once nothing does.
"""

from __future__ import annotations

import os
import time
from unittest.mock import MagicMock, patch


def _build_agent_with_db(
    db,
    session_id: str,
    *,
    stub_compressor: bool = True,
    engine_spec: bool = False,
):
    """Build an AIAgent that's wired to ``db`` and pinned to ``session_id``. ``engine_spec`` makes the stub a
    ``ContextEngine`` (a plugin engine), which compaction requires before it calls the engine's session hook."""
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            model="test/model",
            quiet_mode=True,
            persistence=db,
            session_id=session_id,
            skip_context_files=True,
            skip_memory=True,
        )

    # Stub the compressor so it returns deterministic output and DOESN'T make
    # an LLM call.  Sleep inside compress() so the two threads' compactions
    # actually overlap — without that the OS could happen to serialize them
    # and hide the bug.
    if not stub_compressor:
        return agent

    if engine_spec:
        from agent.context_engine import ContextEngine

        compressor = MagicMock(spec=ContextEngine)
    else:
        compressor = MagicMock()

    def _compress_with_overlap(*_a, **_kw):
        time.sleep(0.15)
        return [
            {"role": "user", "content": "[CONTEXT COMPACTION] summary"},
            {"role": "user", "content": "tail"},
        ]

    compressor.compress.side_effect = _compress_with_overlap
    compressor.compression_count = 1
    compressor.last_prompt_tokens = 0
    compressor.last_completion_tokens = 0
    compressor._last_summary_error = None
    compressor._last_compress_aborted = False
    compressor._last_aux_model_failure_model = None
    compressor._last_aux_model_failure_error = None
    agent.context_compressor = compressor
    # The compressor is a stub — the one-time compression-model feasibility
    # probe would resolve a REAL auxiliary provider (credential pools, live
    # token exchanges over the network on some dev machines). That makes the
    # first _compress_context call in a test nondeterministically slow (>2s)
    # and flakes event-based timing assertions. Mark it done: these tests
    # exercise locking/fencing, never aux-model feasibility.
    agent._compression_feasibility_checked = True
    return agent
