"""Agent builder kept for importers outside this file.

The tests that lived here are replaced by ``tests/agent/compaction/test_compaction_d6a_properties.py`` (section
g3). ``_build_agent_with_db`` and ``_msgs`` stay because another test module imports them; rehome them and delete
this module once it no longer does.
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

from agent.context_engine import ContextEngine


def _build_agent_with_db(db, session_id: str, platform: str = "telegram"):
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            model="test/model",
            platform=platform,
            quiet_mode=True,
            persistence=db,
            session_id=session_id,
            skip_context_files=True,
            skip_memory=True,
        )

    # A context engine: the boundary hook is only offered to ContextEngine instances.
    compressor = MagicMock(spec=ContextEngine)
    compressor.compress.return_value = [
        {"role": "user", "content": "[CONTEXT COMPACTION] summary"},
        {"role": "user", "content": "tail"},
    ]
    compressor.compression_count = 1
    compressor.last_prompt_tokens = 0
    compressor.last_completion_tokens = 0
    compressor._last_summary_error = None
    compressor._last_compress_aborted = False
    compressor._last_summary_auth_failure = False
    compressor._last_aux_model_failure_model = None
    compressor._last_aux_model_failure_error = None
    agent.context_compressor = compressor
    return agent


def _msgs(n=20):
    return [{"role": "user", "content": f"m{i}"} for i in range(n)]
