"""Regression: a boundary-aware partial compress must not adopt the full parent.

``compress_context`` re-reads the durable parent under the per-session compression lock and, when
that snapshot is longer than the transcript it was handed, ADOPTS it (the "grew before lease" path
in ``conversation_compression.py``). That is right for a full ``/compress``: a longer durable
parent means a concurrent writer committed a turn, and adopting keeps that turn in the summary
instead of aborting forever.

``/compress here N`` is different. The caller hands over only the pre-boundary HEAD and keeps the
last ``N`` exchanges verbatim (``verbatim_tail``), which the commit stores after the summary. The
durable parent is *necessarily* longer than that head — it still contains the tail — so the length
comparison fires by construction: the whole transcript gets summarized, and the rejoin then appends
the tail a second time (#71991).
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import storage_handle


def _build_agent_with_db(db, session_id: str):
    """Build an AIAgent wired to ``db`` and pinned to ``session_id``.

    Mirrors the helper in ``test_compression_adoption_preserves_live_tail.py``: stub the compressor
    so it returns deterministic output without an LLM call, and pin ``compression_in_place=False``
    so the rotation path (which owns "grew before lease" adoption) is exercised.
    """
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

    compressor = MagicMock()
    compressor.compress.return_value = [
        {"role": "user", "content": "[CONTEXT COMPACTION] summary"},
        {"role": "assistant", "content": "ok"},
    ]
    compressor.compression_count = 1
    compressor.last_prompt_tokens = 0
    compressor.last_completion_tokens = 0
    compressor._last_summary_error = None
    compressor._last_compress_aborted = False
    compressor._last_aux_model_failure_model = None
    compressor._last_aux_model_failure_error = None
    agent.context_compressor = compressor
    agent._compression_feasibility_checked = True
    agent.compression_in_place = False
    return agent


def _contents(rows) -> list:
    return [r.get("content") for r in rows]


def _seed_six_message_session(db, session_id: str) -> list:
    """Three user/assistant exchanges, fully durable. Returns the loaded transcript."""
    seed_session(db, session_id, "desktop")
    seed_messages(db, session_id, *(
        {"role": role, "content": content}
        for role, content in (("user", "q1"), ("assistant", "a1"), ("user", "q2"),
                              ("assistant", "a2"), ("user", "q3"), ("assistant", "a3"))
    ))
    return conversation(db, session_id)


def test_partial_head_reaches_summarizer_unadopted(tmp_path: Path) -> None:
    """``/compress here 2`` must summarize the head it was handed, not the full transcript."""
    db = storage_handle(tmp_path)
    session_id = "PARTIAL_HEAD_NOT_ADOPTED"
    full = _seed_six_message_session(db, session_id)
    head, tail = full[:2], full[2:]
    agent = _build_agent_with_db(db, session_id)

    agent._compress_context(head, "sys", approx_tokens=120_000, force=True, verbatim_tail=tail)

    assert agent.context_compressor.compress.call_count == 1
    assert _contents(agent.context_compressor.compress.call_args.args[0]) == ["q1", "a1"], (
        "A partial compress summarized more than the head it was handed: the durable-parent "
        "adoption guard replaced it with the full transcript (#71991)."
    )


def test_partial_head_rejoin_does_not_duplicate_tail(tmp_path: Path) -> None:
    """End-to-end: the kept tail must appear exactly once in the rotated result."""
    db = storage_handle(tmp_path)
    session_id = "PARTIAL_HEAD_REJOIN"
    full = _seed_six_message_session(db, session_id)
    head, tail = full[:2], full[2:]
    agent = _build_agent_with_db(db, session_id)

    result, _ = agent._compress_context(head, "sys", approx_tokens=120_000, force=True, verbatim_tail=tail)

    assert agent.session_id != session_id
    for rows in (result, conversation(db, agent.session_id)):
        assert _contents(rows).count("q3") == 1, (
            "The verbatim tail must appear exactly once; summarizing it via durable-parent "
            f"adoption duplicates it (#71991). Got {_contents(rows)!r}"
        )
