"""A repeated summary stall keeps the stalled route in its backoff after the deterministic commit — #112420.

The stall ladder itself (first stall keeps the transcript, a repeated or over-window stall commits the
deterministic fallback summary with no further summary call, unchanged-at-deadline workers still take the rung,
the single-use deterministic pin) is a zero-mock property in
``tests/agent/compaction/test_compaction_d6b_attempt_storage_properties.py``. This test stays for the backoff the
cancelled primary worker records from its own thread (``stall_interrupted``): it fires only once the idle window
elapses, and the production 300 s floor on that window makes it reachable inside a unit budget only with the
patched timeout resolver below.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from unittest.mock import patch

import pytest

import agent.compaction.conversation_compression as cc
from agent.auxiliary_client import AuxiliaryExplicitCancellation
from agent.compaction.context_compressor import SUMMARY_PREFIX
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import storage_handle


def _make_agent(tmp_path, tag):
    db = storage_handle(Path(tmp_path) / f"home-{tag}")
    session_id = f"STALL_DETERMINISTIC_{tag}"
    seed_session(db, session_id, "cli")
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(
            api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model", quiet_mode=True,
            persistence=db, session_id=session_id, skip_context_files=True, skip_memory=True,
        )
    agent._compression_feasibility_checked = True
    agent.compression_in_place = True
    agent._cached_system_prompt = "sys"
    agent.context_compressor.threshold_tokens = 1_000
    return agent


def _transcript():
    return [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i} " + ("lorem ipsum " * 300)}
        for i in range(40)
    ]


def _stalling_call_llm(compressor, calls, *, fail_when_pinned=False):
    """Summary call that never streams: hangs until the host cancels the fence, like a held-open socket."""
    def _call(**kwargs):
        calls.append(kwargs.get("provider") or "primary")
        if fail_when_pinned and "provider" in kwargs:
            raise RuntimeError("fallback route exploded")
        cancelled = getattr(compressor, "_compression_cancelled_check", None)
        # The host cancels on its idle watchdog (a fraction of a second here). This deadline is only a
        # backstop so a bug cannot hang the suite; polling coarsely keeps the spin off a loaded box.
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and not (callable(cancelled) and cancelled()):
            time.sleep(0.01)
        raise AuxiliaryExplicitCancellation()

    return _call


def _summary_rows(messages):
    return [m for m in messages if isinstance(m.get("content"), str) and m["content"].startswith(SUMMARY_PREFIX)]


def _wait_cancelled_workers_settled():
    """A fence-cancelled worker keeps unwinding after ``_compress_context`` returns and records its
    ``stall_interrupted`` backoff from its own thread. Its admission slot frees only once it has returned,
    so a free pool means every late write has landed: the state read next is the state under test."""
    deadline = time.monotonic() + 30.0
    while cc._compress_admitted_count and time.monotonic() < deadline:
        time.sleep(0.01)
    assert cc._compress_admitted_count == 0, "a cancelled compression worker never finished unwinding"


@pytest.fixture
def fast_timeouts(monkeypatch):
    # The idle window bounds each attempt INCLUDING the deterministic rung's no-LLM compress pass (prompt
    # rebuild, SQLite commit, malloc_trim), which outran a 0.4 s window on loaded CI runners. 2 s keeps a
    # stall cheap while leaving that work several times its normal cost.
    monkeypatch.setattr(cc, "resolve_context_compression_timeouts", lambda compression_cfg=None: (2.0, 20.0))


def test_second_consecutive_stall_commits_the_deterministic_fallback_summary(tmp_path, fast_timeouts):
    """Real AIAgent + real ``compress_context`` + facade timeout wrap; only ``call_llm`` is stubbed.
    Stall 1: backoff recorded, transcript untouched. Stall 2 (after the backoff lapsed): the deterministic
    rung commits a fallback summary instead of continuing without compression."""
    agent = _make_agent(tmp_path, "A")
    compressor = agent.context_compressor
    calls = []
    live = _transcript()
    with patch("agent.compaction.context_compressor.call_llm", side_effect=_stalling_call_llm(compressor, calls)), \
            patch("agent.auxiliary_client._get_auxiliary_task_config", return_value={"fallback_chain": []}):
        first, _ = agent._compress_context(live, "sys", approx_tokens=50_000)
        assert first is live, "a first stall keeps the transcript and only arms the backoff"
        assert compressor._consecutive_timeout_failures >= 1
        assert compressor._summary_failure_cooldown_until > time.monotonic()
        assert calls == ["primary"], "no deterministic rung on the FIRST stall: the LLM route gets its backoff retry"

        # The backoff lapses; the still-oversized context re-triggers compression (the reporter's next turn).
        # The first attempt's cancelled worker re-arms the cooldown from its own thread after
        # ``_compress_context`` returned; clearing before it lands let a cooldown-skipped attempt commit the
        # static summary with no LLM call at all. Wait it out, then run the second attempt exactly once.
        _wait_cancelled_workers_settled()
        # One stall on the record (asserted above), lapsed backoff. Pinning the counter keeps a regression
        # that makes escalation harder (e.g. a threshold of 3) from satisfying itself.
        compressor._consecutive_timeout_failures = 1
        compressor._summary_failure_cooldown_until = 0.0
        compressor._session_db.messages.clear_compression_cooldown(compressor._session_id)
        calls.clear()
        second, _ = agent._compress_context(live, "sys", approx_tokens=50_000)

    assert second is not live and len(second) < len(live)
    assert len(_summary_rows(second)) == 1, "the deterministic fallback summary is committed as the handoff"
    assert calls == ["primary"], "the deterministic rung makes no summary LLM call"
    assert getattr(agent, "_last_compression_timed_out", None) is not True
    # The stalled LLM route stays in its backoff even though the deterministic rung committed. This arm
    # comes from the cancelled PRIMARY worker's `stall_interrupted` record (the deterministic retry path
    # never reaches `on_timeout`), written from that worker's thread — read it once the worker is done.
    _wait_cancelled_workers_settled()
    assert compressor._summary_failure_cooldown_until > time.monotonic(), (
        "the stalled LLM route keeps its stall backoff after the deterministic commit"
    )


