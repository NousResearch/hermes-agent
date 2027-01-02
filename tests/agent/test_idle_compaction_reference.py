"""Idle compaction measures the gap from the transcript, not the in-memory clock (#79357).

Every turn entry re-stamps ``agent._last_activity_ts`` before the idle check reads it:

- the durable turn lease's ``start()`` (``agent/turn_facade_lease.py``) calls
  ``_touch_activity("starting new turn")`` right before ``run_conversation``;
- the gateway's ``_init_cached_agent_for_turn`` resets it for cached agents;
- a rebuilt agent (cache eviction, restart) starts with it set to construction time.

So the gap measured from ``_last_activity_ts`` was always ~0 and idle compaction never
fired. The reference is now the newest timestamp among the transcript rows that precede
this turn's user message; ``_last_activity_ts`` is only the fallback for untimestamped
transcripts.
"""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import patch

from agent.compaction.turn.preflight_flow import idle_reference_timestamp
from agent.turn_context import build_turn_context
from tests.agent.test_compression_concurrent_fork import _build_agent_with_db
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import storage_handle


def _prep_idle_agent(db, session_id: str, *, idle_after: int = 60,
                     idle_gap: float = 3600.0):
    """Real AIAgent (mock compressor) primed so the idle trigger is eligible."""
    agent = _build_agent_with_db(db, session_id)
    agent.persistence = db  # the handle is the agent's store and its storage interface
    agent.compression_enabled = True
    agent.compression_idle_compact_after_seconds = idle_after
    agent._last_activity_ts = time.time() - idle_gap
    # The idle block reads these from the compressor; give the MagicMock real
    # numbers so the floor computation and the preflight gate behave.
    agent.context_compressor.threshold_tokens = 100_000
    agent.context_compressor.summary_target_ratio = 0.20
    agent.context_compressor.protect_first_n = 2
    agent.context_compressor.protect_last_n = 2
    agent.context_compressor.awaiting_real_usage_after_compression = False
    # No active failure cooldown unless a test installs one.
    agent.context_compressor.get_active_compression_failure_cooldown = (
        lambda *a, **k: None
    )
    agent._cached_system_prompt = "SYSTEM"
    return agent


def _run_prologue(agent, history, user_message="hello again",
                  rough_tokens: int = 999_999):
    """Invoke ``build_turn_context`` the way ``conversation_loop`` does.

    The token-threshold preflight gate is pinned False so these tests
    exercise the IDLE trigger in isolation (the preflight path has its own
    coverage in ``test_turn_context.py``). ``rough_tokens`` pins the estimate
    that the idle floor is compared against.
    """
    with patch("agent.auxiliary_client.set_runtime_main", lambda *a, **k: None), \
         patch("agent.turn_context._should_run_preflight_estimate",
               return_value=False), \
         patch("agent.turn_context.estimate_request_tokens_rough",
               return_value=rough_tokens):
        return build_turn_context(
            agent=agent,
            user_message=user_message,
            system_message=None,
            conversation_history=history,
            task_id=None,
            stream_callback=None,
            persist_user_message=None,
            restore_or_build_system_prompt=lambda *a, **k: None,
            install_safe_stdio=lambda: None,
            sanitize_surrogates=lambda s: s,
            summarize_user_message_for_log=lambda s: str(s),
            set_session_context=lambda _sid: None,
            set_current_write_origin=lambda _o: None,
        )


def _assert_fired_once(compress) -> None:
    """The trigger fired once. The stub's projection drops the current ask and has no uids, so compaction asks it
    again for the history alone (agent/turn_identity_projection.py): the retry sees exactly one row fewer."""
    first, retry = (c.args[0] for c in compress.call_args_list)
    assert retry == first[:-1]

def _timed_history(last_ts: float, n: int = 20) -> list:
    """Alternating user/assistant rows, one second apart, the newest at ``last_ts``."""
    rows = []
    for i in range(n):
        rows.append({
            "role": "user" if i % 2 == 0 else "assistant",
            "content": f"m{i}",
            "timestamp": last_ts - (n - 1 - i),
        })
    return rows


class TestIdleReferenceTimestamp:


    def test_none_without_usable_timestamps(self):
        msgs = [{"role": "user"}, {"role": "assistant", "timestamp": None},
                {"role": "assistant", "timestamp": True}, {"role": "assistant", "timestamp": "123"},
                {"role": "assistant", "timestamp": 0}, "not-a-dict", {"role": "user", "timestamp": 5.0}]
        assert idle_reference_timestamp(msgs, 6) is None

    def test_missing_index_scans_everything(self):
        msgs = [{"role": "user", "timestamp": 1.0}, {"role": "assistant", "timestamp": 2.0}]
        assert idle_reference_timestamp(msgs, None) == 2.0
        assert idle_reference_timestamp(msgs, -1) == 2.0


def _fresh(tmp_path: Path, sid: str, *, idle_after: int = 300):
    db = storage_handle(tmp_path)
    seed_session(db, sid, "cli")
    agent = _prep_idle_agent(db, sid, idle_after=idle_after)
    agent.context_compressor.emit_automatic_compaction_status = False
    return agent


def test_fires_after_turn_lease_restamps_the_activity_clock(tmp_path: Path) -> None:
    """Production order: lease.start() touches activity, then the idle check runs."""
    agent = _fresh(tmp_path, "IDLE_LEASE")
    agent._touch_activity("starting new turn")  # exactly what DurableTurnLease.start() does
    assert time.time() - agent._last_activity_ts < 5

    _run_prologue(agent, _timed_history(time.time() - 3600))

    _assert_fired_once(agent.context_compressor.compress)


def test_gateway_long_turn_does_not_count_as_idle_time(tmp_path: Path) -> None:
    from gateway.run import _build_gateway_agent_history

    agent = _fresh(tmp_path, "IDLE_GATEWAY", idle_after=3600)
    now = time.time()
    rows = _timed_history(now - 3 * 3600)
    rows[-1]["timestamp"] = now - 600
    replay, _ = _build_gateway_agent_history(rows)

    _run_prologue(agent, replay)

    agent.context_compressor.compress.assert_not_called()


def test_gateway_tool_activity_survives_replay() -> None:
    from gateway.run import _build_gateway_agent_history

    call = {"id": "t1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
    rows = [
        {"role": "user", "content": "read", "timestamp": 100},
        {"role": "assistant", "content": "", "tool_calls": [call], "timestamp": 200},
        {"role": "tool", "tool_call_id": "t1", "content": "result", "timestamp": 300},
        {"role": "assistant", "content": "done"},
    ]
    replay, _ = _build_gateway_agent_history(rows)

    assert idle_reference_timestamp(replay, 2) == 200
    assert idle_reference_timestamp(replay, None) == 300


def test_gateway_consecutive_user_repair_respects_recent_assistant(tmp_path: Path) -> None:
    """When consecutive-user repair folds a later user row into an older one, a recent assistant
    reply still anchors the idle check (#175972)."""
    from gateway.run import _build_gateway_agent_history
    from session_rules.turns import _merge_consecutive_users

    agent = _fresh(tmp_path, "IDLE_GATEWAY_CONSEC_USER", idle_after=3600)
    now = time.time()
    rows = _timed_history(now - 3 * 3600)
    # Insert a consecutive user message before the final assistant reply: repair folds it into the
    # earlier 3h-old user row (keeping the older timestamp), so only the assistant row is recent.
    rows.insert(-1, {"role": "user", "content": "follow-up before reply", "timestamp": now - 1800})
    rows[-1]["timestamp"] = now - 600
    replay, _ = _build_gateway_agent_history(rows)
    repaired, repairs = _merge_consecutive_users(replay)
    assert repairs == 1

    _run_prologue(agent, repaired)

    agent.context_compressor.compress.assert_not_called()


def test_recent_transcript_does_not_fire_even_if_the_clock_is_stale(tmp_path: Path) -> None:
    """The transcript wins over the in-memory clock in both directions."""
    agent = _fresh(tmp_path, "IDLE_RECENT")
    agent._last_activity_ts = time.time() - 86_400

    _run_prologue(agent, _timed_history(time.time() - 30))

    agent.context_compressor.compress.assert_not_called()


def test_untimestamped_transcript_falls_back_to_the_activity_clock(tmp_path: Path) -> None:
    agent = _fresh(tmp_path, "IDLE_FALLBACK")
    agent._last_activity_ts = time.time() - 3600

    _run_prologue(agent, [{"role": "user", "content": f"m{i}"} for i in range(20)])

    _assert_fired_once(agent.context_compressor.compress)
