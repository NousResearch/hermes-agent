"""E2E: compression.max_attempts=6 drives a 4th+ preflight compaction pass.

The turn-start preflight loop in ``agent/turn_context.py`` was hardcoded to
``range(3)``: even when every pass made real progress and the request stayed
over threshold, the 4th pass never ran, regardless of configuration.  The
loop now sizes itself from the same resolved ``compression.max_attempts`` cap
as the conversation loop's compression sites.

This test builds a real ``AIAgent`` from a config with
``compression.max_attempts: 6`` (the config-driven path through
``agent_init``), then drives a full ``run_conversation()`` turn in which the
estimated request size keeps shrinking ~10% per compaction but stays above
threshold — the exact "progress, but not enough yet" shape that legitimately
needs more than three rounds.  With cap=6 the preflight must run a 4th pass
(and ultimately all six).
"""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.context_compressor import HISTORICAL_TASK_HEADING, SUMMARY_PREFIX
from run_agent import AIAgent
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def _config(max_attempts) -> dict:
    return {
        "compression": {
            "enabled": True,
            "threshold": 0.50,
            "target_ratio": 0.20,
            "protect_first_n": 3,
            "protect_last_n": 20,
            "max_attempts": max_attempts,
        },
        "prompt_caching": {"cache_ttl": "5m"},
        "sessions": {},
        "bedrock": {},
    }


def _stop_response():
    msg = SimpleNamespace(
        content="done",
        reasoning_content=None,
        reasoning=None,
        tool_calls=None,
    )
    choice = SimpleNamespace(message=msg, finish_reason="stop")
    return SimpleNamespace(choices=[choice], model="test/model", usage=None)


def _make_agent(monkeypatch, tmp_path: Path, *, max_attempts) -> AIAgent:
    from hermes_cli import config as config_mod

    monkeypatch.setattr(
        config_mod, "load_config", lambda: _config(max_attempts)
    )

    monkeypatch.setattr(
        config_mod, "load_config_readonly", lambda: _config(max_attempts)

    )
    db = storage_handle(tmp_path)
    with (
        contextlib.redirect_stdout(io.StringIO()),
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            base_url="https://openrouter.ai/api/v1",
            api_key="test-key",
            model="test/model",
            enabled_toolsets=[],
            disabled_toolsets=[],
            quiet_mode=True,
            skip_memory=True,
            skip_context_files=True,
            persistence=db,
            session_id="preflight-cap-e2e",
        )
    agent.client = MagicMock()
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent._disable_streaming = True
    agent.tool_delay = 0
    agent.save_trajectories = False
    return agent


def test_preflight_runs_fourth_compaction_pass_at_cap_six(monkeypatch, tmp_path):
    agent = _make_agent(monkeypatch, tmp_path, max_attempts=6)
    # Config-driven attach seam (agent_init) resolved the raised cap.
    assert agent.max_compression_attempts == 6

    # Keep the request permanently over threshold while every compaction
    # makes material (~10% > the 5% progress floor) headway.
    compressor = agent.context_compressor
    compressor.threshold_tokens = 50_000
    # This is the attempt-cap invariant, not first-request deferral: the provider
    # is already known to omit usage, so its heuristic fallback may compact.
    compressor.note_usage_less_response()

    estimate_state = {"tokens": 1_000_000.0, "calls": 0}

    def _shrinking_estimate(*_args, **_kwargs):
        if estimate_state["calls"]:
            estimate_state["tokens"] *= 0.9
        estimate_state["calls"] += 1
        return int(estimate_state["tokens"])

    compress_calls = []

    def _fake_compress(messages, system_message, **_kwargs):
        compress_calls.append(len(messages))
        return messages, "compressed prompt"

    # 60 messages > protect_first_n + protect_last_n + 1, so the cheap
    # preflight count gate opens without patching internals.
    history = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"}
        for i in range(60)
    ]
    agent.client.chat.completions.create.return_value = _stop_response()

    with (
        patch(
            "agent.turn_context.estimate_request_tokens_rough",
            side_effect=_shrinking_estimate,
        ),
        patch.object(agent, "_compress_context", side_effect=_fake_compress),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        result = agent.run_conversation("hello", conversation_history=history)

    assert result["completed"] is True
    # The old hardcoded range(3) made a 4th pass impossible; cap=6 must
    # deliver it (and, with steady progress over threshold, all six).
    assert len(compress_calls) >= 4, (
        f"expected a 4th preflight compaction pass at cap=6, "
        f"got {len(compress_calls)} passes"
    )
    assert len(compress_calls) == 6


@pytest.mark.parametrize(("kind", "wake", "replace_at_turn_start"), [
    ("internal_notification", "The export is ready.", False),
    (None, "[IMPORTANT: Background process export finished]", False),
    ("internal_notification", "The export is ready.", True),
])
def test_preflight_delivers_only_the_current_notification(monkeypatch, tmp_path, kind, wake, replace_at_turn_start):
    """A completed assistant reply carrying the summary must not swallow this wake (#160755)."""
    agent = _make_agent(monkeypatch, tmp_path, max_attempts=2)
    compressor = agent.context_compressor
    compressor.threshold_tokens = 100
    compressor.note_usage_less_response()
    monkeypatch.setattr(compressor, "should_compress_preflight", lambda messages: replace_at_turn_start)
    compactions = []

    def compress(messages, system_message, *, trigger, **kwargs):
        compactions.append(trigger)
        if trigger == "engine_preflight":
            # An earlier compaction left an old event with identical words and timestamp.
            return [*messages[:-1], {**messages[-1], "platform_message_id": "old"}], system_message
        carrier = messages[-2].copy()
        summary = f"{SUMMARY_PREFIX}\n{HISTORICAL_TASK_HEADING}\nThe export was started."
        compressor._merge_summary_into_tail_row(carrier, summary, "assistant", False)
        return [messages[0], carrier, messages[-1].copy()], system_message

    history = [
        {"role": "user", "content": "Start the export."},
        {"role": "assistant", "content": "The export is running. " * 30, "finish_reason": "stop"},
    ]
    create = agent.client.chat.completions.create
    create.return_value = _stop_response()
    with (
        patch("agent.turn_context.estimate_request_tokens_rough", return_value=10),
        patch("agent.model_metadata.estimate_messages_tokens_rough",
              side_effect=lambda *a, **kw: 10 if "pre_api" in compactions else 200),
        patch("agent.conversation_loop._estimate_tools_tokens_rough", return_value=0),
        patch.object(agent, "_compress_context", side_effect=compress),
    ):
        result = agent.run_conversation(
            wake, conversation_history=history, persist_user_display_kind=kind, persist_user_platform_id="new",
        )
    assert compactions == (["engine_preflight", "pre_api"] if replace_at_turn_start else ["pre_api"])
    assert create.call_count == result["api_calls"] == (0 if replace_at_turn_start else 1)
    if not replace_at_turn_start:
        sent = create.call_args.kwargs["messages"]
        assert [m["content"] for m in sent if m["role"] == "user"].count(wake) == 1
        assert result["final_response"] == "done"


