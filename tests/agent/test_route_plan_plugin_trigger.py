"""A plugin engine whose own trigger is above its window compacts at the window.

The route plan caps such a trigger at the window. Every gate that compares against the plan's trigger then
asks the engine's own ``should_compress``, so the engine adopts the capped trigger when the plan is resolved:
otherwise overflow recovery armed from the plan finds the engine declining and fails the turn with every
attempt unused, and turn-start preflight neither compacts nor warns.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from agent.compaction.context_accounting import capture_usage_anchor
from agent.compaction.turn.preflight_flow import (
    TurnCompactionGuard, compress_after_tool_results, run_preflight_gate, run_turn_start_compaction,
)
from agent.context_engine import ContextEngine
from agent.model_metadata import estimate_tokens_rough
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session

WINDOW, OWN_TRIGGER = 100_000, 200_000


class _OverWindowEngine(ContextEngine):
    """Decides by its own ``threshold_tokens`` and keeps the first and last rows when it compacts."""

    name = "over-window"

    def __init__(self) -> None:
        self.context_length, self.threshold_tokens = WINDOW, OWN_TRIGGER
        self.compress_calls: list[Any] = []

    def update_from_response(self, usage: dict[str, Any]) -> None:
        pass

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return (prompt_tokens or 0) >= self.threshold_tokens

    def compress(self, messages: list[dict[str, Any]], current_tokens: int | None = None, focus_topic: str | None = None,
                 force: bool = False, memory_context: str = "") -> list[dict[str, Any]]:
        self.compress_calls.append(current_tokens)
        return messages[:1] + messages[-1:]


@pytest.fixture
def agent_with_engine():
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", quiet_mode=True,
                        skip_context_files=True, skip_memory=True)
    agent.client = MagicMock()
    engine = _OverWindowEngine()
    agent.context_compressor = engine
    agent.compression_enabled = True
    return agent, engine


def _rows(n: int, chars: int) -> list[dict[str, Any]]:
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i} " + "x" * chars} for i in range(n)]


def _route_reresolved_mid_turn(engine: _OverWindowEngine) -> None:
    """A mid-turn model switch or fallback: the engine re-derives its own trigger, above the window again."""
    engine.threshold_tokens = OWN_TRIGGER


def test_overflow_recovery_compacts_between_the_window_and_the_engine_trigger(agent_with_engine) -> None:
    agent, engine = agent_with_engine
    v = run_preflight_gate(
        agent, request_pressure_tokens=WINDOW + 100, _moa_prepared_request=None, pending_moa_prepared_request=None,
        messages=_rows(12, 50), system_message=None, user_message="hi", active_system_prompt="",
        conversation_history=[], api_call_count=1, compression_attempts=0, max_compression_attempts=3,
        effective_task_id="t", final_response=None, failed=False, _turn_exit_reason=None,
        _compression_timeout_exhausted=False, _preflight_compression_blocked=False,
        _provider_overflow_recovery_pending=True, _last_preflight_pressure=None,
        turn_compaction_guard=TurnCompactionGuard(),
    )
    assert engine.compress_calls == [WINDOW + 100]
    assert v.compression_attempts == 1 and v.action != "return" and v.failed is False
    assert engine.threshold_tokens == WINDOW


def test_turn_start_preflight_compacts_between_the_window_and_the_engine_trigger(agent_with_engine) -> None:
    agent, engine = agent_with_engine
    agent._cached_system_prompt = "sys"
    messages = _rows(40, 11_000)  # ~110K rough tokens: over the window, under the engine's own trigger
    out = run_turn_start_compaction(
        agent, messages=messages, system_message=None, active_system_prompt="sys", conversation_history=list(messages),
        current_turn_user_idx=len(messages) - 1, user_message=messages[-1]["content"], effective_task_id="t",
    )
    assert len(engine.compress_calls) >= 1 and WINDOW <= engine.compress_calls[0] < OWN_TRIGGER
    assert out.compressed is True


@pytest.mark.parametrize("plugin", [True, False])
def test_checkpoint_usage_at_first_send(tmp_path, plugin):
    session_id = "resumed"
    rows = _rows(26, 100_000)
    rows[0]["content"] = "start"
    rows[-1].update(content="done", codex_reasoning_items=[
        {"type": "compaction", "encrypted_content": "sealed", "_issuer_kind": "codex_backend", "_issuer_model": "gpt-5.6"}])
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, session_id, "test", title="Resumed session")
        seed_messages(store, session_id, *rows)
        store.sessions.patch_model_config(session_id, {"_usage_anchor": capture_usage_anchor(110_000, 10, rows)})

    with open_persistence(profile_scope(home=tmp_path)) as store:
        history = conversation(store, session_id)
        agent = AIAgent(model="gpt-5.6", provider="openai-codex", api_mode="codex_responses",
                        base_url="https://chatgpt.com/backend-api/codex", api_key="test-key",
                        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[],
                        session_id=session_id, persistence=store)
        engine = _OverWindowEngine()
        if plugin:
            agent.context_compressor = engine
        agent.context_compressor.context_length = 200_000
        agent.context_compressor.threshold_tokens = 150_000
        sent = []

        def send(body, **kwargs):
            saved = store.sessions.get_model_config_value(session_id, "_usage_anchor")
            sent.append((body, agent._usage_anchor, saved, list(engine.compress_calls)))
            return SimpleNamespace(
                output=[SimpleNamespace(type="message", status="completed",
                                        content=[SimpleNamespace(type="output_text", text="Resumed")])],
                usage=SimpleNamespace(input_tokens=500, output_tokens=10, total_tokens=510),
                status="completed", incomplete_details=None, model=agent.model)

        with (patch.object(agent, "_run_codex_stream", side_effect=send),
              patch.object(agent, "_compress_context", wraps=agent._compress_context) as compress):
            result = agent.run_conversation("after restart", conversation_history=history)
        assert result["completed"] and len(sent) == 1
        body, anchor, saved, passes = sent[0]
        assert saved == anchor
        if plugin:
            assert passes and passes[0] >= 600_000
            assert compress.call_args_list[0].kwargs["trigger"] == "turn_start_threshold"
            assert anchor is None and "context_management" not in body
        else:
            compress.assert_not_called()
            assert body["input"][0]["type"] == "compaction"
            assert anchor is None  # the built-in compressor drops it at resume, as before
        assert estimate_tokens_rough(json.dumps(body)) < 200_000


def test_post_tool_compaction_compacts_after_the_engine_rederived_its_trigger(agent_with_engine) -> None:
    agent, engine = agent_with_engine
    agent._cached_system_prompt = "sys"
    agent._compression_feasibility_checked, agent._compression_feasibility_route = True, None  # probed this session
    _route_reresolved_mid_turn(engine)
    messages = _rows(40, 11_000)
    verdict = compress_after_tool_results(
        agent, messages=messages, system_message=None, user_message=messages[-2]["content"], active_system_prompt="sys",
        conversation_history=list(messages), compression_attempts=0, max_compression_attempts=3, effective_task_id="t",
        final_response=None, turn_exit_reason=None, current_turn_user_idx=len(messages) - 2,
        turn_compaction_guard=TurnCompactionGuard(),
    )
    assert len(engine.compress_calls) >= 1 and WINDOW <= engine.compress_calls[0] < OWN_TRIGGER
    assert verdict.compression_attempts >= 1
