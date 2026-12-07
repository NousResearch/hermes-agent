"""Integration test: ``finalize_turn`` forwards the turn's real usage to the
``ContextEngine.on_turn_complete()`` observation hook.

The hook is the engine's post-turn observation point, so it must receive the
completed turn's canonical token usage (prompt/completion/total + the canonical
``input_tokens`` / ``output_tokens`` / ``cache_read_tokens`` /
``cache_write_tokens`` / ``reasoning_tokens`` buckets) when the host has it —
not a hardcoded ``None`` — so the engine can weigh how large/expensive the
selected context was before the next ``select_context()``.

The conversation loop stashes the most recent provider response's usage on the
agent as ``_last_turn_usage`` (the same dict shape fed to
``update_from_response``); ``finalize_turn`` forwards it. On turns that never
reach a provider response (early failure / interrupt) it stays ``None`` and the
hook receives ``None``. These tests pin both ends of that contract through the
real ``finalize_turn`` call site (the path that previously passed
``usage=None``).
"""

from __future__ import annotations

from typing import Any, Dict, List
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import openai
import pytest

from agent.context_engine import ContextEngine

# Reuse the minimal agent harness that exercises the real finalize_turn path.
from tests.agent.test_turn_finalizer_cleanup_guard import _StubAgent, _run


class _CapturingEngine(ContextEngine):
    """Engine that records what on_turn_complete() receives."""

    last_prompt_tokens = 0

    def __init__(self) -> None:
        self.captured: dict[str, Any] = {}
        self.observations: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return "capturing"

    def update_from_response(self, usage: dict[str, Any]) -> None:
        pass

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return False

    def compress(
        self,
        messages: list[dict[str, Any]],
        current_tokens: int | None = None,
        focus_topic: str | None = None,
    ) -> list[dict[str, Any]]:
        return messages

    def on_turn_complete(self, messages, usage=None, **kwargs):
        self.observations.append({"messages": messages, "usage": usage, **kwargs})
        self.captured["seen"] = True
        self.captured["usage"] = usage
        self.captured["kwargs"] = kwargs


CANONICAL_USAGE = {
    "prompt_tokens": 1200,
    "completion_tokens": 80,
    "total_tokens": 1280,
    "input_tokens": 1200,
    "output_tokens": 80,
    "cache_read_tokens": 1024,
    "cache_write_tokens": 0,
    "reasoning_tokens": 16,
}


def _agent_with_engine() -> _StubAgent:
    agent = _StubAgent(raise_in=())
    agent.context_compressor = _CapturingEngine()
    return agent


def test_finalize_turn_forwards_canonical_usage_when_available():
    """A completed turn forwards the stashed canonical usage dict intact."""
    agent = _agent_with_engine()
    agent._last_turn_usage = dict(CANONICAL_USAGE)

    _run(agent, final_response="done")

    captured = agent.context_compressor.captured
    assert captured.get("seen") is True
    # The full canonical bucket set is forwarded unchanged — the engine relies
    # on cache_read/write + reasoning, not just the legacy aggregate keys.
    assert captured["usage"] == CANONICAL_USAGE
    # Turn metadata still rides alongside usage.
    assert captured["kwargs"]["turn_id"] == "turn-1"




def test_finalization_seam_observes_interrupted_turn_with_none_usage():
    """Pins the documented coverage contract for on_turn_complete().

    on_turn_complete() fires from the turn-finalization seam and reports
    ``usage=None`` on a finalized turn that never reached a provider response
    (e.g. interrupt), forwarding the ``interrupted`` flag. This is the testable
    (positive) half of the contract.

    Terminal retry-loop returns have separate runtime regressions below.
    """
    from agent.turn_finalizer import finalize_turn

    agent = _agent_with_engine()
    if hasattr(agent, "_last_turn_usage"):
        delattr(agent, "_last_turn_usage")  # never reached a provider response

    finalize_turn(
        agent,
        final_response="interrupted mid-turn",
        api_call_count=1,
        interrupted=True,
        failed=False,
        messages=[
            {"role": "user", "content": "do a thing"},
            {"role": "assistant", "content": "partial"},
        ],
        conversation_history=None,
        effective_task_id="task-1",
        turn_id="turn-int",
        user_message="do a thing",
        original_user_message="do a thing",
        _should_review_memory=False,
        _turn_exit_reason="interrupt",
    )

    captured = agent.context_compressor.captured
    assert captured.get("seen") is True
    assert captured["usage"] is None
    assert captured["kwargs"]["interrupted"] is True
    assert captured["kwargs"]["turn_id"] == "turn-int"


def _runtime_agent():
    from run_agent import AIAgent

    with (
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            model="test-model", provider="openai", api_mode="chat_completions",
            api_key="test-key", base_url="http://127.0.0.1:9/v1", quiet_mode=True,
            skip_context_files=True, skip_memory=True,
        )
    agent.client = MagicMock()
    agent._cached_system_prompt = "Test system prompt."
    agent._use_prompt_caching = False
    agent.compression_enabled = False
    agent.save_trajectories = False
    agent.context_compressor = _CapturingEngine()
    return agent


def _terminal_response(kind):
    if kind == "provider":
        return openai.AuthenticationError(
            "Invalid API key",
            response=httpx.Response(401, request=httpx.Request("POST", "http://127.0.0.1:9/v1")),
            body=None,
        )
    return SimpleNamespace(
        choices=[SimpleNamespace(
            finish_reason="content_filter" if kind == "policy" else "stop",
            message=SimpleNamespace(content="response", tool_calls=None, reasoning_content=None),
        )],
        usage=None,
    )


def _runtime_turn(agent, response, history):
    if isinstance(response, BaseException):
        agent.client.chat.completions.create.side_effect = response
    else:
        agent.client.chat.completions.create.side_effect = None
        agent.client.chat.completions.create.return_value = response
    with (
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        return agent.run_conversation("hello", conversation_history=history, task_id="task-observation")


@pytest.mark.parametrize("kind", ["policy", "provider"])
def test_retry_terminal_observes_returned_history_once(kind):
    agent = _runtime_agent()
    history = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "done"}]
    result = _runtime_turn(agent, _terminal_response(kind), history)

    assert result["completed"] is False
    assert len(agent.context_compressor.observations) == 1
    observed = agent.context_compressor.observations[0]
    assert observed["messages"] == result["messages"]
    assert observed["task_id"] == "task-observation"
    assert observed["failed"] is True
    if kind == "policy":
        assert result["failure_reason"] == "content_policy_blocked"
        assert observed["messages"] == history


def test_normal_and_terminal_turns_each_observe_once():
    agent = _runtime_agent()
    first = _runtime_turn(agent, _terminal_response("normal"), [])
    assert first["completed"] is True
    assert len(agent.context_compressor.observations) == 1

    second = _runtime_turn(agent, _terminal_response("provider"), first["messages"])
    assert second["completed"] is False
    assert len(agent.context_compressor.observations) == 2
