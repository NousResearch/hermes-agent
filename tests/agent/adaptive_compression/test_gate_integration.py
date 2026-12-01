"""End-to-end: ``run_conversation`` with real tool rounds, provider timings on each response, and the
adaptive trigger asking the existing compressor to run at the post-tool boundary.

The compressor is a double (its own behaviour is covered by the compressor suites); these tests pin
the contract between the turn loop and the adaptive controller: what fires, when, with which trigger,
and that nothing changes when the feature is off.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.adaptive_compression import ADAPTIVE_TRIGGER, attach_adaptive_compression
from agent.adaptive_compression.baseline import REGISTRY
from run_agent import AIAgent

ADAPTIVE = {"enabled": True, "local_only": False, "consecutive_slow_samples": 3, "min_generated_tokens": 64,
            "min_context_tokens": 65_536, "min_tokens_per_second": 8.0}


def _usage(prompt: int, completion: int = 400):
    return SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion,
                           prompt_tokens_details=None, completion_tokens_details=None)


def _timings(tps: float, n: int = 400):
    return {"predicted_n": n, "predicted_ms": n / tps * 1000.0, "prompt_n": 1000, "prompt_ms": 1000.0}


def _tool_response(i: int, *, prompt: int, tps: float):
    call = SimpleNamespace(id=f"call_{i}", type="function",
                           function=SimpleNamespace(name="web_search", arguments='{"query": "x"}'))
    msg = SimpleNamespace(content=None, reasoning_content=None, reasoning=None, tool_calls=[call])
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")], model="local/model",
                           usage=_usage(prompt), timings=_timings(tps))


def _stop_response(*, prompt: int, tps: float):
    msg = SimpleNamespace(content="done", reasoning_content=None, reasoning=None, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], model="local/model",
                           usage=_usage(prompt), timings=_timings(tps))


def _compressor(static_due: bool = False) -> MagicMock:
    compressor = MagicMock()
    compressor.protect_first_n, compressor.protect_last_n = 3, 20
    compressor.threshold_tokens = 200_000
    compressor.context_length = 262_144
    compressor.last_prompt_tokens = 0
    compressor.compression_count = 0
    compressor.awaiting_real_usage_after_compression = False
    compressor.should_compress.return_value = static_due
    compressor.should_defer_preflight_to_real_usage.return_value = True
    compressor.get_active_compression_failure_cooldown.return_value = None
    return compressor


@pytest.fixture(autouse=True)
def _clean_registry():
    REGISTRY.clear()
    yield
    REGISTRY.clear()


@pytest.fixture()
def agent():
    tools = [{"type": "function", "function": {"name": "web_search", "description": "search",
                                               "parameters": {"type": "object", "properties": {}}}}]
    with (
        patch("model_tools.get_tool_definitions", return_value=tools),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        a = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", quiet_mode=True,
                    skip_context_files=True, skip_memory=True, max_iterations=12)
    a.client = MagicMock()
    a._cached_system_prompt = "You are helpful."
    a._use_prompt_caching = False
    a._disable_streaming = True
    a.tool_delay = 0
    a.save_trajectories = False
    a.compression_enabled = True
    a.context_compressor = _compressor()
    return a


def _run(agent, responses, *, compress_result=None):
    agent.client.chat.completions.create.side_effect = responses
    calls = []

    def fake_compress(messages, system_message, **kwargs):
        calls.append({"messages": list(messages), **kwargs})
        if compress_result == "unchanged":
            return messages, system_message
        agent.context_compressor.compression_count += 1
        return messages[:1] + messages[-2:], "compressed prompt"

    with (
        patch.object(agent, "_compress_context", side_effect=fake_compress),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
        patch("model_tools.handle_function_call", lambda *a, **k: json.dumps({"ok": True})),
    ):
        result = agent.run_conversation("long autonomous task")
    return result, calls


def _slow_loop(n_tools: int, tps: float = 1.2, prompt: int = 143_800):
    return [_tool_response(i, prompt=prompt + i * 500, tps=tps) for i in range(n_tools)] + [
        _stop_response(prompt=prompt + n_tools * 500, tps=tps)]


def test_disabled_feature_changes_nothing(agent):
    attach_adaptive_compression(agent, None)
    assert agent.adaptive_compression is None
    result, calls = _run(agent, _slow_loop(5))
    assert result["completed"] is True
    assert calls == []


def test_sustained_degradation_compacts_at_post_tool_boundary(agent):
    attach_adaptive_compression(agent, ADAPTIVE)
    result, calls = _run(agent, _slow_loop(5))
    assert result["completed"] is True
    assert len(calls) == 1
    call = calls[0]
    assert call["trigger"] == ADAPTIVE_TRIGGER
    # Safe boundary: the compressor sees complete tool-call/tool-result pairs, never a pending call.
    msgs = call["messages"]
    assert msgs[-1]["role"] == "tool"
    issued = {tc["id"] for m in msgs if m.get("role") == "assistant" for tc in (m.get("tool_calls") or [])}
    answered = {m.get("tool_call_id") for m in msgs if m.get("role") == "tool"}
    assert issued == answered
    events = [e["event"] for e in agent.adaptive_compression.events]
    assert events.index("requested") < events.index("started") < events.index("completed")


def test_healthy_throughput_at_large_context_never_compacts(agent):
    attach_adaptive_compression(agent, ADAPTIVE)
    _result, calls = _run(agent, _slow_loop(6, tps=24.0))
    assert calls == []


def test_static_threshold_keeps_priority(agent):
    attach_adaptive_compression(agent, ADAPTIVE)
    agent.context_compressor = _compressor(static_due=True)
    _result, calls = _run(agent, _slow_loop(5))
    triggers = {c["trigger"] for c in calls}
    assert "post_tool" in triggers and ADAPTIVE_TRIGGER not in triggers


def test_compression_failure_keeps_conversation_running(agent):
    attach_adaptive_compression(agent, ADAPTIVE)
    result, calls = _run(agent, _slow_loop(6), compress_result="unchanged")
    assert result["completed"] is True
    assert len(calls) == 1  # backs off (cooldown) instead of retrying every tool round
    assert [e for e in agent.adaptive_compression.events if e["event"] == "failed"]


def test_missing_telemetry_never_compacts_or_fails(agent):
    attach_adaptive_compression(agent, ADAPTIVE)
    responses = _slow_loop(5)
    for r in responses:
        r.timings = None  # non-streamed and no provider timings: unreliable, skipped
    result, calls = _run(agent, responses)
    assert result["completed"] is True
    assert calls == []
    assert [e for e in agent.adaptive_compression.events if e["event"] == "telemetry_unavailable"]


def test_compression_disabled_globally_disables_adaptive(agent):
    attach_adaptive_compression(agent, ADAPTIVE)
    agent.compression_enabled = False
    _result, calls = _run(agent, _slow_loop(5))
    assert calls == []
