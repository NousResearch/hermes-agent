"""Unit tests for local compaction summary budget bounds and default low reasoning effort."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from agent.context_compressor import (
    _LEAN_SESSION_LOG_BUDGET_TOKENS,
    _MIN_SUMMARY_TOKENS,
    _SUMMARY_RATIO,
    _SUMMARY_TOKENS_CEILING,
    ContextCompressor,
)


def test_summary_budget_bounds_large_context_windows():
    comp = ContextCompressor(
        model="openai/gpt-6.3-astra",
        provider="nous",
        config_context_length=1_000_000,
        quiet_mode=True,
    )
    assert comp.max_summary_tokens == _SUMMARY_TOKENS_CEILING == 4_000
    assert _LEAN_SESSION_LOG_BUDGET_TOKENS == 2_000
    assert _MIN_SUMMARY_TOKENS == 1500
    assert _SUMMARY_RATIO == 0.12

    big_turns = [{"role": "user", "content": "x" * 200_000}]
    budget = comp._compute_summary_budget(big_turns)
    assert budget == 4_000

    prompt = comp._build_summary_prompt("turns", budget, None, "", True)
    assert "target at most ~6000 tokens" in prompt[0]["content"]


def test_call_summary_llm_defaults_reasoning_effort_to_low_unless_configured(monkeypatch):
    captured: list[dict[str, Any]] = []

    def fake_call_llm(**kwargs):
        captured.append(kwargs)
        msg = SimpleNamespace(content="## Goal\nTest summary", reasoning_content=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")])

    monkeypatch.setattr("agent.context_compressor.call_llm", fake_call_llm)
    comp = ContextCompressor(model="openai/gpt-6.3-astra", provider="nous", quiet_mode=True)

    # Default (no explicit auxiliary.compression.reasoning_effort): sends low effort.
    monkeypatch.setattr("agent.auxiliary_task_config._get_auxiliary_task_config", lambda _t: {})
    comp._call_summary_llm([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], 0.0)
    assert captured[-1]["reasoning_config"] == {"enabled": True, "effort": "low"}

    # Explicit auxiliary.compression.reasoning_effort configured: do not override it.
    monkeypatch.setattr(
        "agent.auxiliary_task_config._get_auxiliary_task_config",
        lambda _t: {"reasoning_effort": "none"},
    )
    comp._call_summary_llm([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], 0.0)
    assert "reasoning_config" not in captured[-1]
