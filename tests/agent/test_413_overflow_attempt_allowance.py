"""A provider-proven 413 keeps its own compression allowance beyond the shared per-turn cap, and
falls back to the deterministic tool-result prune when the summary pass cannot shrink the payload."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.turn_overflow import _Recovery, _recover_payload_too_large
from agent.turn_retry_state import TurnRetryState
from run_agent import AIAgent


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    import time as _time

    monkeypatch.setattr(_time, "sleep", lambda *_a, **_k: None)


def _new_test_agent() -> AIAgent:
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        a = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://inference-api.nousresearch.com/v1",
            provider="nous",
            model="google/gemini-4-neon",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
        a.client = MagicMock()
        a._cached_system_prompt = "You are helpful."
        a._use_prompt_caching = False
        a.compression_enabled = True
        a.save_trajectories = False
        return a


def _big_history() -> list[dict]:
    return [
        {"role": "user", "content": "A" * 200_000},
        {"role": "assistant", "content": "B" * 200_000},
        {"role": "user", "content": "continue"},
    ]


def _recovery(agent: AIAgent, msgs: list[dict], *, compression_attempts: int) -> _Recovery:
    return _Recovery(
        agent=agent, api_messages=list(msgs), system_message="sys", effective_task_id="t",
        api_call_count=1, max_compression_attempts=3, messages=list(msgs),
        active_system_prompt="sys", conversation_history=[], approx_tokens=100_000,
        compression_attempts=compression_attempts,
    )


def _compress_to(triggers: list, shrunk: list[dict] | None):
    def _compress(before, system_message, **kwargs):
        triggers.append(kwargs.get("trigger"))
        return (list(shrunk) if shrunk is not None else before), system_message

    return _compress


def _prune_to(pruned: list[dict]):
    return SimpleNamespace(prune_tool_results_only=lambda messages, **kwargs: (list(pruned), 1))


def test_a_413_still_compresses_after_preemptive_passes_spent_the_cap(monkeypatch):
    agent = _new_test_agent()
    triggers: list = []
    monkeypatch.setattr(agent, "_compress_context", _compress_to(triggers, [{"role": "user", "content": "short"}]))
    st = _recovery(agent, _big_history(), compression_attempts=3)

    verdict = _recover_payload_too_large(st, TurnRetryState(), "413 Request Entity Too Large")

    assert triggers == ["overflow"]
    assert verdict.action == "break"
    assert verdict.compression_attempts == 4


def test_the_allowance_is_bounded(monkeypatch):
    agent = _new_test_agent()
    triggers: list = []
    monkeypatch.setattr(agent, "_compress_context", _compress_to(triggers, None))
    st = _recovery(agent, _big_history(), compression_attempts=5)

    verdict = _recover_payload_too_large(st, TurnRetryState(), "413 Request Entity Too Large")

    assert triggers == []
    assert verdict.action == "return"
    assert verdict.result["failed"] is True
    assert verdict.result.get("compression_exhausted") is True


def test_a_summary_that_cannot_shrink_falls_back_to_the_tool_result_prune(monkeypatch):
    agent = _new_test_agent()
    triggers: list = []
    monkeypatch.setattr(agent, "_compress_context", _compress_to(triggers, None))
    pruned = _big_history()[:1] + [{"role": "assistant", "content": "stub"}, {"role": "user", "content": "continue"}]
    agent.context_compressor = _prune_to(pruned)
    _retry = TurnRetryState()
    st = _recovery(agent, _big_history(), compression_attempts=3)

    verdict = _recover_payload_too_large(st, _retry, "413 Request Entity Too Large")

    assert triggers == ["overflow"]
    assert verdict.action == "break"
    assert verdict.messages == pruned
    assert _retry.restart_with_compressed_messages is True


def test_a_prune_that_reclaims_too_little_leaves_the_history_untouched(monkeypatch):
    agent = _new_test_agent()
    monkeypatch.setattr(agent, "_compress_context", _compress_to([], None))
    history = _big_history()
    barely = history[:1] + [{"role": "assistant", "content": "B" * 196_000}, history[2]]
    agent.context_compressor = _prune_to(barely)
    _retry = TurnRetryState()
    st = _recovery(agent, history, compression_attempts=3)

    verdict = _recover_payload_too_large(st, _retry, "413 Request Entity Too Large")

    assert verdict.action == "return"
    assert verdict.result["failed"] is True
    assert verdict.messages == history
    assert _retry.restart_with_compressed_messages is False
