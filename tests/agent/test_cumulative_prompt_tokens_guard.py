"""Regression tests guarding context compression and usage anchors against cumulative billing totals."""

from __future__ import annotations

from types import SimpleNamespace

from agent import turn_usage
from agent.usage_anchor import USAGE_ANCHOR_MODEL_CONFIG_KEY


def _make_agent(tmp_path, monkeypatch, *, context_length: int, threshold_tokens: int):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from run_agent import AIAgent

    agent = AIAgent(
        api_key="k",
        base_url="https://api.openai.com/v1",
        provider="openai",
        api_mode="chat_completions",
        model="gpt-4o",
        session_id="cum-usage-guard",
        platform="cli",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        save_trajectories=False,
        enabled_toolsets=["file"],
    )
    agent.context_compressor.context_length = context_length
    agent.context_compressor.threshold_tokens = threshold_tokens
    return agent


def _tiny_messages() -> list[dict]:
    return [
        {"role": "user", "content": "Read deploy-notes.md"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "line 1\n" * 10},
    ]


def _usage_obj(prompt_tokens: int, cached_tokens: int, completion_tokens: int = 2500):
    return SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached_tokens, cache_write_tokens=0),
        completion_tokens_details=None,
    )


def test_cumulative_prompt_tokens_exceeding_window_does_not_trigger_compaction(tmp_path, monkeypatch):
    agent = _make_agent(tmp_path, monkeypatch, context_length=200_000, threshold_tokens=100_000)
    try:
        messages = _tiny_messages()
        turn_usage.record_response_usage(
            agent,
            SimpleNamespace(usage=_usage_obj(607_947, 525_824), id="resp-1", model="gpt-4o"),
            messages=messages,
            api_call_count=1,
            api_duration=0.4,
            compression_attempts=0,
            max_compression_attempts=3,
        )

        assert agent.session_prompt_tokens == 607_947
        assert agent.context_compressor.should_compress() is False
        assert agent.context_compressor.last_prompt_tokens == 0
        assert getattr(agent, "_turn_base_usage_anchor", None) is None
    finally:
        agent.close()


def test_cumulative_prompt_tokens_above_100k_window_does_not_poison_anchor(tmp_path, monkeypatch):
    agent = _make_agent(tmp_path, monkeypatch, context_length=100_000, threshold_tokens=45_000)
    try:
        messages = _tiny_messages()
        turn_usage.record_response_usage(
            agent,
            SimpleNamespace(usage=_usage_obj(150_000, 60_000), id="resp-2", model="gpt-4o"),
            messages=messages,
            api_call_count=1,
            api_duration=0.3,
            compression_attempts=0,
            max_compression_attempts=3,
        )

        assert agent.session_prompt_tokens == 150_000
        assert agent.context_compressor.should_compress() is False
        assert getattr(agent, USAGE_ANCHOR_MODEL_CONFIG_KEY, None) is None
    finally:
        agent.close()


def test_plausible_in_window_prompt_tokens_still_triggers_compression_and_anchors(tmp_path, monkeypatch):
    agent = _make_agent(tmp_path, monkeypatch, context_length=200_000, threshold_tokens=100_000)
    try:
        messages = _tiny_messages()
        turn_usage.record_response_usage(
            agent,
            SimpleNamespace(usage=_usage_obj(120_000, 10_000, completion_tokens=500), id="resp-3", model="gpt-4o"),
            messages=messages,
            api_call_count=1,
            api_duration=0.3,
            compression_attempts=0,
            max_compression_attempts=3,
        )

        assert agent.session_prompt_tokens == 120_000
        assert agent.context_compressor.last_prompt_tokens == 120_000
        assert agent.context_compressor.should_compress() is True
        assert getattr(agent, "_turn_base_usage_anchor", None) is not None
    finally:
        agent.close()
