"""Behavior-contract tests proving superseded stream attempts cannot leak into active callbacks."""

from __future__ import annotations

import threading


def _make_agent():
    from run_agent import AIAgent

    agent = AIAgent(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        model="test/model",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    agent.api_mode = "chat_completions"
    agent._interrupt_requested = False
    agent._reset_stream_delivery_tracking()
    agent._stream_reasoning_hooks_enabled = False
    return agent


def test_superseded_reasoning_delta_does_not_silence_active_inline_think():
    agent = _make_agent()
    seen_reasoning: list[str] = []
    seen_text: list[str] = []
    agent.reasoning_callback = seen_reasoning.append
    agent.stream_delta_callback = seen_text.append

    a_claimed = threading.Event()
    b_claimed = threading.Event()

    def _attempt_a() -> None:
        agent._claim_stream_writer()
        a_claimed.set()
        assert b_claimed.wait(timeout=2.0)
        # Late native reasoning delta from superseded attempt A must be dropped BEFORE
        # mutating _native_reasoning_streamed.
        agent._fire_reasoning_delta("stale A reasoning", inline=False)

    t = threading.Thread(target=_attempt_a)
    t.start()
    assert a_claimed.wait(timeout=2.0)

    agent._claim_stream_writer()
    b_claimed.set()
    t.join(timeout=2.0)
    assert not t.is_alive()

    assert agent._native_reasoning_streamed is False
    assert seen_reasoning == []
    # Active attempt B can still forward inline <think> reasoning.
    agent._fire_stream_delta("<think>B thought</think>B reply")
    assert seen_reasoning == ["B thought"]
    assert seen_text == ["B reply"]


def test_superseded_tool_gen_started_is_fenced_and_preserves_first_output():
    agent = _make_agent()
    seen_tools: list[str] = []
    agent.tool_gen_callback = seen_tools.append
    agent._first_output_kind = None

    a_claimed = threading.Event()
    b_claimed = threading.Event()

    def _attempt_a() -> None:
        agent._claim_stream_writer()
        a_claimed.set()
        assert b_claimed.wait(timeout=2.0)
        agent._fire_tool_gen_started("stale_tool")

    t = threading.Thread(target=_attempt_a)
    t.start()
    assert a_claimed.wait(timeout=2.0)

    agent._claim_stream_writer()
    b_claimed.set()
    t.join(timeout=2.0)
    assert not t.is_alive()

    assert seen_tools == []
    assert agent._first_output_kind is None
    # Active attempt B fires normally.
    agent._fire_tool_gen_started("active_tool")
    assert seen_tools == ["active_tool"]


def test_superseded_codex_commentary_is_fenced_and_does_not_dedup_active_attempt():
    agent = _make_agent()
    seen_interim: list[str] = []
    agent.interim_assistant_callback = lambda text, **_kw: seen_interim.append(text)
    agent._first_output_kind = None

    a_claimed = threading.Event()
    b_claimed = threading.Event()

    def _attempt_a() -> None:
        agent._claim_stream_writer()
        a_claimed.set()
        assert b_claimed.wait(timeout=2.0)
        agent._fire_streamed_codex_commentary("Checking tests now.")

    t = threading.Thread(target=_attempt_a)
    t.start()
    assert a_claimed.wait(timeout=2.0)

    agent._claim_stream_writer()
    b_claimed.set()
    t.join(timeout=2.0)
    assert not t.is_alive()

    assert seen_interim == []
    assert agent._first_output_kind is None
    # Active attempt B delivering the same commentary text must NOT be suppressed by A.
    agent._fire_streamed_codex_commentary("Checking tests now.")
    assert seen_interim == ["Checking tests now."]
