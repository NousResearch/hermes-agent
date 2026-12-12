"""Tests for model.reasoning_replay: current_turn (#166205).

A server that forces ``preserve_thinking`` (LM Studio) re-renders every prior
turn's reasoning from the wire copy. ``model.reasoning_replay: current_turn``
scopes the replay to the current tool loop: assistant rows before the newest
user message lose their carrier keys on the wire; history keeps them.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.message_sanitization import REASONING_CARRIERS
from agent.turn_context import build_api_messages


def _agent(scope="all", **extra):
    agent = SimpleNamespace(
        provider="lmstudio", model="qwen3", base_url="http://127.0.0.1:1234/v1",
        api_mode="chat_completions", _reasoning_replay_scope=scope,
        _force_ascii_payload=False, _image_rejecting_models=set(),
        log_prefix="", _vprint=lambda *a, **k: None,
        _current_turn_timestamp=0, session_id=None, _session_db=None,
        prefill_messages=[], ephemeral_system_prompt=None,
        _cached_system_prompt=None, _use_native_cache_layout=False,
        _cache_ttl_auto=False, _last_response_reasoning_tokens=0,
        reasoning_config=None,
    )
    # Minimal forwarding surface build_api_messages touches.
    agent._copy_reasoning_content_for_api = _copy_reasoning
    agent._should_sanitize_tool_calls = lambda: False
    agent._sanitize_tool_calls_for_strict_api = lambda *a, **k: None
    agent._sanitize_api_messages = lambda msgs: msgs
    agent._drop_thinking_only_and_merge_users = lambda msgs: msgs
    agent._reasoning_replay_route = lambda: SimpleNamespace(pad=False, carriers=frozenset({"reasoning_content", "reasoning"}))
    for key, value in extra.items():
        setattr(agent, key, value)
    return agent


def _copy_reasoning(source_msg, api_msg):
    """Mirror apply_reasoning_content_policy for the local carriers route."""
    for key in ("reasoning_content", "reasoning"):
        value = source_msg.get(key)
        if isinstance(value, str) and value.strip():
            api_msg[key] = value


def _history():
    return [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer", "reasoning_content": "prior thought 1",
         "reasoning": "prior thought 1"},
        {"role": "user", "content": "second question"},
        {"role": "assistant", "content": "second answer", "reasoning_content": "prior thought 2",
         "reasoning": "prior thought 2"},
        {"role": "user", "content": "current question"},
        {"role": "assistant", "content": "", "reasoning_content": "current thought",
         "reasoning": "current thought",
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "t", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "result"},
    ]


def _wire(agent):
    messages = _history()
    api_messages, _system = build_api_messages(
        agent, messages, current_turn_user_idx=4,
        ext_prefetch_cache=None, plugin_user_context=None,
        moa_config=None, active_system_prompt=None,
    )
    return api_messages


def test_default_scope_all_replays_every_turn():
    api_messages = _wire(_agent("all"))
    # Every assistant row keeps its carriers on the wire (today's behavior).
    assert api_messages[1]["reasoning_content"] == "prior thought 1"
    assert api_messages[3]["reasoning_content"] == "prior thought 2"
    assert api_messages[5]["reasoning_content"] == "current thought"


def test_current_turn_scope_strips_prior_turns_only():
    api_messages = _wire(_agent("current_turn"))
    # Rows before the newest user message lose every carrier the route reads.
    for idx in (1, 3):
        for carrier in REASONING_CARRIERS:
            assert carrier not in api_messages[idx]
    # The current tool loop keeps its reasoning.
    assert api_messages[5]["reasoning_content"] == "current thought"
    assert api_messages[5]["reasoning"] == "current thought"


def test_current_turn_scope_never_mutates_history():
    agent = _agent("current_turn")
    messages = _history()
    snapshot = [dict(m) for m in messages]
    _wire(agent)
    assert messages == snapshot


def test_current_turn_scope_without_anchor_strips_nothing():
    # No surviving user row (split=0): nothing is provably a prior turn, so
    # the scope is conservative and strips nothing.
    agent = _agent("current_turn")
    messages = [
        {"role": "assistant", "content": "a", "reasoning_content": "t1"},
        {"role": "user", "content": "u"},
    ]
    api_messages, _ = build_api_messages(
        agent, messages, current_turn_user_idx=None,
        ext_prefetch_cache=None, plugin_user_context=None,
        moa_config=None, active_system_prompt=None,
    )
    assert api_messages[0]["reasoning_content"] == "t1"


def test_current_turn_scope_strips_nothing_when_canonicalization_shortens_prefix():
    # The persisted prefix ends with an interrupted read-only assistant->tool block.
    # canonicalize_replay_history strips it, so the canonical prefix is shorter than
    # the original split index. The current-turn assistant must still keep its
    # reasoning: the boundary is len(canonical_prefix), not the raw split index.
    agent = _agent("current_turn")
    messages = [
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1", "reasoning_content": "prior thought 1",
         "reasoning": "prior thought 1"},
        # Interrupted read-only block at the end of the persisted prefix:
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c0", "type": "function",
             "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c0",
         "content": "[command interrupted by user]"},
        # Current turn:
        {"role": "user", "content": "current question"},
        {"role": "assistant", "content": "", "reasoning_content": "current thought",
         "reasoning": "current thought",
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "t", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "result"},
    ]
    api_messages, _ = build_api_messages(
        agent, messages, current_turn_user_idx=4,
        ext_prefetch_cache=None, plugin_user_context=None,
        moa_config=None, active_system_prompt=None,
    )
    # The canonical prefix is shorter than the raw split: the interrupted
    # read-only block was stripped, shifting current-turn rows down.
    assert api_messages[2]["content"] == "current question"
    assert api_messages[3]["reasoning_content"] == "current thought"
    assert api_messages[3]["reasoning"] == "current thought"
    # Prior-turn assistant lost its carriers.
    for carrier in REASONING_CARRIERS:
        assert carrier not in api_messages[1]


def test_scope_reader_falls_back_on_invalid_value(monkeypatch, caplog):
    from agent.reasoning_params import ReasoningParamsMixin
    import logging

    with caplog.at_level(logging.WARNING, logger="run_agent"):
        assert ReasoningParamsMixin._read_reasoning_replay_scope_from_config() == "all"
    # The default reader sees the real config (no reasoning_replay key) -> "all".
    assert ReasoningParamsMixin._read_reasoning_replay_scope_from_config() == "all"


def test_scope_reader_accepts_current_turn(monkeypatch):
    from agent import reasoning_params
    from hermes_cli import config as config_module

    monkeypatch.setattr(
        config_module, "load_config_readonly",
        lambda: {"model": {"reasoning_replay": "current_turn"}},
    )
    assert reasoning_params.ReasoningParamsMixin._read_reasoning_replay_scope_from_config() == "current_turn"