"""The request's tool copies: cheaper than a deepcopy, and still not the agent's own schemas."""
import copy
from types import SimpleNamespace

import pytest

from agent import conversation_loop, prompt_caching
from agent.frozen_value import copy_value
from agent.message_sanitization import sanitize_outbound_kwargs
from agent.prompt_cache_lifecycle.warmer import PromptCacheWarmer
from agent.prompt_caching import build_prompt_cache_plan
from tests.agent.test_frozen_value import VALUES, transcript


def _tools():
    return [{"type": "function", "function": {"name": f"t{i}", "description": "caf\u00e9", "parameters": {
        "type": "object", "properties": {"p": {"type": "string", "enum": ["a", None, 1, 1.5, True]}}}}} for i in range(3)]


def _containers(value):
    if isinstance(value, (dict, list)):
        yield id(value)
        for item in value.values() if isinstance(value, dict) else value:
            yield from _containers(item)


def test_copy_value_equals_deepcopy_and_shares_no_container():
    class Schema(dict):
        pass

    for value in [*VALUES, _tools(), transcript(), {"t": ({"a": [1]},)}, Schema(a=[1]), [Schema(a=[1])]]:
        copied = copy_value(value)
        assert repr(copied) == repr(copy.deepcopy(value)) and type(copied) is type(value)
        assert not set(_containers(value)) & set(_containers(copied))
    inner = ({"a": 1},)
    assert copy_value([inner])[0][0] is not inner[0]  # a mutable value inside a tuple is copied too


@pytest.mark.parametrize("native", [True, False])
def test_planning_and_sanitizing_a_request_leaves_the_agents_tools_alone(native):
    tools, messages = _tools(), transcript(2)
    tools_before, messages_before = copy.deepcopy(tools), copy.deepcopy(messages)
    plan = build_prompt_cache_plan(messages, tools, native_anthropic=native, direct_native_tool_cache=native)
    assert ("cache_control" in plan.tools[-1]) is native
    request = {"tools": plan.tools, "messages": plan.messages}
    sanitize_outbound_kwargs(SimpleNamespace(_force_ascii_payload=True, tools=tools), request)
    assert plan.tools[0]["function"]["description"] == "caf"
    assert tools == tools_before and messages == messages_before


def _agent(**over):
    base = dict(tools=_tools(), provider="anthropic", model="claude-opus-4-6", base_url="https://api.anthropic.com",
                _use_prompt_caching=True, _use_native_cache_layout=True, _cache_ttl="5m", _cached_system_prompt="s" * 50,
                _cached_system_prompt_static="s" * 20, _direct_native_anthropic_tool_cache_capability=lambda: True)
    return SimpleNamespace(**{**base, **over})


@pytest.mark.parametrize("caching", [True, False])
def test_redecoration_copies_the_tools_once(monkeypatch, caching):
    copies, real = [], prompt_caching.strip_anthropic_tool_cache_control
    for module in (prompt_caching, conversation_loop):
        monkeypatch.setattr(module, "strip_anthropic_tool_cache_control", lambda tools: copies.append(1) or real(tools))
    monkeypatch.setattr(conversation_loop, "_ensure_cached_system_prompt_static", lambda *_a, **_k: None)
    agent = _agent(_use_prompt_caching=caching)
    decorated = build_prompt_cache_plan(transcript(2), agent.tools, native_anthropic=True, direct_native_tool_cache=True)
    copies.clear()
    _messages, _prepared, tools = conversation_loop._redecorate_prompt_cache_for_provider(
        agent, decorated.messages, tools_for_api=decorated.tools)
    assert copies == [1]
    assert tools == (decorated.tools if caching else agent.tools)
    assert not set(_containers(tools)) & (set(_containers(decorated.tools)) | set(_containers(agent.tools)))


def test_a_keep_alive_replays_what_was_sent_whatever_the_loop_edits_later():
    sent = {"model": "m", "stream": True, "tools": _tools(), "messages": transcript(2), "extra_body": {"a": [1]}}
    expected = {k: copy.deepcopy(v) for k, v in sent.items() if k != "stream"}
    replay = PromptCacheWarmer._replay_kwargs(sent)
    sent["messages"][1]["content"][0]["text"] = "edited"
    sent["tools"][0]["function"]["parameters"]["properties"].clear()
    sent["extra_body"]["a"].append(2)
    assert replay == expected
