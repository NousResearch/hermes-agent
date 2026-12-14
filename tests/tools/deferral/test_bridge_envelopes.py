import json

import pytest

from tools import deferral


@pytest.mark.parametrize("wrapper", ["input", "args", "arguments", "parameters"])
def test_wrapped_calls_preserve_tool_arguments(wrapper):
    entry = {"name": "todo_list", "arguments": {"input": {"n": 2}}}
    assert deferral.normalize_tool_call_entries({wrapper: {"calls": [entry]}}) == ([entry], None)
    assert deferral.normalize_tool_call_entries({wrapper: entry}) == ([entry], None)


@pytest.mark.parametrize("wrapper", ["input", "args", "arguments", "parameters"])
def test_wrapped_describe_returns_schema(wrapper, monkeypatch):
    schema = {"name": "example", "description": "Example tool", "parameters": {"type": "object"}}
    definitions = [{"type": "function", "function": schema}]
    monkeypatch.setattr(deferral, "_deferrable_in", lambda defs: defs)
    monkeypatch.setattr(deferral, "load_config_readonly", lambda: deferral.ToolSearchConfig.from_raw({}))
    result = deferral.dispatch_tool_describe({wrapper: {"names": ["example"]}}, current_tool_defs=definitions)
    assert json.loads(result)["tools"]["example"]["parameters"] == schema["parameters"]


@pytest.mark.parametrize(
    "args",
    [
        {"input": {"args": {"calls": [{"name": "todo_list"}]}}},
        {"args": {"name": "x"}, "input": {"name": "y"}},
        {"input": "not an object"},
        {"input": {"name": "tool_call"}},
        {"input": {"calls": [{"name": "todo_list", "arguments": 1}]}},
        {"unknown": {"name": "todo_list"}},
        {"calls": [], "input": {"name": "todo_list"}},
    ],
)
def test_invalid_bridge_request(args):
    entries, error = deferral.normalize_tool_call_entries(args)
    assert not entries and error


def test_direct_call_keeps_priority():
    args = {"name": "direct", "arguments": {"name": "nested"}}
    assert deferral.normalize_tool_call_entries(args) == ([args], None)


def test_describe_keeps_limit(monkeypatch):
    monkeypatch.setattr(deferral, "load_config_readonly", lambda: deferral.ToolSearchConfig.from_raw({}))
    names = [f"example_{i}" for i in range(deferral._MAX_DESCRIBE_NAMES_PER_CALL + 1)]
    result = deferral.dispatch_tool_describe({"input": {"names": names}}, current_tool_defs=[])
    assert "too many names" in json.loads(result)["error"]
