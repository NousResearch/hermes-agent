"""Regression for #123345: type-less anyOf/oneOf union args were skipped by coercion.

The coercion loop only read ``prop_schema["type"]``; a union without a top-level
``type`` (terminal ``notify: anyOf[boolean, array]``) yielded ``expected=None`` and was
skipped, so a model's stringified ``"true"`` / ``'["DONE"]'`` reached the handler and
was refused every time.
"""

import json

import pytest

import model_tools
import tools.connectors.tool  # registers the real manage_connections schema
import tools.terminal_tool  # registers the real terminal schema
from tools.arg_coercion import coerce_tool_args
from tools.registry import registry


@pytest.mark.parametrize(
    ("notify", "expected"),
    [
        ("true", {"notify_on_complete": True}),
        ("false", {"notify_on_complete": False}),
        ('["ready", "done"]', {"watch_patterns": ["ready", "done"], "notify_on_complete": False}),
    ],
)
def test_stringified_terminal_notify_reaches_handler_as_its_union_type(monkeypatch, notify, expected):
    captured = {}

    def _fake_executor(**kw):
        captured.update(kw)
        return json.dumps({"status": "ok", "pid": 1})

    monkeypatch.setattr("tools.terminal_tool.terminal_tool", _fake_executor)
    result = json.loads(model_tools.handle_function_call(
        "terminal", {"command": "echo hi", "background": True, "notify": notify}, task_id="t",
        skip_pre_tool_call_hook=True,
        skip_tool_request_middleware=True,
        skip_tool_execution_middleware=True,
    ))
    assert "error" not in result
    for key, value in expected.items():
        assert captured.get(key) == value


@pytest.mark.parametrize(
    ("prop", "raw", "out"),
    [
        ({"anyOf": [{"type": "boolean"}, {"type": "array"}]}, "true", True),
        ({"oneOf": [{"$ref": "#/$defs/b"}, {"type": "integer"}]}, "false", False),
        ({"anyOf": [{"type": "integer"}, {"type": "null"}]}, "null", None),
        # A large integer id keeps full precision (no float round-trip).
        ({"anyOf": [{"type": "integer"}, {"type": "null"}]}, "1550136568038035536", 1550136568038035536),
        ({"type": "integer"}, "1550136568038035536", 1550136568038035536),
        # A float that rounded or underflowed onto an integer is never passed on as that integer.
        ({"anyOf": [{"type": "integer"}, {"type": "null"}]}, "9007199254740993e0", 9007199254740993),
        ({"anyOf": [{"type": "integer"}, {"type": "null"}]}, "1e-500", "1e-500"),
        # A string branch makes the string already valid: never reinterpreted.
        ({"anyOf": [{"type": "string"}, {"type": "integer"}]}, "007", "007"),
        # Unresolvable branch: left alone, no crash.
        ({"anyOf": [{"$ref": "#/$defs/missing"}, {"type": "integer"}]}, "5", "5"),
    ],
)
def test_type_less_union_coerces_like_the_equivalent_type_list(monkeypatch, prop, raw, out):
    schema = {"name": "probe", "parameters": {
        "type": "object", "properties": {"p": prop}, "$defs": {"b": {"type": "boolean"}},
    }}
    monkeypatch.setattr(registry, "get_schema", lambda name: schema)
    got = coerce_tool_args("probe", {"p": raw})["p"]
    assert got == out and type(got) is type(out)


@pytest.mark.parametrize("strict", [False, True])
def test_json_string_in_a_string_or_object_union_is_decoded_unless_the_tool_is_strict(monkeypatch, strict):
    target = {"name": "github", "mcp": True, "url": "https://example.test/mcp"}
    encoded = json.dumps(target)
    monkeypatch.setattr(registry.get_entry("manage_connections"), "strict_args", strict)
    for connectors in ([encoded, "slack"], json.dumps([encoded, "slack"])):
        got = coerce_tool_args("manage_connections", {"action": "install", "connectors": connectors})
        assert got["connectors"] == [encoded if strict else target, "slack"]
