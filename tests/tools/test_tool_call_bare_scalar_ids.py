"""End-to-end regression: bare JSON numbers/booleans for string-typed tool args.

Models emit long digit IDs (Discord/Telegram snowflakes, org ids) as bare JSON
integers. Through the ``tool_call`` bridge the provider never sees the concrete
schema, so the mistake reaches local jsonschema in
``validate_deferred_call_args`` and the call is rejected before dispatch.

These tests drive the real bridge (``handle_function_call`` -> deferred
validation -> ``coerce_tool_args`` -> handler) and assert what the HANDLER
receives: the exact decimal string, never a float round-trip.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# 19 digits, above 2**53: a float round-trip would corrupt the trailing digits.
SNOWFLAKE = 1234567890123456789
assert SNOWFLAKE > 2**53


def _register(name: str, toolset: str, params: dict, calls: list) -> None:
    from tools.registry import registry

    def _handler(args, task_id=None, **kw):
        calls.append(args)
        return json.dumps({"ok": True})

    registry.register(
        name=name,
        handler=_handler,
        schema={"name": name, "description": f"desc {name}", "parameters": params},
        toolset=toolset,
    )


def _call(name: str, toolset: str, arguments: dict) -> dict:
    import model_tools

    return json.loads(model_tools.handle_function_call(
        function_name="tool_call",
        function_args={"name": name, "arguments": arguments},
        enabled_toolsets=[toolset],
    ))


STRING = {"type": "string"}


@pytest.mark.parametrize(
    ("suffix", "properties", "arguments", "expected"),
    [
        # Top-level snowflake: the reported failure.
        ("top_snowflake", {"channel_id": STRING},
         {"channel_id": SNOWFLAKE}, {"channel_id": str(SNOWFLAKE)}),
        # Booleans use JSON spelling, never Python's "True".
        ("top_bool", {"flag": STRING}, {"flag": True}, {"flag": "true"}),
        # Nullable string still repairs.
        ("nullable", {"channel_id": {"type": ["string", "null"]}},
         {"channel_id": SNOWFLAKE}, {"channel_id": str(SNOWFLAKE)}),
        # Snowflakes inside an array of strings.
        ("array_items", {"ids": {"type": "array", "items": STRING}},
         {"ids": [SNOWFLAKE, 42]}, {"ids": [str(SNOWFLAKE), "42"]}),
        # A bare snowflake where an array of strings is expected: wrap, then repair.
        ("array_wrap", {"ids": {"type": "array", "items": STRING}},
         {"ids": SNOWFLAKE}, {"ids": [str(SNOWFLAKE)]}),
        # Snowflake nested in an object.
        ("nested_object",
         {"target": {"type": "object", "properties": {"channel_id": STRING}}},
         {"target": {"channel_id": SNOWFLAKE}},
         {"target": {"channel_id": str(SNOWFLAKE)}}),
    ],
)
def test_bare_scalar_for_string_schema_dispatches_exact_string(
    suffix, properties, arguments, expected,
):
    calls: list = []
    name = f"mcp_probe_bare_scalar_{suffix}"
    toolset = f"mcp-probe-bare-scalar-{suffix.replace('_', '-')}"
    _register(name, toolset, {
        "type": "object", "properties": properties, "required": list(properties),
    }, calls)

    result = _call(name, toolset, arguments)

    assert result.get("ok") is True, result
    assert calls == [expected]


@pytest.mark.parametrize(
    ("suffix", "schema", "value"),
    [
        # Union already accepts the native kind: the validator stays authoritative.
        ("union_int", {"anyOf": [STRING, {"type": "integer"}]}, SNOWFLAKE),
        ("array_union_int", {"type": "array", "items": {"anyOf": [STRING, {"type": "integer"}]}},
         [SNOWFLAKE]),
        # Non-string schemas are untouched.
        ("integer", {"type": "integer"}, SNOWFLAKE),
        ("boolean", {"type": "boolean"}, False),
    ],
)
def test_native_kind_accepted_by_schema_is_untouched(suffix, schema, value):
    calls: list = []
    name = f"mcp_probe_bare_scalar_keep_{suffix}"
    toolset = f"mcp-probe-bare-scalar-keep-{suffix.replace('_', '-')}"
    _register(name, toolset, {
        "type": "object", "properties": {"x": schema}, "required": ["x"],
    }, calls)

    result = _call(name, toolset, {"x": value})

    assert result.get("ok") is True, result
    assert calls == [{"x": value}]
    assert type(calls[0]["x"]) is type(value)


def test_missing_required_still_reported_before_coercion():
    calls: list = []
    name = "mcp_probe_bare_scalar_missing"
    toolset = "mcp-probe-bare-scalar-missing"
    _register(name, toolset, {
        "type": "object", "properties": {"channel_id": STRING}, "required": ["channel_id"],
    }, calls)

    result = _call(name, toolset, {})

    assert "missing required argument" in json.dumps(result)
    assert calls == []
