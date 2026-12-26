"""A decimal ``multipleOf`` accepts the decimals it describes on every path that validates JSON.

``jsonschema`` divides floats, so a price of 19.99 failed ``multipleOf: 0.01``: a valid tool call was
refused before it ran, and a subagent's or plugin model's valid answer was sent back as wrong.
"""

import json

import pytest

from agent.plugin_llm import _check_schema
from agent.subagents.output_schema import validate_output
from tools.deferral import validate_deferred_call_args
from tools.registry import registry


def _schema(step):
    return {"type": "object", "properties": {"price": {"type": "number", "multipleOf": step}}, "required": ["price"]}


def _tool_call(value, step):
    registry.register(name="mcp_probe_price", toolset="mcp-probe-price", handler=lambda args, **kw: "{}",
                      schema={"name": "mcp_probe_price", "description": "d", "parameters": _schema(step)})
    try:
        return validate_deferred_call_args("mcp_probe_price", {"price": value}) is None
    finally:
        registry.deregister("mcp_probe_price")


def _subagent_answer(value, step):
    return validate_output(json.dumps({"price": value}), _schema(step))[0]


def _plugin_answer(value, step):
    try:
        _check_schema({"price": value}, _schema(step))
    except ValueError:
        return False
    return True


@pytest.mark.parametrize("accepts", [_tool_call, _subagent_answer, _plugin_answer])
def test_decimal_step_is_judged_on_the_written_decimals(accepts):
    for value, step in ((19.99, 0.01), (0.3, 0.1), (-0.7, 0.1), (1e22, 0.01), (4.5, 1.5), (6, 3), (7, 0.5)):
        assert accepts(value, step), (value, step)
    for value, step in ((19.995, 0.01), (0.35, 0.1), (7, 3), (0.1, 1)):
        assert not accepts(value, step), (value, step)
