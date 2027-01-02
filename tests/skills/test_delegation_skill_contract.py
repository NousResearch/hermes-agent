"""Regression for #156425: spike comparison examples match the public delegation schema."""

import ast
import re
from pathlib import Path

import pytest

from agent.subagents import config as delegate_tool_config
from tools.delegate_task_tool import oneshot_delegate_function
from tools.registry import registry

SKILL = Path(__file__).resolve().parents[2] / "skills/software-development/spike/SKILL.md"


def _check_schema(value, schema):
    types = {"object": dict, "array": list, "string": str, "boolean": bool, "integer": int}
    assert type(value) is types[schema["type"]]
    if isinstance(value, dict):
        properties = schema["properties"]
        assert set(schema.get("required", [])) <= value.keys() <= properties.keys()
        for key, item in value.items():
            _check_schema(item, properties[key])
    elif isinstance(value, list):
        for item in value:
            _check_schema(item, schema["items"])


@pytest.mark.parametrize(
    "independent,joined",
    [(False, False), (True, False), (True, True)],
    ids=["default", "background", "joined"],
)
def test_spike_examples_match_delivery_schema(monkeypatch, independent, joined):
    monkeypatch.setattr(
        delegate_tool_config, "_load_config", lambda: {"independent_completions": independent}
    )
    definition = registry.get_definitions({"delegate_task"})[0]["function"]
    if joined:
        definition = oneshot_delegate_function(definition)
    schema = definition["parameters"]
    task_schema = schema["properties"]["tasks"]["items"]
    background = independent and not joined
    assert ("group" in task_schema["properties"]) == background
    assert ("group" in task_schema.get("required", [])) == background

    document = SKILL.read_text(encoding="utf-8")
    examples = re.findall(r"^```python\n(.*?)^```", document, re.MULTILINE | re.DOTALL)
    matched = []
    for example in examples:
        if "delegate_task(" not in example:
            continue
        for node in ast.walk(ast.parse(example)):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                continue
            if node.func.id != "delegate_task":
                continue
            assert not node.args
            payload = {arg.arg: ast.literal_eval(arg.value) for arg in node.keywords}
            tasks = payload["tasks"]
            if any("group" in task for task in tasks) != background:
                continue
            _check_schema(payload, schema)
            assert sorted(re.findall(r"\b002[ab]\b", task["goal"]) for task in tasks) == [
                ["002a"],
                ["002b"],
            ]
            if background:
                assert tasks[0]["group"].strip()
                assert tasks[0]["group"] == tasks[1]["group"]
            matched.append(tasks)
    assert len(matched) == 1, "Expected exactly one comparison example for this delivery mode"
