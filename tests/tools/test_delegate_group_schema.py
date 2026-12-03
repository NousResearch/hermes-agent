"""Grouping is advertised only when the delivery policy consumes it."""

import json
from dataclasses import fields

from tools.delegate_task_tool import DELEGATE_TASK_SCHEMA, _strip_model_hidden_task_fields
from agent.subagents.batch import _Batch, _units_of
from tools.delegate_tool_tasks import _normalize_task_list
from tools.registry import registry


def test_group_schema_tracks_delivery_policy_without_mutating_previous_definitions(monkeypatch):
    from agent.subagents import config as delegate_tool_config

    original = json.dumps(DELEGATE_TASK_SCHEMA)
    snapshots = []
    for config in ({}, {"independent_completions": True}, {"independent_completions": False}):
        monkeypatch.setattr(delegate_tool_config, "_load_config", lambda: config)
        definition = registry.get_definitions({"delegate_task"})[0]
        enabled = config.get("independent_completions", False)
        task = definition["function"]["parameters"]["properties"]["tasks"]["items"]
        assert ("group" in task["properties"]) == enabled
        # Advertised as a per-task requirement, so the delivery choice is explicit in every call.
        assert task["required"] == (["goal", "group"] if enabled else ["goal"])
        assert ("group" in definition["function"]["description"]) == enabled
        assert json.dumps(registry.get_definitions({"delegate_task"})[0]) == json.dumps(definition)
        for previous, serialized in snapshots:
            assert json.dumps(previous) == serialized
        snapshots.append((definition, json.dumps(definition)))
    assert json.dumps(DELEGATE_TASK_SCHEMA) == original


def test_joined_variant_asks_for_no_delivery_group(monkeypatch):
    # One-shot and inline-gateway sessions join every task in the call, so a group would change nothing there.
    from agent.subagents import config as delegate_tool_config
    from tools.delegate_task_tool import oneshot_delegate_function

    monkeypatch.setattr(delegate_tool_config, "_load_config", lambda: {"independent_completions": True})
    joined = oneshot_delegate_function(registry.get_definitions({"delegate_task"})[0]["function"])
    task = joined["parameters"]["properties"]["tasks"]["items"]
    assert "group" not in task["properties"] and task["required"] == ["goal"]
    assert "group" not in joined["description"]


def test_tasks_schema_states_the_limit_the_handler_enforces(monkeypatch):
    from agent.subagents import config as delegate_tool_config

    monkeypatch.setattr(delegate_tool_config, "_load_config", lambda: {"max_concurrent_children": 4})
    tasks_schema = registry.get_definitions({"delegate_task"})[0]["function"]["parameters"]["properties"]["tasks"]
    assert tasks_schema.get("maxItems") == 4

    five = [{"goal": f"Review module {n}"} for n in range(5)]
    normalized, error = _normalize_task_list(
        None, None, five, None, "leaf", delegate_tool_config._get_max_concurrent_children())
    assert normalized is None and "max_concurrent_children is 4" in (error or "")


def test_legacy_group_replay_remains_accepted_and_delivery_policy_controls_units(monkeypatch):
    from agent.subagents import config as delegate_tool_config

    tasks = [{"goal": "Review first module", "group": "join"}, {"goal": "Review second module", "group": "join"}, {"goal": "Review third module"}]
    assert _strip_model_hidden_task_fields(tasks) is tasks
    normalized, error = _normalize_task_list(None, None, tasks, None, "leaf", 3)
    assert error is None and normalized == tasks
    batch = _Batch(**{field.name: None for field in fields(_Batch)})
    batch.children = [(i, task, None) for i, task in enumerate(tasks)]
    for enabled in (False, True):
        monkeypatch.setattr(delegate_tool_config, "_load_config", lambda: {"independent_completions": enabled})
        units = _units_of(batch)
        if enabled:
            assert [[i for i, _, _ in unit.children] for unit in units] == [[0, 1], [2]]
            assert [unit.group for unit in units] == ["join", None]
        else:
            assert units == [batch]
