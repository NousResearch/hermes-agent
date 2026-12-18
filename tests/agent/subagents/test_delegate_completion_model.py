"""The async completion header names the model the children actually run on."""

from dataclasses import fields
from types import SimpleNamespace

from agent.subagents.batch import _Batch, _unit_fields


def _unit(configured_model):
    batch = _Batch(**{field.name: None for field in fields(_Batch)})
    task = {"goal": "probe"}
    batch.task_list, batch.live_writers, batch.top_role = [task], [], "leaf"
    batch.children = [(0, task, SimpleNamespace(model="inherited/model"))]
    batch.creds = {"model": configured_model}
    return batch


def test_completion_model_falls_back_to_inherited_child_model():
    # delegation.model blank: children inherit the parent's model
    assert _unit_fields(_unit(None), None)["model"] == "inherited/model"
    assert _unit_fields(_unit("configured/model"), None)["model"] == "configured/model"
