"""The async completion header names the model the children actually run on."""

from dataclasses import fields
from types import SimpleNamespace

from agent.subagents import background as async_delegation
from agent.subagents.batch import _Batch, _dispatch_unit


def _unit(configured_model):
    batch = _Batch(**{field.name: None for field in fields(_Batch)})
    task = {"goal": "probe"}
    batch.task_list, batch.live_writers, batch.top_role = [task], [], "leaf"
    batch.children = [(0, task, SimpleNamespace(model="inherited/model"))]
    batch.creds = {"model": configured_model}
    return batch


def test_completion_model_falls_back_to_inherited_child_model(monkeypatch):
    seen = []
    monkeypatch.setattr(async_delegation, "dispatch_async_delegation_batch", lambda **kw: seen.append(kw["model"]))
    _dispatch_unit(_unit(None), None, None, {})  # delegation.model blank: children inherit the parent's model
    _dispatch_unit(_unit("configured/model"), None, None, {})
    assert seen == ["inherited/model", "configured/model"]


def test_completion_model_names_every_model_in_a_mixed_unit(monkeypatch):
    # Profile-routed fan-out: children run on different models; naming only the first mislabels the rest.
    seen = []
    monkeypatch.setattr(async_delegation, "dispatch_async_delegation_batch", lambda **kw: seen.append(kw["model"]))
    unit = _unit(None)
    task = {"goal": "probe"}
    unit.task_list = [task] * 3
    unit.children = [(0, task, SimpleNamespace(model="fast/model")), (1, task, SimpleNamespace(model="big/model")),
                     (2, task, SimpleNamespace(model="fast/model"))]
    _dispatch_unit(unit, None, None, {})
    assert seen == ["fast/model, big/model"]
