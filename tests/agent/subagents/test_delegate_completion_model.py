"""Async delegation labels follow each child from dispatch through completion."""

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


def test_dispatch_uses_a_shared_model_only_when_children_agree(monkeypatch):
    seen = []
    monkeypatch.setattr(async_delegation, "dispatch_async_delegation_batch", lambda **kw: seen.append(kw["model"]))
    _dispatch_unit(_unit(None), None, None, {})  # delegation.model blank: children inherit the parent's model
    _dispatch_unit(_unit("configured/model"), None, None, {})
    mixed = _unit(None)
    mixed.children.append((1, {"goal": "other"}, SimpleNamespace(model="other/model")))
    mixed.task_list.append({"goal": "other"})
    _dispatch_unit(mixed, None, None, {})
    assert seen == ["inherited/model", "inherited/model", None]


def test_batch_notice_names_each_finished_child_model_after_fallback():
    from agent.completion_notices.rendering import format_process_notification

    record = {"delegation_id": "batch", "is_batch": True, "model": "dispatch-model", "goals": ["Review", "Check"]}
    results = [{"task_index": i, "status": "completed", "model": model, "summary": "Done"}
               for i, model in enumerate(["review-model", "fallback-model"])]
    event, _, _ = async_delegation.completion_event(record, {"results": results}, "completed")
    assert event["model"] is None
    notice = format_process_notification(event)
    assert "dispatch-model" not in notice
    review, check = notice.split("TASK 2/2")
    assert "review-model" in review.split("TASK 1/2")[1]
    assert "fallback-model" in check

    # A single child that fell back keeps the compact batch header. Older stored
    # events can still carry the dispatch label alongside the finished result.
    single = {**event, "results": results[1:], "model": "dispatch-model"}
    single_notice = format_process_notification(single)
    assert "Model: fallback-model" in single_notice and "dispatch-model" not in single_notice
