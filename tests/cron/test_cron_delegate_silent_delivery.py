"""A completed delegate_task summary is delivered when the cron parent reply is empty.

Regression for #167733. Delivery is composed from the parent's final text alone, so an
empty reply drops a child that already finished with a summary and the run is booked as an
empty-response failure. An empty parent is never intentional, so a completed child summary
becomes the delivered text. A real parent reply still wins, and ``[SILENT]`` (plus the
bracketless variants) keeps suppressing delivery: ``_CRON_HINT`` and the cron docs define
the marker as the job owner's deliberate silence. Nothing else is a substitute — a failed,
interrupted or budget-exhausted (``truncated``) child, a dispatched background ack, a blank
summary, and a child summary that is itself a silence marker all leave the tick silent.

The delivery assertion drives the real save/compose/deliver gate (``_save_compose_deliver``)
with only its IO boundaries stubbed, so it pins the gate's own silence predicate rather than
a copy of it.
"""
import json

import pytest

from cron import scheduler
from cron.scheduler import _final_response_from_result

_CHILD = "Nightly total: 42 orders processed."


def _delegate_message(*results) -> dict:
    return {
        "role": "tool",
        "name": "delegate_task",
        "tool_name": "delegate_task",
        "content": json.dumps({"results": list(results)}),
    }


def _dispatch_ack_message() -> dict:
    """A still-running background child: no ``results``, only the dispatch ack."""
    return {
        "role": "tool",
        "name": "delegate_task",
        "tool_name": "delegate_task",
        "content": json.dumps({"status": "dispatched", "mode": "background"}),
    }


def _turn(parent: str, message: dict | None) -> dict:
    return {
        "final_response": parent,
        "completed": True,
        "failed": False,
        "messages": [] if message is None else [message],
    }


def _run_gate(monkeypatch, parent: str, message: dict | None) -> tuple[str, list[str]]:
    """Final response the run would hold, and the texts the real delivery gate sends."""
    sent: list[str] = []
    monkeypatch.setattr(scheduler, "save_job_output", lambda job_id, output: None)
    monkeypatch.setattr(scheduler, "_deliver_result",
                        lambda job, content, **kwargs: sent.append(content))
    final = _final_response_from_result(
        _turn(parent, message), "job1", "nightly-totals", object)
    job = {"id": "job1", "name": "nightly-totals"}
    delivery = scheduler._RunDelivery(job=job, success=True, error=None)
    scheduler._save_compose_deliver(
        delivery, scheduler._FireOwnership(job), final, final,
        adapters=None, loop=None, verbose=False, execution_token=None)
    return final, sent


def test_an_empty_parent_delivers_the_completed_child_summary(monkeypatch):
    final, sent = _run_gate(monkeypatch, "", _delegate_message(
        {"task_index": 0, "status": "completed", "summary": _CHILD}))
    assert final == _CHILD
    assert sent == [_CHILD]


def test_a_silence_marker_is_kept_after_a_completed_child(monkeypatch):
    """``[SILENT]`` is the job owner's deliberate suppression: the child must not speak."""
    message = _delegate_message({"task_index": 0, "status": "completed", "summary": _CHILD})
    final, sent = _run_gate(monkeypatch, "[SILENT]", message)
    assert final == "[SILENT]"
    assert sent == []


def test_a_real_parent_reply_is_not_replaced_by_the_child_summary(monkeypatch):
    message = _delegate_message({"task_index": 0, "status": "completed", "summary": _CHILD})
    final, sent = _run_gate(monkeypatch, "Parent already reported the total.", message)
    assert final == "Parent already reported the total."
    assert sent == ["Parent already reported the total."]


@pytest.mark.parametrize("message", [
    pytest.param(None, id="bare-silent-tick"),
    pytest.param(_delegate_message(
        {"task_index": 0, "status": "failed", "summary": _CHILD, "error": "boom"},
    ), id="failed-child"),
    pytest.param(_delegate_message(
        {"task_index": 0, "status": "interrupted", "summary": _CHILD},
    ), id="interrupted-child"),
    pytest.param(_dispatch_ack_message(), id="dispatched-ack"),
    pytest.param(_delegate_message(
        {"task_index": 0, "status": "completed", "summary": "[SILENT]"},
    ), id="child-summary-is-a-silence-marker"),
    pytest.param(_delegate_message(
        {"task_index": 0, "status": "completed", "summary": "   "},
    ), id="blank-child-summary"),
    pytest.param(_delegate_message(
        {"task_index": 0, "status": "completed", "summary": _CHILD, "truncated": True},
    ), id="budget-exhausted-child"),
    pytest.param({
        "role": "tool",
        "name": "delegate_task",
        "tool_name": "delegate_task",
        "content": "Error: the child process exited before reporting.",
    }, id="non-json-tool-error"),
])
def test_an_empty_parent_stays_silent_without_a_deliverable_child(monkeypatch, message):
    final, sent = _run_gate(monkeypatch, "", message)
    assert final == ""
    assert sent == []
