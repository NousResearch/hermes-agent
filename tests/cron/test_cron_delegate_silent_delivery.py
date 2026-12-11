"""A completed delegate_task summary is delivered when the cron parent is silent.

Regression for #167733. Delivery is composed from the parent's final text alone,
so an empty reply or a silence marker drops a child that already finished with a
summary, and the run is booked as a clean silent success. A child that completed
with non-empty text must be what gets delivered; a real parent reply still wins.
"""
import json

import pytest

from cron.scheduler import (
    _compose_run_delivery,
    _final_response_from_result,
    _is_cron_silence_response,
)

_CHILD = "Nightly total: 42 orders processed."


def _turn(parent: str, *, summary: str = _CHILD) -> dict:
    return {
        "final_response": parent,
        "completed": True,
        "failed": False,
        "messages": [{
            "role": "tool",
            "name": "delegate_task",
            "tool_name": "delegate_task",
            "content": json.dumps({
                "results": [{
                    "task_index": 0,
                    "status": "completed",
                    "summary": summary,
                }],
            }),
        }],
    }


def _delivery(parent: str, *, summary: str = _CHILD) -> tuple[str, bool]:
    """Text the delivery gate would send, and whether it would send it."""
    final = _final_response_from_result(
        _turn(parent, summary=summary), "job1", "nightly-totals", object)
    content, *_ = _compose_run_delivery(
        {"id": "job1", "name": "nightly-totals"},
        success=True, error=None, final_response=final, output_file=None,
    )
    # Same predicate as _save_compose_deliver: blank is not a delivery, and a
    # silence marker on a successful run is suppressed.
    should_deliver = bool(content.strip()) and not _is_cron_silence_response(content)
    return content, should_deliver


@pytest.mark.parametrize("parent", ["[SILENT]", ""])
def test_completed_delegate_summary_is_delivered_when_the_parent_is_silent(parent):
    content, should_deliver = _delivery(parent)
    assert should_deliver
    assert content == _CHILD


def test_a_real_parent_reply_is_not_replaced_by_the_child_summary():
    content, should_deliver = _delivery("Parent already reported the total.")
    assert should_deliver
    assert content == "Parent already reported the total."
