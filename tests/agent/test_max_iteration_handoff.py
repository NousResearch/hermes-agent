"""Shared classification of a non-failed iteration-cap turn (#102213).

Cron delivery and the TUI ``/goal`` judge gate must agree on what a resumable
``max_iterations_reached`` handoff is, so both read one predicate instead of
parsing the exit reason independently.
"""

import pytest

from agent.turn_failure_copy import is_max_iteration_handoff
from cron.scheduler import (
    _apply_agent_failure_marker,
    _cron_incomplete_handoff,
    _final_response_from_result,
)

_HANDOFF = {
    "final_response": "checkpoint: two of three steps done",
    "completed": False,
    "failed": False,
    "interrupted": False,
    "turn_exit_reason": "max_iterations_reached(3/3)",
}


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        ({}, True),
        ({"failed": True}, False),
        ({"interrupted": True}, False),
        ({"completed": True}, False),
        ({"turn_exit_reason": "budget_exhausted"}, False),
        ({"turn_exit_reason": "error_near_max_iterations(3/3)"}, False),
        ({"final_response": "   "}, False),
    ],
)
def test_only_a_non_failed_capped_turn_with_a_summary_is_a_handoff(override, expected):
    assert is_max_iteration_handoff({**_HANDOFF, **override}) is expected


def test_cron_marks_the_handoff_incomplete_while_preserving_the_summary():
    reply = _final_response_from_result(dict(_HANDOFF), "j", "job", object)
    assert reply.startswith("[CRON_INCOMPLETE]\n")
    reason, report = _cron_incomplete_handoff(reply)
    assert "iteration limit (max_iterations_reached(3/3))" in reason
    assert report == _HANDOFF["final_response"]
    success, error, agent_declared = _apply_agent_failure_marker(
        {"id": "j", "name": "job"}, True, None, reply
    )
    assert success is False
    assert agent_declared is True
    assert error == reason
    assert _HANDOFF["final_response"] not in error


def test_completed_turn_on_the_last_allowed_iteration_stays_successful():
    completed = {
        **_HANDOFF,
        "completed": True,
        "turn_exit_reason": "max_iterations_reached(3/3)",
    }
    reply = _final_response_from_result(completed, "j", "job", object)
    assert reply == _HANDOFF["final_response"]
    assert _apply_agent_failure_marker({"id": "j", "name": "job"}, True, None, reply) == (
        True, None, False
    )


def test_cron_delivers_exactly_the_handoffs_the_predicate_accepts():
    with pytest.raises(RuntimeError):
        _final_response_from_result({**_HANDOFF, "failed": True}, "j", "job", object)
