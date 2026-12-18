"""A background child held by middleware (spend limit) reaches its parent as held, never as partial work."""

from agent.completion_notices.rendering import _format_async_delegation

_NOTICE = "Held by spend-reserve: run limit $1.50 | spent $0.60 | this call ~$1.00."


def _held(index: int = 0) -> dict:
    return {"task_index": index, "status": "failed", "exit_reason": "held", "held_reason": "task",
            "summary": _NOTICE, "error": _NOTICE, "api_calls": 1, "duration_seconds": 0.1}


def test_batch_and_early_notice_name_the_hold_and_drop_partial_output():
    done = {"task_index": 0, "status": "completed", "exit_reason": "completed", "summary": "child A done"}
    batch = _format_async_delegation({"delegation_id": "d1", "goals": ["A", "B"], "results": [done, _held(1)]})
    early = _format_async_delegation({"delegation_id": "d1", "goals": ["A", "B"], "task_failure_notice": True,
                                      "results": [_held(1)]})
    single = _format_async_delegation({"delegation_id": "d2", "goal": "B", **_held()})
    for text in (batch, early, single):
        assert "held_reason=task" in text and _NOTICE in text
        assert "Partial output" not in text
    assert "child A done" in batch  # the sibling's real result is untouched


def test_unheld_failure_keeps_partial_output():
    failed = {"task_index": 0, "status": "failed", "summary": "half done", "error": "boom"}
    text = _format_async_delegation({"delegation_id": "d3", "goals": ["A"], "results": [failed]})
    assert "Partial output:\nhalf done" in text and "held_reason" not in text
