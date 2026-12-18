"""A background child held by middleware (spend limit) reaches its parent as held, never as model output."""

from agent.completion_notices.rendering import _format_async_delegation

_NOTICE = "Held by spend-reserve: run limit $1.50 | spent $0.60 | this call ~$1.00."


def _held(index: int = 0, **extra) -> dict:
    return {"task_index": index, "status": "failed", "exit_reason": "held", "held_reason": "task",
            "summary": "", "error": _NOTICE, "api_calls": 0, "duration_seconds": 0.1, **extra}


def test_first_call_hold_says_nothing_ran_in_every_notice():
    done = {"task_index": 0, "status": "completed", "exit_reason": "completed", "summary": "child A done"}
    batch = _format_async_delegation({"delegation_id": "d1", "goals": ["A", "B"], "results": [done, _held(1)]})
    early = _format_async_delegation({"delegation_id": "d1", "goals": ["A", "B"], "task_failure_notice": True,
                                      "results": [_held(1)]})
    single = _format_async_delegation({"delegation_id": "d2", "goal": "B", **_held()})
    for text in (batch, early, single):
        assert "held_reason=task" in text and _NOTICE in text and "no work was done before the hold" in text
        assert "Partial output" not in text and "api_calls=" not in text and "held again" not in text
    assert "child A done" in batch  # the sibling's real result is untouched


def test_hold_after_real_work_keeps_that_work():
    r = _held(summary="Listed the folder: 3 files.", api_calls=1,
              tool_trace=[{"tool": "terminal", "status": "ok"}])
    for text in (_format_async_delegation({"delegation_id": "d4", "goals": ["A"], "results": [r]}),
                 _format_async_delegation({"delegation_id": "d5", "goal": "A", **r})):
        assert "before the hold it made 1 model call(s) and 1 tool call(s)" in text
        assert "Output before the hold:\nListed the folder: 3 files." in text
        assert "no work was done" not in text


def test_unheld_failure_keeps_partial_output():
    failed = {"task_index": 0, "status": "failed", "summary": "half done", "error": "boom"}
    text = _format_async_delegation({"delegation_id": "d3", "goals": ["A"], "results": [failed]})
    assert "Partial output:\nhalf done" in text and "held_reason" not in text
