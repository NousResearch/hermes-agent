"""Regression tests for #168367: background subagents returning NO_REPLY
settle as silent_skip instead of echoing NO_REPLY and waking the parent."""

from __future__ import annotations

from types import SimpleNamespace

from agent.completion_notices.rendering import _format_batch_delegation
from agent.subagents.child_run import _build_result_entry, _SchemaOutcome


def _fake_child():
    return SimpleNamespace(
        model="gpt-4o-mini",
        session_estimated_cost_usd=0.0,
        session_cost_status=None,
        session_prompt_tokens=10,
        session_completion_tokens=2,
        _tool_call_counts={},
    )


def test_build_result_entry_classifies_no_reply_as_silent_skip():
    entry = _build_result_entry(
        _fake_child(),
        {"final_response": "NO_REPLY", "completed": True, "api_calls": 1, "messages": []},
        task_index=0,
        duration=1.2,
        schema=_SchemaOutcome(schema=None, valid=True, errors=None, retries=0),
    )
    assert entry["status"] == "silent_skip"
    assert entry["exit_reason"] == "silent_skip"
    assert entry["summary"] == ""


def test_build_result_entry_keeps_prose_mentioning_no_reply_visible():
    entry = _build_result_entry(
        _fake_child(),
        {"final_response": "Alert check finished: do not send NO_REPLY, disk is 95% full.", "completed": True, "api_calls": 1, "messages": []},
        task_index=0,
        duration=1.5,
        schema=_SchemaOutcome(schema=None, valid=True, errors=None, retries=0),
    )
    assert entry["status"] == "completed"
    assert "95% full" in entry["summary"]


def test_all_silent_skip_batch_renders_empty_notice():
    evt = {
        "goals": ["check alerts"],
        "results": [
            {"task_index": 0, "status": "silent_skip", "summary": "", "exit_reason": "silent_skip", "duration_seconds": 1.0}
        ],
    }
    assert _format_batch_delegation(evt, "deleg_01", 1700000000.0) == ""


def test_mixed_batch_renders_visible_task_and_marks_silent_skip_cleanly():
    evt = {
        "goals": ["check alerts", "summarize logs"],
        "results": [
            {"task_index": 0, "status": "silent_skip", "summary": "", "exit_reason": "silent_skip", "duration_seconds": 1.0},
            {"task_index": 1, "status": "completed", "summary": "Found 2 warnings.", "exit_reason": "completed", "duration_seconds": 2.0},
        ],
    }
    rendered = _format_batch_delegation(evt, "deleg_02", 1700000000.0)
    assert "Found 2 warnings." in rendered
    assert "silent_skip" in rendered
    assert "nothing to announce" in rendered
    assert "NO_REPLY" not in rendered
