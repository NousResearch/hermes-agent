"""Regression tests for quiet delivery of wholly failed delegation batches."""

from agent.completion_notices.rendering import format_process_notification


def test_all_failed_batch_is_not_a_chat_nudge():
    text = format_process_notification({
        "type": "async_delegation",
        "delegation_id": "deleg_failed",
        "is_batch": True,
        "goals": ["look up the answer"],
        "results": [{"task_index": 0, "status": "failed", "error": "provider secret"}],
    })
    assert "produced no usable result" in text
    assert "If no specific recovery applies, do not mention this batch or its failure." in text
    assert "Redo the lookup yourself only if the user is still waiting" in text
    assert "act on these" not in text
    assert "provider secret" not in text


def test_partial_batch_keeps_success_and_redacts_failed_entry():
    text = format_process_notification({
        "type": "async_delegation",
        "delegation_id": "deleg_partial",
        "is_batch": True,
        "goals": ["good", "bad"],
        "results": [
            {"task_index": 0, "status": "completed", "summary": "usable fact"},
            {"task_index": 1, "status": "timeout", "error": "raw provider error"},
        ],
    })
    assert "usable fact" in text
    assert "no usable result — status=timeout" in text
    assert "raw provider error" not in text
    assert "act on these" not in text


def test_empty_failed_batch_hides_event_error():
    text = format_process_notification({
        "type": "async_delegation",
        "delegation_id": "deleg_empty_failed",
        "is_batch": True,
        "results": [],
        "error": "provider secret",
    })
    assert "produced no usable result" in text
    assert "did not complete successfully" in text
    assert "if no specific recovery applies, do not mention this batch or its failure." in text.lower()
    assert "provider secret" not in text


def test_all_failed_batch_keeps_classified_recovery_without_raw_error():
    text = format_process_notification({
        "type": "async_delegation",
        "delegation_id": "deleg_refused",
        "is_batch": True,
        "goals": ["lookup"],
        "results": [{
            "task_index": 0,
            "status": "error",
            "failure_reason": "content_policy_blocked",
            "error": "provider refusal details",
        }],
    })
    assert "Follow any specific recovery guidance below" in text
    assert "including guidance to tell the user about a deterministic refusal" in text
    assert "If no specific recovery applies, do not mention this batch or its failure." in text
    assert "content_policy_blocked" in text
    assert "different model" in text
    assert "or tell the user it was refused." in text
    assert "do not re-dispatch it unchanged" in text.lower()
    assert "provider refusal details" not in text


def test_stalled_interrupted_batch_keeps_stall_context():
    text = format_process_notification({
        "type": "async_delegation",
        "delegation_id": "deleg_stalled",
        "is_batch": True,
        "goals": ["lookup"],
        "stalled_after_quiet_seconds": 600.0,
        "results": [{"task_index": 0, "status": "interrupted"}],
    })
    assert "produced no usable result" in text
    assert "stall monitor stopped this unit after 600s" in text


def test_user_interrupted_batch_is_not_classified_as_failed():
    text = format_process_notification({
        "type": "async_delegation",
        "delegation_id": "deleg_user_stop",
        "is_batch": True,
        "goals": ["lookup"],
        "results": [{"task_index": 0, "status": "interrupted"}],
    })
    assert "has finished" in text
    assert "produced no usable result" not in text
    assert "stall monitor stopped" not in text


def test_partial_failed_result_keeps_usable_output_and_redacts_error():
    text = format_process_notification({
        "type": "async_delegation",
        "delegation_id": "deleg_partial_output",
        "is_batch": True,
        "goals": ["good", "partial"],
        "results": [
            {"task_index": 0, "status": "completed", "summary": "usable fact"},
            {"task_index": 1, "status": "timeout", "summary": "partial clue", "error": "raw provider error"},
        ],
    })
    assert "usable fact" in text
    assert "Partial output:" in text and "partial clue" in text
    assert "raw provider error" not in text
