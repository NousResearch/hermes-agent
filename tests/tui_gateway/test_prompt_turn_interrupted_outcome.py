"""TUI ``message.complete`` must carry a reasoned stop line, never the wait sentinel."""

from tui_gateway import server as srv

SENTINEL = "Operation interrupted: waiting for model response (1.2s elapsed)."
SYSTEM_LINE = "Operation interrupted: system stop (gateway shutdown)."
UNKNOWN_LINE = "Operation interrupted: the turn stopped before a reason was recorded."


def _system_result(**overrides):
    return {
        "interrupted": True,
        "final_response": SENTINEL,
        "error": SENTINEL,
        "turn_exit_reason": "interrupted_by_system(gateway_shutdown)",
        "tool_interrupt_reason": "gateway shutdown",
        **overrides,
    }


def test_turn_outcome_replaces_waiting_sentinel_with_system_reason():
    raw, status, _ = srv._turn_outcome(_system_result())
    assert raw == SYSTEM_LINE
    assert status == "interrupted"
    assert "waiting for model response" not in raw


def test_turn_outcome_replaces_sentinel_error_when_final_empty():
    raw, status, _ = srv._turn_outcome(_system_result(final_response=""))
    assert raw == SYSTEM_LINE
    assert status == "interrupted"


def test_turn_outcome_replaces_stale_site_copy_with_system_cause():
    stale = "Operation interrupted: retrying API call after error (retry 1/3)."
    raw, status, _ = srv._turn_outcome(
        _system_result(final_response=stale, error=stale)
    )
    assert raw == SYSTEM_LINE
    assert status == "interrupted"
    assert "retrying API call" not in raw


def test_system_stop_keeps_the_partial_text_and_warns_with_its_cause():
    partial = "Here is the partial answer."
    result = _system_result(final_response=partial, error=None)
    raw, status, _ = srv._turn_outcome(result)
    assert (raw, status) == (partial, "interrupted")

    payload = {"text": raw}
    assert srv._apply_complete_status_fields(payload, raw, status, None, True, None, result) == partial
    assert payload == {"text": partial, "warning": SYSTEM_LINE}
    # A warning the turn already carries is kept above it.
    payload = {"text": raw, "warning": "History changed."}
    srv._apply_complete_status_fields(payload, raw, status, None, True, None, result)
    assert payload["warning"] == f"History changed.\n{SYSTEM_LINE}"


def test_turn_outcome_user_stop_is_silent():
    result = _system_result(
        turn_exit_reason="interrupted_by_user",
        tool_interrupt_reason="explicit stop requested",
    )
    raw, status, _ = srv._turn_outcome(result)
    assert raw == ""
    assert status == "interrupted"


def test_apply_complete_status_fields_unknown_uses_canonical_line():
    payload = {}
    raw = srv._apply_complete_status_fields(
        payload, "", "interrupted", None, False, None, {},
    )
    assert raw == UNKNOWN_LINE
    assert payload["error"] == UNKNOWN_LINE
    assert payload["text"] == UNKNOWN_LINE


def test_interrupted_complete_does_not_duplicate_partial_answer_into_error():
    payload = {}
    result = {
        "interrupted": True,
        "final_response": "Here is the partial answer.",
        "turn_exit_reason": "interrupted_by_user",
        "tool_interrupt_reason": "explicit stop requested",
    }
    raw = srv._apply_complete_status_fields(
        payload, "Here is the partial answer.", "interrupted",
        "Here is the partial answer.", True, None, result,
    )
    assert raw == "Here is the partial answer."
    assert "error" not in payload
    assert "warning" not in payload


def test_user_stop_during_retry_backoff_does_not_surface_site_copy():
    result = {
        "interrupted": True,
        "final_response": "Operation interrupted during retry (connection reset, attempt 1/3).",
        "error": "Operation interrupted during retry (connection reset, attempt 1/3).",
        "turn_exit_reason": "interrupted_by_user",
        "tool_interrupt_reason": "explicit stop requested",
    }
    raw, status, _ = srv._turn_outcome(result)
    assert raw == ""
    assert status == "interrupted"


def test_apply_complete_status_fields_reports_system_stop_without_reply():
    payload = {}
    result = _system_result(final_response="", error=None)
    raw = srv._apply_complete_status_fields(payload, "", "interrupted", None, False, None, result)
    assert raw == SYSTEM_LINE
    assert payload["error"] == SYSTEM_LINE
    assert payload["text"] == SYSTEM_LINE


def test_interrupted_complete_user_stop_stays_silent_without_error():
    payload = {}
    result = {
        "interrupted": True,
        "final_response": "",
        "turn_exit_reason": "interrupted_by_user",
        "tool_interrupt_reason": "explicit stop requested",
    }
    raw = srv._apply_complete_status_fields(
        payload, "", "interrupted", None, False, None, result,
    )
    assert raw == ""
    assert "error" not in payload
    assert "text" not in payload
