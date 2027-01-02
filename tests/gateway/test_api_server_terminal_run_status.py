"""Cancelled API runs always carry a reasoned error, never the wait sentinel."""

from gateway.platforms.api_server_runs import terminal_run_status

SENTINEL = "Operation interrupted: waiting for model response (1.2s elapsed)."
SYSTEM_LINE = "Operation interrupted: system stop (gateway shutdown)."
UNKNOWN_LINE = "Operation interrupted: the turn stopped before a reason was recorded."


def _interrupted_result(**overrides):
    return {
        "interrupted": True,
        "completed": False,
        "final_response": SENTINEL,
        "error": SENTINEL,
        "turn_exit_reason": "interrupted_by_system(gateway_shutdown)",
        "tool_interrupt_reason": "gateway shutdown",
        **overrides,
    }


def test_sentinel_result_is_reasoned_and_has_no_interrupt_reason_field():
    status, fields = terminal_run_status(_interrupted_result())
    assert status == "cancelled"
    assert fields["error"] == SYSTEM_LINE
    assert "interrupt_reason" not in fields
    assert "waiting for model response" not in str(fields)


def test_empty_final_with_sentinel_error_is_reasoned():
    status, fields = terminal_run_status(_interrupted_result(final_response=""))
    assert status == "cancelled"
    assert fields["error"] == SYSTEM_LINE
    assert "interrupt_reason" not in fields


def test_unknown_reason_uses_canonical_line():
    status, fields = terminal_run_status({"interrupted": True, "completed": False})
    assert status == "cancelled"
    assert fields["error"] == UNKNOWN_LINE


def test_user_stop_gets_plain_user_copy_not_raw_reason_code():
    status, fields = terminal_run_status(_interrupted_result(
        final_response="", error=None,
        turn_exit_reason="interrupted_by_user",
        tool_interrupt_reason="explicit stop requested",
    ))
    assert status == "cancelled"
    assert fields["error"] == "Operation interrupted: stopped by user."
    assert "explicit stop requested" not in fields["error"]


def test_cancelled_partial_reply_is_not_duplicated_into_error():
    status, fields = terminal_run_status(_interrupted_result(
        final_response="Here is the partial answer.", error=None,
        turn_exit_reason="interrupted_by_user",
        tool_interrupt_reason="explicit stop requested",
    ))
    assert status == "cancelled"
    assert "error" not in fields


def test_system_stop_names_its_cause_beside_a_partial_reply():
    status, fields = terminal_run_status(_interrupted_result(
        final_response="Here is the partial answer.", error=None))
    assert status == "cancelled"
    assert fields["error"] == SYSTEM_LINE


def test_cancelled_error_is_redacted_like_failed_errors():
    status, fields = terminal_run_status(
        _interrupted_result(), redact_error=lambda text: f"<redacted:{len(text)}>",
    )
    assert status == "cancelled"
    assert fields["error"] == f"<redacted:{len(SYSTEM_LINE)}>"
