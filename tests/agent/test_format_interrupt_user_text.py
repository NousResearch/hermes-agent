"""User-visible interrupt reasons must never be the bare placeholder or the wait sentinel."""

import inspect

from agent.interrupt_control import (
    BARE_INTERRUPT_PLACEHOLDER,
    INTERRUPT_WAITING_FOR_MODEL_STEM,
    USER_INTERRUPT_REASONS,
    abort_turn_exit_reason,
    ensure_interrupt_result_text,
    format_interrupt_user_text,
    humanize_reason_code,
    humanize_turn_exit_reason,
    interrupt_reason_phrase,
    interrupt_stop_cause,
    interrupted_result_text,
    interrupted_turn_result,
    is_bare_interrupt_text,
    is_interrupt_status_text,
    is_interrupt_waiting_sentinel,
    is_synthetic_interrupt_text,
    is_user_interrupt,
    is_user_interrupt_result,
    partial_stop_notice,
)

SENTINEL = "Operation interrupted: waiting for model response (1.2s elapsed)."
UNKNOWN_LINE = "Operation interrupted: the turn stopped before a reason was recorded."


def test_bare_placeholder_detected():
    assert is_bare_interrupt_text(None)
    assert is_bare_interrupt_text("")
    assert is_bare_interrupt_text(BARE_INTERRUPT_PLACEHOLDER)
    assert is_bare_interrupt_text("Operation interrupted")
    assert not is_bare_interrupt_text("Operation interrupted: stopped by user.")
    assert not is_bare_interrupt_text("partial answer already streamed")


def test_waiting_sentinel_is_bare_metadata():
    assert is_interrupt_waiting_sentinel(SENTINEL)
    assert is_interrupt_waiting_sentinel(
        "Operation interrupted: waiting for model response (0.1s elapsed)."
    )
    assert is_bare_interrupt_text(SENTINEL)
    # A reasoned line written with the same prefix is NOT the sentinel.
    assert not is_interrupt_waiting_sentinel("Operation interrupted: stopped by user.")
    assert not is_bare_interrupt_text("Operation interrupted: stopped by user.")


def test_waiting_sentinel_is_replaced_with_system_reason():
    text = format_interrupt_user_text(
        final_response=SENTINEL,
        tool_reason="gateway shutdown",
        turn_exit_reason="interrupted_by_system(gateway_shutdown)",
    )
    assert text == "Operation interrupted: system stop (gateway shutdown)."


def test_waiting_sentinel_is_replaced_with_user_reason():
    text = format_interrupt_user_text(
        final_response=SENTINEL,
        turn_exit_reason="interrupted_by_user",
    )
    assert text == "Operation interrupted: stopped by user."


def test_waiting_sentinel_without_inputs_uses_canonical_unknown():
    assert format_interrupt_user_text(final_response=SENTINEL) == UNKNOWN_LINE


def test_unknown_fallback_never_leaks_session_id_or_log():
    text = format_interrupt_user_text()
    assert text == UNKNOWN_LINE
    assert "sess-abc" not in text
    assert "agent.log" not in text
    assert "unknown cause" not in text
    assert "session_id" not in inspect.signature(format_interrupt_user_text).parameters
    assert "session_id" not in inspect.signature(ensure_interrupt_result_text).parameters


def test_format_preserves_existing_reasoned_response_without_attribution():
    existing = "Operation interrupted: stopped by user."
    assert format_interrupt_user_text(final_response=existing) == existing


def test_format_drops_raw_internal_reason_line_without_attribution():
    assert format_interrupt_user_text(
        final_response="Operation interrupted: user interrupt."
    ) == UNKNOWN_LINE


def test_format_drops_raw_internal_reason_code_without_attribution():
    assert format_interrupt_user_text(final_response="explicit stop requested") == UNKNOWN_LINE


def test_format_drops_stale_site_copy_without_attribution():
    stale = "Operation interrupted: retrying API call after error (retry 1/3)."
    assert format_interrupt_user_text(final_response=stale) == UNKNOWN_LINE


def test_system_attribution_overrides_stale_user_stop_copy():
    text = format_interrupt_user_text(
        final_response="Operation interrupted: stopped by user.",
        turn_exit_reason="interrupted_by_system(gateway_shutdown)",
    )
    assert text == "Operation interrupted: system stop (gateway shutdown)."


def test_system_attribution_replaces_stale_site_synthetic_copy():
    stale = "Operation interrupted: retrying API call after error (retry 1/3)."
    text = format_interrupt_user_text(
        final_response=stale,
        tool_reason="gateway shutdown",
        turn_exit_reason="interrupted_by_system(gateway_shutdown)",
    )
    assert text == "Operation interrupted: system stop (gateway shutdown)."


def test_system_reasoned_line_with_matching_issuer_is_kept():
    line = "Operation interrupted: system stop (gateway shutdown)."
    text = format_interrupt_user_text(
        final_response=line,
        turn_exit_reason="interrupted_by_system(gateway_shutdown)",
    )
    assert text == line


def test_system_reasoned_line_with_mismatched_issuer_is_rebuilt():
    stale = "Operation interrupted: system stop (gateway shutdown)."
    text = format_interrupt_user_text(
        final_response=stale,
        turn_exit_reason="client_gone",
    )
    assert text == "Operation interrupted: client disconnected."


def test_system_stop_keeps_partial_prose_and_carries_its_cause_beside_it():
    partial = "Here is the partial answer before the stop."
    result = interrupted_turn_result(
        partial, [], 1, "interrupted_by_system(gateway_shutdown)", "gateway shutdown",
    )
    assert result["final_response"] == partial
    assert partial_stop_notice(result, partial) == "Operation interrupted: system stop (gateway shutdown)."
    assert interrupt_stop_cause(result["turn_exit_reason"], result["tool_interrupt_reason"]) == "gateway_shutdown"


def test_a_persons_stop_or_steer_has_no_cause_and_no_notice():
    for reason in USER_INTERRUPT_REASONS:
        result = interrupted_turn_result("Partial.", [], 1, "interrupted_during_api_call", reason)
        assert result["final_response"] == "Partial."
        assert partial_stop_notice(result, "Partial.") is None
        assert interrupt_stop_cause("interrupted_during_api_call", reason) is None
        assert is_user_interrupt_result(result)


def test_a_reasoned_line_is_not_announced_twice():
    line = "Operation interrupted: system stop (gateway shutdown)."
    result = interrupted_turn_result("", [], 1, "interrupted_by_system(gateway_shutdown)", "gateway shutdown")
    assert result["final_response"] == line
    assert partial_stop_notice(result, line) is None


def test_user_stop_with_synthetic_retry_line_is_silent():
    text = interrupted_result_text(
        "Operation interrupted: retrying API call after error (retry 1/3).",
        "interrupted_by_user",
        "explicit stop requested",
    )
    assert text == ""
    assert is_synthetic_interrupt_text(
        "Operation interrupted: retrying API call after error (retry 1/3)."
    )
    assert is_interrupt_status_text(
        "Operation interrupted: retrying API call after error (retry 1/3)."
    )


def test_user_stop_during_retry_backoff_is_silent():
    result = interrupted_turn_result(
        "Operation interrupted during retry (connection reset, attempt 1/3).",
        [], 1, "interrupted_by_user", "explicit stop requested",
    )
    assert result["interrupted"] is True
    assert result["final_response"] == ""
    assert is_synthetic_interrupt_text(
        "Operation interrupted during retry (connection reset, attempt 1/3)."
    )


def test_abort_turn_exit_reason_without_cause_uses_canonical_unknown():
    class _Agent:
        _tool_interrupt_reason = None

    assert abort_turn_exit_reason(_Agent()) == ("unknown", None)
    assert is_user_interrupt(None, "unknown") is False
    line = interrupted_result_text("", "unknown", None)
    assert line == UNKNOWN_LINE
    assert "unrecorded" not in line


def test_format_uses_tool_reason_and_exit_reason():
    text = format_interrupt_user_text(
        tool_reason="terminal batch timeout",
        turn_exit_reason="interrupted_by_system(terminal_batch_timeout)",
    )
    assert text == "Operation interrupted: system stop (terminal batch timeout)."


def test_format_does_not_repeat_issuer_for_in_flight_model_stop():
    text = format_interrupt_user_text(
        tool_reason="watchdog",
        turn_exit_reason="interrupted_during_api_call(watchdog)",
    )
    assert text == "Operation interrupted: system stop (watchdog)."


def test_format_does_not_repeat_issuer_with_underscored_tool_reason():
    text = format_interrupt_user_text(
        tool_reason="terminal batch timeout",
        turn_exit_reason="interrupted_during_api_call(terminal_batch_timeout)",
    )
    assert text == "Operation interrupted: system stop (terminal batch timeout)."


def test_unknown_exit_code_prefix_is_not_claimed_as_known_reason():
    assert humanize_turn_exit_reason("client_gone_late") is None
    assert humanize_turn_exit_reason("client_gone") == "client disconnected"


def test_wire_lines_a_client_matches_on():
    """Desktop classifies these exact lines (interrupt-reason.test.ts holds its half of the contract)."""
    assert SENTINEL.startswith(INTERRUPT_WAITING_FOR_MODEL_STEM)
    assert format_interrupt_user_text() == UNKNOWN_LINE
    assert format_interrupt_user_text(tool_reason="explicit stop requested") == (
        "Operation interrupted: stopped by user."
    )


def test_format_user_stop_reads_as_plain_user_copy():
    expected = {
        "explicit stop requested": "Operation interrupted: stopped by user.",
        "user interrupt": "Operation interrupted: stopped by user.",
        "user sent a new message": "Operation interrupted: stopped for a new user message.",
    }
    assert set(expected) == set(USER_INTERRUPT_REASONS)
    for reason, line in expected.items():
        text = format_interrupt_user_text(
            tool_reason=reason,
            turn_exit_reason="interrupted_by_user",
        )
        assert text == line
        assert reason not in text
        assert "explicit stop requested" not in text
        assert "user sent a new message" not in text
        assert "user interrupt" not in text


def test_interrupt_reason_phrase_classifies_user_vs_system():
    assert interrupt_reason_phrase("explicit stop requested") == "stopped by user"
    assert interrupt_reason_phrase("user interrupt") == "stopped by user"
    assert interrupt_reason_phrase("user sent a new message") == "stopped for a new user message"
    assert interrupt_reason_phrase("gateway_shutdown") == "system stop (gateway shutdown)"
    assert interrupt_reason_phrase(None) is None


def test_humanize_reason_code_shared_snake_case():
    assert humanize_reason_code("sse_client_disconnected") == "sse client disconnected"
    assert humanize_reason_code("system stop") == "system stop"
    assert humanize_reason_code("explicit_stop_requested") == "explicit stop requested"
    assert humanize_reason_code(None) is None
    assert humanize_reason_code("") is None


def test_unknown_exit_code_is_not_echoed_as_user_text():
    assert humanize_turn_exit_reason("interrupted") is None
    assert format_interrupt_user_text(turn_exit_reason="interrupted") == UNKNOWN_LINE


def test_ensure_interrupt_result_text_uses_result_attribution():
    result = {
        "interrupted": True,
        "final_response": "",
        "error": SENTINEL,
        "turn_exit_reason": "interrupted_by_system(gateway_shutdown)",
        "tool_interrupt_reason": "gateway shutdown",
    }
    assert ensure_interrupt_result_text(result) == "Operation interrupted: system stop (gateway shutdown)."
    assert ensure_interrupt_result_text(result, final_response=SENTINEL) == (
        "Operation interrupted: system stop (gateway shutdown)."
    )


def test_interrupted_turn_result_replaces_sentinel():
    result = interrupted_turn_result(
        SENTINEL, [], 0, "interrupted_by_system(gateway_shutdown)", "gateway shutdown"
    )
    assert result["final_response"] == "Operation interrupted: system stop (gateway shutdown)."
    assert result["turn_exit_reason"] == "interrupted_by_system(gateway_shutdown)"
    assert result["tool_interrupt_reason"] == "gateway shutdown"


def test_interrupted_turn_result_silences_synthetic_user_stop_line():
    result = interrupted_turn_result(
        "Operation interrupted: retrying API call after error (retry 1/3).",
        [], 1, "interrupted_by_user", "explicit stop requested",
    )
    assert result["final_response"] == ""


def test_interrupted_turn_result_keeps_real_partial_on_user_stop():
    result = interrupted_turn_result(
        "Here is the partial answer before Stop.",
        [], 1, "interrupted_by_user", "explicit stop requested",
    )
    assert result["final_response"] == "Here is the partial answer before Stop."


def test_user_vs_system_result_classification():
    user = {"interrupted": True, "turn_exit_reason": "interrupted_by_user",
            "tool_interrupt_reason": "explicit stop requested"}
    system = {"interrupted": True, "turn_exit_reason": "interrupted_by_system(gateway_shutdown)",
              "tool_interrupt_reason": "gateway shutdown"}
    assert is_user_interrupt_result(user)
    assert not is_user_interrupt_result(system)
    assert not is_user_interrupt_result({"interrupted": False, "turn_exit_reason": "interrupted_by_user"})
    # interrupted_during_api_call with an issuer is a system stop; bare is the user's.
    assert not is_user_interrupt_result({
        **system, "turn_exit_reason": "interrupted_during_api_call(sse_task_cancelled)",
    })
    assert is_user_interrupt_result({**user, "turn_exit_reason": "interrupted_during_api_call",
                                     "tool_interrupt_reason": None})


def test_codex_user_stop_result_is_silent_not_unknown_system_stop():
    result = {
        "interrupted": True,
        "completed": False,
        "partial": True,
        "final_response": "",
        "error": None,
        "turn_exit_reason": "interrupted_by_user",
        "tool_interrupt_reason": "explicit stop requested",
    }
    assert is_user_interrupt_result(result)
    assert interrupted_result_text(
        "Operation interrupted: waiting for model response (1.2s elapsed).",
        result["turn_exit_reason"], result["tool_interrupt_reason"],
    ) == ""


def test_queued_followup_stop_notice_reads_shaped_response_dict():
    from agent.interrupt_control import queued_followup_stop_notice

    sentinel = "Operation interrupted: waiting for model response (1.2s elapsed)."
    result = {
        "interrupted": True,
        "turn_exit_reason": "interrupted_by_system(gateway_shutdown)",
        "tool_interrupt_reason": "gateway shutdown",
        "final_response": sentinel,
    }
    response = {
        "interrupted": True,
        "final_response": "Operation interrupted: system stop (gateway shutdown).",
    }
    assert queued_followup_stop_notice(response, result) == (
        "Operation interrupted: system stop (gateway shutdown)."
    )
    # A shaped response that still holds the sentinel is normalized, never dropped.
    assert queued_followup_stop_notice({**response, "final_response": sentinel}, result) == (
        "Operation interrupted: system stop (gateway shutdown)."
    )
