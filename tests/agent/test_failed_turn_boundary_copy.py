"""Boundary/reply copy for failed turns: names what ran and what failed — never the boilerplate.

Kanban t_94caa26e: the failure class that routed user-facing turns to the canned "send it again"
text is eliminated at its single owner (``agent/turn_failure_copy.py::failed_turn_boundary_copy``).
Every emitter — the core closer (``agent/conversation_loop.py``), the gateway persistence mixin,
the admission discard-close — shares this copy, so these tests pin the contract once here.
"""

import pytest

from agent.turn_failure_copy import (
    FAILED_TURN_DISPLAY_KIND, LEGACY_FAILED_TURN_NOTICE, LEGACY_PARTIAL_FAILED_TURN_NOTICE,
    failed_turn_boundary_copy, untyped_failed_turn_display_kind,
)

_HEDGE = ("This turn failed partway. Some actions may have already run; their effects are "
          "unknown — check the session history before resending.")


def _user_turn():
    return [{"role": "user", "content": "delete the build directory"}]


def _tool_turn(names=("terminal",)):
    rows: list[dict] = [{"role": "user", "content": "go"}]
    for index, name in enumerate(names):
        call = {"id": f"c{index}", "function": {"name": name, "arguments": "{}"}}
        rows.append({"role": "assistant", "content": "", "tool_calls": [call]})
        rows.append({"role": "tool", "tool_call_id": f"c{index}", "content": "ok"})
    return rows


def test_failed_variant_names_nothing_ran_and_keeps_the_message():
    copy = failed_turn_boundary_copy(_user_turn(), {"completed": False, "failed": True})
    assert copy == ("This request failed before any action ran.\n"
                    "Your message is preserved — send /retry to try it again.")


def test_failed_variant_names_the_cause_and_the_error_detail():
    result = {"completed": False, "failed": True, "failure_reason": "server_error",
              "error": "502 Bad Gateway\nTraceback (most recent call last)..."}
    copy = failed_turn_boundary_copy(_user_turn(), result)
    assert copy.startswith("This request failed before any action ran. The AI model service "
                           "returned an internal error.")
    assert "Details: 502 Bad Gateway" in copy  # first line of the error only, redacted
    assert "Traceback" not in copy
    assert copy.endswith("Your message is preserved — send /retry to try it again.")
    # No doubled periods where the cause sentence meets the detail/scope lines.
    assert ".." not in copy


def test_partial_variant_names_the_actions_that_already_ran():
    copy = failed_turn_boundary_copy(_tool_turn(), {"failure_reason": "rate_limit",
                                                    "error": "429 Too Many Requests"})
    assert copy.startswith("This turn failed partway. Actions already ran: `terminal` — check "
                           "their effects before resending.")
    assert "The AI model service was rate-limited" in copy
    assert "Details: 429 Too Many Requests" in copy
    # The partial copy never invites a blind resend of a turn that already had side effects.
    assert "/retry" not in copy


def test_partial_variant_caps_the_named_actions():
    copy = failed_turn_boundary_copy(_tool_turn(names=tuple(f"tool_{i}" for i in range(7))), {})
    assert "`tool_0`" in copy and "`tool_4`" in copy and "and others" in copy
    assert "`tool_5`" not in copy


def test_exception_hedge_never_claims_nothing_ran():
    copy = failed_turn_boundary_copy(force_partial=True)
    assert copy == _HEDGE
    assert "before any action ran" not in copy
    assert "/retry" not in copy


@pytest.mark.parametrize("result", [
    {"failure_reason": "server_error", "error": "boom"},
    {"failure_reason": "rate_limit"},
    {},
])
def test_legacy_boilerplate_is_never_emitted(result):
    for messages in (_user_turn(), _tool_turn(), None):
        copy = failed_turn_boundary_copy(messages, result)
        assert "Send it again" not in copy
        assert "not processed" not in copy
        assert "Some actions may already have run; verify their effects before resending" not in copy
        assert copy not in (LEGACY_FAILED_TURN_NOTICE, LEGACY_PARTIAL_FAILED_TURN_NOTICE)


def test_details_line_is_force_redacted():
    secret = "gh" + "p_" + "a1B2" * 9  # GitHub-PAT-shaped (ghp_ + 36 alnum) inside the provider's error text; built from parts so no literal credential sits in source
    copy = failed_turn_boundary_copy(
        _user_turn(), {"failure_reason": "auth", "error": f"invalid token {secret}"})
    assert secret not in copy
    assert "Details:" in copy


def test_untyped_legacy_rows_are_still_recognized_on_read():
    assert untyped_failed_turn_display_kind("assistant", LEGACY_FAILED_TURN_NOTICE) == FAILED_TURN_DISPLAY_KIND
    assert untyped_failed_turn_display_kind("assistant", LEGACY_PARTIAL_FAILED_TURN_NOTICE) == FAILED_TURN_DISPLAY_KIND
    # A real reply that merely quotes the old notice stays a reply.
    assert untyped_failed_turn_display_kind("assistant", f"Quoting Hermes: {LEGACY_FAILED_TURN_NOTICE}") is None
    # New copy is typed at write time; the read-side matcher must not misfire on it.
    assert untyped_failed_turn_display_kind(
        "assistant", failed_turn_boundary_copy(force_partial=True)) is None


def test_injected_template_with_unknown_slots_does_not_break_the_closer(monkeypatch):
    import agent.turn_failure_copy as module
    monkeypatch.setattr(module, "PARTIAL_FAILED_TURN_NOTICE", "custom {surprise} template")
    copy = failed_turn_boundary_copy(_tool_turn(), {})
    # A format failure (edited/injected template) falls back to the raw template, never raises.
    assert copy == "custom {surprise} template"