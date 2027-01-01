"""A scheduled report the provider's safety filter cut off stays a failed run, but what was written is kept
as an incomplete response instead of being passed off as the error message."""

from cron.scheduler import _summarize_cron_failure_for_delivery
from cron.scheduler_diagnostics import format_run_error
from cron.unreachable_retry import failed_turn_error


def test_cut_off_report_is_kept_as_incomplete_and_never_sent_to_chat():
    text = "1. Vendor A patched a login flaw.\n2. Researchers described how the"
    exc = failed_turn_error({"failed": True, "error": f"content_policy_blocked: {text}",
                             "failure_reason": "content_policy_blocked", "refused_text": text})

    error_part, _, kept = format_run_error(exc).partition("## Incomplete response")
    assert text in kept and "not a finished report" in kept
    assert "Vendor A" not in error_part

    notice = _summarize_cron_failure_for_delivery({"id": "ab12", "name": "digest"}, f"RuntimeError: {exc}")
    assert "safety filter" in notice and "saved as incomplete" in notice and "Vendor A" not in notice
