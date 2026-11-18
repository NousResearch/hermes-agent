import logging

from agent.chat_completion_helpers import _log_fallback_activated
from agent.error_classifier import FailoverReason


def test_non_billing_fallback_info_includes_reason(caplog):
    with caplog.at_level(logging.INFO, logger="agent.chat_completion_helpers"):
        _log_fallback_activated(
            None, FailoverReason.server_error, "primary/model", "primary", "fallback/model", "fallback",
        )

    assert "Fallback activated:" in caplog.text
    assert "reason: provider server error" in caplog.text
