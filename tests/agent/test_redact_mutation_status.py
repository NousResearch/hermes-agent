"""Invariant: redaction reports whether it rewrote a payload (L11 hidden mutation).

``redact_sensitive_text_with_status`` is the consumer-facing marker: a rewritten
payload comes back with ``mutated=True`` (plus one INFO log line carrying only
lengths), a raw payload with ``mutated=False`` and no log. Proven red on base:
the function does not exist before the fix.
"""
from __future__ import annotations

import logging

from agent.redact import redact_sensitive_text, redact_sensitive_text_with_status

_SECRET = "sk-" + "A1b2C3d4E5f6G7h8I9j0"  # prefix-matched credential, long enough to mask


def test_mutated_payload_reports_true_and_masks():
    text = f"config: api_key={_SECRET} done"
    redacted, mutated = redact_sensitive_text_with_status(text)
    assert mutated is True
    assert redacted != text
    assert _SECRET not in redacted


def test_raw_payload_reports_false_and_is_unchanged():
    text = "plain prose with no credentials at all"
    redacted, mutated = redact_sensitive_text_with_status(text)
    assert mutated is False
    assert redacted == text


def test_none_input_reports_false():
    redacted, mutated = redact_sensitive_text_with_status(None)
    assert redacted is None
    assert mutated is False


def test_mutation_logs_length_only(caplog):
    with caplog.at_level(logging.INFO, logger="agent.redact"):
        redact_sensitive_text_with_status(f"token={_SECRET}")
    lines = [r.getMessage() for r in caplog.records if r.name == "agent.redact"]
    assert any("redaction mutated payload" in line for line in lines)
    # The log line carries lengths, never the secret content.
    assert all(_SECRET not in line for line in lines)


def test_plain_redact_sensitive_text_still_returns_a_string():
    assert isinstance(redact_sensitive_text(f"api_key={_SECRET}"), str)