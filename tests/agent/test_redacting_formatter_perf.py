"""Tests for single-pass redaction in RedactingFormatter."""

import logging
import sys

import agent.redact as redact_mod
from agent.redact import RedactingFormatter


def test_redacts_plain_record_in_single_pass(monkeypatch):
    calls = 0
    orig = redact_mod.redact_sensitive_text

    def counted(text):
        nonlocal calls
        calls += 1
        return orig(text)

    monkeypatch.setattr(redact_mod, "redact_sensitive_text", counted)
    formatter = RedactingFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    record = logging.LogRecord(
        name="agent.run",
        level=logging.INFO,
        pathname="",
        lineno=0,
        msg="Completed tool call terminal",
        args=(),
        exc_info=None,
    )
    formatter.format(record)
    assert calls == 1


def test_redacts_exc_info_and_stack_info_without_mutating_record():
    formatter = RedactingFormatter("%(levelname)s %(name)s: %(message)s")
    secret = "sk-proj-abc123def456ghi789jkl012"
    try:
        raise RuntimeError(f"boom {secret} https://user:pw123@example.com/path")
    except RuntimeError:
        exc_info = sys.exc_info()
    record = logging.LogRecord(
        name="agent.run",
        level=logging.ERROR,
        pathname="",
        lineno=0,
        msg="failed",
        args=(),
        exc_info=exc_info,
        sinfo=f"Stack with {secret}",
    )
    result = formatter.format(record)
    assert "abc123def456" not in result
    assert "pw123" not in result
    assert record.exc_text is None
    assert secret in record.stack_info
