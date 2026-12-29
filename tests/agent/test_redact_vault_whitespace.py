"""Regression tests for ignoring whitespace-only vault secrets (#170043)."""

from __future__ import annotations

import pytest

from agent.redact_vault_values import (
    REDACTED_VAULT_VALUE,
    clear_vault_redaction_values,
    redact_registered_vault_values,
    register_vault_redaction_value,
)
from agent.redaction.exact_stream import ExactValueStreamScrubber


@pytest.fixture(autouse=True)
def _clean_vault_registry():
    clear_vault_redaction_values()
    yield
    clear_vault_redaction_values()


@pytest.mark.parametrize("blank_secret", [" ", "   ", "\t", "\t\n", "\r\n"])
def test_whitespace_only_vault_value_leaves_ordinary_text_alone(blank_secret):
    register_vault_redaction_value(blank_secret)
    sample = "hello world\tline   two\t\nend\r\n"
    assert redact_registered_vault_values(sample) == sample
    scrubber = ExactValueStreamScrubber()
    streamed = "".join(scrubber.feed(chunk) for chunk in ("hello ", "world\tline ", "  two\t\nend\r\n"))
    assert streamed + scrubber.flush() == sample


def test_password_with_surrounding_spaces_is_still_redacted():
    register_vault_redaction_value(" ")
    register_vault_redaction_value(" padded secret ")
    redacted = redact_registered_vault_values("token= padded secret  is ok")
    assert redacted == f"token={REDACTED_VAULT_VALUE} is ok"
