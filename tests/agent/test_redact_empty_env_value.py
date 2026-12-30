"""Empty secret-named env assignments must not mask the next word (#179755)."""

import pytest

from agent.redact import redact_approval_display, redact_for_egress


@pytest.fixture(autouse=True)
def _ensure_redaction_enabled(monkeypatch):
    monkeypatch.delenv("HERMES_REDACT_SECRETS", raising=False)
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)


@pytest.mark.parametrize("command", [
    "API_KEY= rm -rf build",
    "API_KEY= ./deploy.sh --prod",
    "API_KEY=\nrm -rf build",
    "API_KEY='' rm -rf build",
    'API_KEY="" rm -rf build',
    "openai_key= rm -rf build",
])
def test_empty_assignment_keeps_program_visible(command):
    assert redact_approval_display(command, force=True) == command
    assert redact_for_egress(command) == command


@pytest.mark.parametrize("text,secret", [
    ("API_KEY=sk-live-1234567890abcdef rm -rf build", "sk-live-1234567890abcdef"),
    ("API_KEY = sk-live-1234567890abcdef\n", "sk-live-1234567890abcdef"),
    ("API_KEY='sk-live-1234567890abcdef' rm -rf build", "sk-live-1234567890abcdef"),
])
def test_nonempty_assignment_still_masked(text, secret):
    assert secret not in redact_approval_display(text, force=True)
    assert secret not in redact_for_egress(text)
