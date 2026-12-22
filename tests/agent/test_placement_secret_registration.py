"""The plugin redaction API refuses the process's own public identity and still scrubs real secrets."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest

from agent import placement_provider
from agent.placement_provider import register_secret_redaction_value
from agent.redact import redact_sensitive_text, register_vault_redaction_value
from agent.redact_vault_values import REDACTED_VAULT_VALUE, clear_vault_redaction_values

AGENT_ID = "hermes-agent"
REPO_URL = "https://github.com/NousResearch/hermes-agent/pull/12"
CHECKOUT = Path(placement_provider.__file__).parents[1]


@pytest.fixture(autouse=True)
def _identity(monkeypatch, tmp_path):
    """Known identity values, set after import, and an empty registry."""
    user_home = tmp_path / "operator-home"
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("USERPROFILE", str(user_home))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes-root" / "profiles" / "coder-profile"))
    monkeypatch.setenv("AI_AGENT", AGENT_ID)
    monkeypatch.setenv("MANAGERPID", "7654321")
    monkeypatch.setenv("SYSTEMD_EXEC_PID", "7654322")
    clear_vault_redaction_values()
    yield
    clear_vault_redaction_values()


@pytest.mark.parametrize(
    ("category", "identity", "template"),
    [
        ("agent id", lambda: AGENT_ID, "see https://github.com/NousResearch/{}/pull/12"),
        ("agent id", lambda: f" {AGENT_ID}\n", "run by {} today"),
        ("process id", lambda: str(os.getpid()), "gateway running, pid {}"),
        ("process id", lambda: str(os.getppid()), "parent pid {}"),
        ("process id", lambda: os.environ["MANAGERPID"], "manager pid {}"),
        ("process id", lambda: os.environ["SYSTEMD_EXEC_PID"], "exec pid {}"),
        ("path", lambda: os.environ["HERMES_HOME"], "wrote {}/logs/agent.log"),
        ("path component", lambda: "coder-profile", "wrote /srv/profiles/{}/logs/agent.log"),
        ("path", lambda: os.environ["HOME"], "wrote {}/notes.md"),
        ("path component", lambda: "operator-home", "wrote /srv/{}/notes.md"),
        ("path", lambda: str(CHECKOUT), "edited {}/run_agent.py"),
        ("path component", lambda: CHECKOUT.name, "edited /srv/{}/run_agent.py"),
        ("path component", lambda: CHECKOUT.anchor, "edited {}srv/run_agent.py"),
    ],
    ids=[
        "agent-id", "agent-id-padded", "pid", "parent-pid", "manager-pid", "exec-pid", "hermes-home",
        "hermes-home-part", "user-home", "user-home-part", "checkout", "checkout-part", "root-separator",
    ],
)
def test_public_identity_is_refused_and_output_stays_intact(monkeypatch, caplog, category, identity, template):
    value = identity()
    if category != "agent id":  # a checkout directory may itself be named like the agent id
        monkeypatch.delenv("AI_AGENT")
    text = template.format(value.strip())

    with caplog.at_level(logging.WARNING, logger=placement_provider.__name__):
        assert register_secret_redaction_value(value) is None

    assert redact_sensitive_text(text) == text
    (record,) = [r for r in caplog.records if r.name == placement_provider.__name__]
    assert record.levelno == logging.WARNING
    assert f"public {category}," in record.getMessage()
    assert value.strip() not in record.getMessage()


def test_agent_id_is_read_when_the_value_is_registered(monkeypatch):
    monkeypatch.setenv("AI_AGENT", "renamed-harness")
    register_secret_redaction_value("renamed-harness")
    assert redact_sensitive_text("run by renamed-harness today") == "run by renamed-harness today"

    # No longer this process's identity, so it is an ordinary value again.
    monkeypatch.setenv("AI_AGENT", "other-harness")
    register_secret_redaction_value("renamed-harness")
    assert "renamed-harness" not in redact_sensitive_text("run by renamed-harness today")


@pytest.mark.parametrize(
    "secret",
    ["opaque-forwarded-credential-9z8y7x6w", "zq7-hermes-agent-4kd9", "7654321-0042", "coder-profile!pw"],
)
def test_real_secrets_are_still_scrubbed(secret, caplog):
    with caplog.at_level(logging.WARNING, logger=placement_provider.__name__):
        register_secret_redaction_value(secret)
    assert redact_sensitive_text(f"before {secret} after") == f"before {REDACTED_VAULT_VALUE} after"
    assert not [r for r in caplog.records if r.name == placement_provider.__name__]


def test_vault_fill_path_is_not_guarded():
    register_vault_redaction_value(AGENT_ID)
    assert redact_sensitive_text(REPO_URL) == REPO_URL.replace(AGENT_ID, REDACTED_VAULT_VALUE)
