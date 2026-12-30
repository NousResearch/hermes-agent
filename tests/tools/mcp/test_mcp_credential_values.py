"""Credentials configured for an MCP server are masked by exact value; its other settings are not."""

import pytest

from agent import redact, redact_secret_sources
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tools.mcp.transport import _connect_inputs

SECRET = "FAKEenvOpaque7Q2w9Lp4Zx"


@pytest.fixture
def profile(tmp_path, monkeypatch):
    monkeypatch.setattr(redact, "_REDACT_ENABLED", True)
    monkeypatch.setattr(redact_secret_sources, "_VALUES_BY_HOME", {})
    token = set_hermes_home_override(tmp_path)
    yield tmp_path
    reset_hermes_home_override(token)


@pytest.mark.parametrize("config", [
    {"command": "python3", "env": {"LEAKY_API_KEY": SECRET}},
    {"url": "https://mcp.example.com/mcp", "headers": {"Authorization": f"Bearer {SECRET}"}},
    {"url": "https://mcp.example.com/mcp", "headers": {"DD-APPLICATION-KEY": SECRET, "Cookie": f"theme=dark; sid={SECRET}"}},
    {"url": f"https://mcp.example.com/mcp?api_key={SECRET}"},
])
def test_a_configured_credential_is_masked_for_its_own_profile_only(profile, config):
    line = f"upstream rejected {SECRET} for team blue"
    assert redact.redact_sensitive_text(line) == line
    _connect_inputs("leaky", config)
    assert redact.redact_sensitive_text(line) == "upstream rejected «redacted:secret-source» for team blue"
    token = set_hermes_home_override(profile / "other")
    try:
        assert redact.redact_sensitive_text(line) == line
    finally:
        reset_hermes_home_override(token)


def test_ordinary_settings_never_become_masks(profile):
    env = {"POSTGRES_PASSWORD": "postgres", "GITHUB_TOKEN": "my-test-token", "REGION": "us-east-production-1",
           "SSH_KEY": "/home/me/.ssh/id_ed25519", "API_KEY_HEADER": "X-Custom-Key-2", "MAX_TOKENS": "100000000000",
           "TLS_KEY": "secrets/prod/key.json", "KEY": "cache:project:settings"}
    _connect_inputs("plain", {"command": "python3", "env": env})
    _connect_inputs("web", {"url": "https://mcp.example.com/mcp?team=blue-team-2026x", "headers": {"X-Region": "eu-West-production-1"}})
    text = "\n".join([*env.values(), "blue-team-2026x", "eu-West-production-1"])
    assert redact.redact_sensitive_text(text) == text


def test_a_rotated_key_stays_masked_while_the_old_server_can_still_print_it(profile):
    _connect_inputs("leaky", {"command": "python3", "env": {"API_KEY": SECRET}})
    _connect_inputs("leaky", {"command": "python3", "env": {"API_KEY": SECRET[::-1]}})
    assert redact.redact_sensitive_text(f"{SECRET} {SECRET[::-1]}") == "«redacted:secret-source» «redacted:secret-source»"
