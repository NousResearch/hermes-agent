"""Reading Hermes' own login files in the terminal shows no stored token, whatever its format."""

import json

import pytest

from agent.redact import redact_sensitive_text, redact_terminal_output

TOKEN = "q7Rk2LmZ9xWc4VbN8sTd3HfJ6gPy1AeU"
STORE = json.dumps({
    "version": 1,
    "providers": {"nous": {"access_token": TOKEN, "refresh_token": TOKEN, "agent_key": TOKEN,
                           "agent_key_expires_at": "2026-12-30T10:00:00Z", "expires_at": "2026-12-30T10:00:00Z"}},
    "credential_pool": {"nvidia": [{"label": "primary", "access_token": TOKEN, "request_count": 7}]},
}, indent=2)


@pytest.mark.parametrize("command", [
    "cat ~/.hermes/auth.json",
    "head -50 $HERMES_HOME/auth.json",
    "cat /home/me/.hermes/profiles/work/auth.json",
    "cat ~/.hermes/auth.json.corrupt",
    "cat ~/.hermes/.anthropic_oauth.json",
])
def test_stored_tokens_are_masked(command):
    out = redact_terminal_output(STORE, command, force=True)
    assert TOKEN not in out
    shown = json.loads(out)
    assert shown["credential_pool"]["nvidia"][0]["label"] == "primary"
    assert shown["credential_pool"]["nvidia"][0]["request_count"] == 7
    assert shown["providers"]["nous"]["expires_at"] == "2026-12-30T10:00:00Z"
    assert shown["providers"]["nous"]["agent_key_expires_at"] == "2026-12-30T10:00:00Z"


def test_the_resolved_home_is_recognised(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "data"))
    assert TOKEN not in redact_terminal_output(STORE, f"cat {tmp_path}/data/auth.json", force=True)


def test_agent_key_is_a_secret_name_in_a_printed_dict():
    out = redact_sensitive_text(f"{{'agent_key': '{TOKEN}', 'agent_key_id': None}}", force=True)
    assert TOKEN not in out
    assert "'agent_key_id': None" in out


@pytest.mark.parametrize("command", ["cat tests/fixtures/auth.json", "cat ~/.hermes/skills/x/README.md"])
def test_other_files_keep_their_text(command):
    text = '{"access_token": "test", "token": "example-value"}'
    assert redact_terminal_output(text, command, force=True) == text
