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
    "cat ~/.hermes/shared/nous_auth.json",
    "cat ~/.hermes/auth/google_oauth.json",
    "cat ~/.hermes/google_token.json",
    "cat ~/.hermes/mcp-tokens/linear.json",
    "cat ~/.hermes/profiles/work/mcp-tokens/linear.json",
    "cat $HERMES_HOME/mcp-tokens/*",
    "grep -r token ~/.hermes/mcp-tokens",
])
def test_stored_tokens_are_masked(command):
    out = redact_terminal_output(STORE, command, force=True)
    assert TOKEN not in out
    shown = json.loads(out)
    assert shown["credential_pool"]["nvidia"][0]["label"] == "primary"
    assert shown["credential_pool"]["nvidia"][0]["request_count"] == 7
    assert shown["providers"]["nous"]["expires_at"] == "2026-12-30T10:00:00Z"
    assert shown["providers"]["nous"]["agent_key_expires_at"] == "2026-12-30T10:00:00Z"


@pytest.mark.parametrize("name", [
    "anon_token", "connectors_token", "client_secret", "registration_access_token", "accessToken", "refreshToken"])
def test_the_field_names_of_the_other_stores_are_masked(name):
    out = redact_terminal_output(json.dumps({name: TOKEN, "token_type": "Bearer"}),
                                 "cat ~/.hermes/mcp-tokens/linear.client.json", force=True)
    assert TOKEN not in out
    assert json.loads(out)["token_type"] == "Bearer"


def test_a_wrapped_token_is_still_masked_whole():
    text = f'{{\n  "refresh_token": "{TOKEN}\n{TOKEN}\n{TOKEN[:9]}",\n  "label": "primary"\n}}'
    assert TOKEN[:9] not in redact_terminal_output(text, "cat ~/.hermes/auth.json | fold -w 32", force=True)


def test_the_resolved_home_is_recognised(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "data"))
    assert TOKEN not in redact_terminal_output(STORE, f"cat {tmp_path}/data/auth.json", force=True)


def test_a_token_without_its_closing_quote_is_masked():
    """A store cut off while it was written, at any point inside the token."""
    start = STORE.index(TOKEN)
    for shown in range(1, len(TOKEN) + 1):
        cut = STORE[:start + shown]
        out = redact_terminal_output(cut, "cat ~/.hermes/auth.json.corrupt", force=True)
        assert out.startswith(STORE[:start])
        assert out[start:] == "«redacted-secret»"


def test_an_unfinished_token_on_a_windows_line_is_masked():
    out = redact_terminal_output(f'{{"agent_key": "{TOKEN}\r\n}}', "cat ~/.hermes/auth.json", force=True)
    assert out == '{"agent_key": "«redacted-secret»\r\n}'


def test_an_unfinished_ordinary_field_stays():
    text = '{"access_token": null, "label": "primary acc'
    assert redact_terminal_output(text, "cat ~/.hermes/auth.json", force=True) == text


def test_agent_key_is_a_secret_name_in_a_printed_dict():
    out = redact_sensitive_text(f"{{'agent_key': '{TOKEN}', 'agent_key_id': None}}", force=True)
    assert TOKEN not in out
    assert "'agent_key_id': None" in out


def test_read_file_hides_an_unfinished_token():
    text = '     1|{\n     2|  "label": "unfinished\n     3|  "refresh_token": "' + TOKEN
    out = redact_sensitive_text(text, force=True, file_read=True, secret_file=True)
    assert out == text.replace(TOKEN, "«redacted-secret»")
    known = '"access_token": "ghp_' + "aB3dE5fG7h" * 4
    assert redact_sensitive_text(known, force=True, file_read=True, secret_file=True) == '"access_token": "«redacted:ghp_…»'


def test_a_damaged_agent_key_does_not_show_the_secret_after_it():
    text = f'{{\n  "agent_key": "{TOKEN[::-1]},\n  "access_token": "{TOKEN}"\n}}'
    assert TOKEN not in redact_sensitive_text(text, force=True)
    assert TOKEN not in redact_terminal_output(text, "cat ~/.hermes/auth.json", force=True)


def test_an_unfinished_field_does_not_show_a_secret_before_it():
    text = f"""{{'credential': '{{"pin": "{TOKEN}", "token": "abc'}}"""
    assert TOKEN not in redact_terminal_output(text, "cat .env", force=True)


@pytest.mark.parametrize("end", ["", "\r"])
def test_an_unfinished_token_is_masked_past_its_known_prefix(end):
    text = f'{{"access_token": "syt_aGVybWVzYm90_{TOKEN[:20]}_1aB2cD{end}'
    assert TOKEN[:20] not in redact_sensitive_text(text, force=True, file_read=True, secret_file=True)


@pytest.mark.parametrize("name", [
    "config.yaml.bak", "config.yaml.bak-2026-07-24", "config.yaml.bak.20260901", "config.yaml.backup",
    "config.yaml.pre-upgrade", "config.yaml.orig", "config.yaml.old", "config.yaml.save", "config.yaml~",
])
def test_copies_of_the_config_are_masked_like_the_config(name):
    text = f"model:\n  default: gpt-5\n  api_key: {TOKEN}\n"
    out = redact_terminal_output(text, f"cat ~/.hermes/{name}", force=True)
    assert TOKEN not in out
    assert "default: gpt-5" in out
    assert redact_terminal_output(text, f"cat /srv/project/{name}", force=True) == text


def test_read_file_masks_a_copy_of_the_config(tmp_path, monkeypatch):
    from tools.builtin.files import tool

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    copy = home / "config.yaml.bak"
    copy.write_text(f"model:\n  default: gpt-5\n  api_key: {TOKEN}\n", encoding="utf-8")
    out = tool.registry.dispatch("read_file", {"path": str(copy)}, task_id="config-copy")
    assert "default: gpt-5" in out
    assert TOKEN not in out


@pytest.mark.parametrize("command", [
    "cat tests/fixtures/auth.json",
    "cat tests/fixtures/nous_auth.json",
    "cat fixtures/mcp-tokens/linear.json",
    "cat ~/.hermes/nous_auth.md",
    "cat ~/.hermes/skills/x/README.md",
    "cat ~/.hermes/config.yaml.pdf",
    "cat ~/.hermes/config.yaml.preview",
    "cat ~/.hermes/skills/x/google_oauth.json",
    "cat /srv/project/mcp-tokens/x.json",
])
def test_other_files_keep_their_text(command):
    text = f'{{"access_token": "test", "token": "example-value", "agent_key": "{TOKEN}"}}\n"token": "{TOKEN}'
    assert redact_terminal_output(text, command, force=True) == text
