"""Accounts Connected must follow Claude Code token validity, not token presence."""

import json

from hermes_cli.web_server import _SESSION_TOKEN, app
from fastapi.testclient import TestClient

client = TestClient(app)
HEADERS = {"X-Hermes-Session-Token": _SESSION_TOKEN}


def test_expired_claude_code_token_is_not_connected(monkeypatch):
    """A present but expired access token must not mark the account Connected."""
    from agent import anthropic_credentials

    monkeypatch.setattr(
        anthropic_credentials,
        "read_claude_code_credentials",
        lambda: {"accessToken": "stale-token", "expiresAt": 1},
    )

    resp = client.get("/api/providers/oauth", headers=HEADERS)
    assert resp.status_code == 200, resp.text
    providers = {p["id"]: p for p in resp.json()["providers"]}

    assert providers["claude-code"]["status"]["logged_in"] is False


def test_disconnect_stops_hermes_using_the_login_and_leaves_claude_code_signed_in(tmp_path, monkeypatch):
    """The login file is Claude Code's own: disconnecting here never deletes it or hands out a command that does."""
    from agent.anthropic_credentials import resolve_anthropic_token

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    login = tmp_path / ".credentials.json"
    login.write_text(json.dumps({"claudeAiOauth": {
        "accessToken": "sk-ant-oat01-fake", "refreshToken": "fake-refresh", "expiresAt": 4102444800000}}))
    before = login.read_bytes()

    def card():
        listed = client.get("/api/providers/oauth", headers=HEADERS).json()["providers"]
        return next(p for p in listed if p["id"] == "claude-code")

    assert card()["status"]["logged_in"] is True and card()["disconnect_command"] is None
    assert resolve_anthropic_token() == "sk-ant-oat01-fake"

    resp = client.delete("/api/providers/oauth/claude-code", headers=HEADERS)
    assert resp.status_code == 200, resp.text
    assert card()["status"]["logged_in"] is False
    assert resolve_anthropic_token() is None
    assert login.read_bytes() == before

    resp = client.post("/api/providers/oauth/claude-code/re-enable", headers=HEADERS)
    assert resp.status_code == 200, resp.text
    assert card()["status"]["logged_in"] is True
    assert resolve_anthropic_token() == "sk-ant-oat01-fake"


def test_disconnect_is_not_success_when_nothing_was_cleared(monkeypatch):
    """A no-op clear must not be a 200 the client can toast as removed."""
    from hermes_cli import auth as auth_mod

    monkeypatch.setattr(auth_mod, "clear_provider_auth", lambda _provider: False)

    resp = client.delete("/api/providers/oauth/nous", headers=HEADERS)

    assert resp.status_code == 409, resp.text
    assert resp.json().get("ok") is not True


def test_disconnect_failure_does_not_echo_the_store_error(monkeypatch):
    from hermes_cli import auth as auth_mod

    secret = "auth store is read-only: /secret/hermes-home"

    def fail_clear(_provider):
        raise OSError(secret)

    monkeypatch.setattr(auth_mod, "clear_provider_auth", fail_clear)

    resp = client.delete("/api/providers/oauth/nous", headers=HEADERS)

    assert resp.status_code == 500, resp.text
    assert secret not in resp.text

