"""Regression for #175646: an unavailable borrowed login is not necessarily revoked."""
import json
import logging
from contextlib import contextmanager
from urllib.error import URLError

import pytest

from agent import anthropic_credentials as ac
from hermes_cli import auth


@pytest.fixture
def borrowed_login(tmp_path, monkeypatch):
    directory = tmp_path / "claude"
    directory.mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(directory))
    # Exercise the real on-disk credential path, independent of any host Keychain.
    monkeypatch.setattr(ac, "_read_claude_code_credentials_from_keychain", lambda: None)
    monkeypatch.setattr(ac, "_DEAD_REFRESH_TOKEN_FINGERPRINTS", set())
    path = directory / ".credentials.json"
    path.write_text(json.dumps({"claudeAiOauth": {
        "accessToken": "synthetic-expired", "refreshToken": "synthetic-refresh", "expiresAt": 1,
    }}))
    return path


@pytest.mark.parametrize(("failure", "status"), [
    ("network", "transient_endpoint_failure"),
    ("url_error", "transient_endpoint_failure"),
    ("upstream", "transient_endpoint_failure"),
    ("lock", "lock_or_read_failure"),
    ("dead_grant", "dead_grant"),
])
def test_resolver_reports_relogin_only_for_dead_grant(borrowed_login, monkeypatch, caplog, failure, status):
    """Temporary failures must not instruct the user to replace their login."""
    original = borrowed_login.read_bytes()
    posts = []

    def refresh(token, **kwargs):
        posts.append(token)
        if failure == "dead_grant":
            raise ac.AnthropicOAuthError(400, "invalid_grant", "", what="refresh")
        if failure == "url_error":
            raise URLError(TimeoutError("temporary endpoint timeout"))
        if failure == "upstream":
            raise ac.AnthropicOAuthError(503, "overloaded_error", "", what="refresh")
        raise TimeoutError("temporary endpoint timeout")

    monkeypatch.setattr(ac, "refresh_anthropic_oauth_pure", refresh)
    if failure == "lock":
        @contextmanager
        def unavailable_lock(*args, **kwargs):
            raise TimeoutError("temporary lock timeout")
            yield
        monkeypatch.setattr(auth, "_auth_store_lock", unavailable_lock)

    with caplog.at_level(logging.DEBUG, logger=ac.logger.name):
        assert ac.resolve_anthropic_token() is None

    assert borrowed_login.read_bytes() == original
    assert len(posts) == (0 if failure == "lock" else 1)
    hints = [record.getMessage() for record in caplog.records
             if record.name == ac.logger.name and "hermes auth add anthropic" in record.getMessage()]
    assert bool(hints) == (failure == "dead_grant")
    assert f"Claude Code OAuth refresh unavailable ({status})" in caplog.text
