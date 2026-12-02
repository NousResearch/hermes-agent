"""A Hermes refresh of the borrowed Claude Code login writes back a file Claude Code still accepts.

The refresh POSTs to a loopback token endpoint (``_OAUTH_TOKEN_URLS`` points at it), so the real
request/parse/commit path runs; ``CLAUDE_CONFIG_DIR`` points the credentials file into ``tmp_path``.
"""

import json
import time
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import MagicMock

import pytest

from agent import anthropic_credentials as ac


@pytest.fixture
def token_endpoint(monkeypatch):
    """Loopback OAuth token endpoint; ``state['response']`` is the JSON it returns, ``state['posts']`` counts hits."""
    state = {"response": {}, "posts": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            state["posts"] += 1
            body = json.dumps(state["response"]).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(ac, "_OAUTH_TOKEN_URLS", [f"http://127.0.0.1:{server.server_port}/v1/oauth/token"])
    yield state
    server.shutdown()


@pytest.fixture
def claude_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / ".claude"))
    (tmp_path / ".claude").mkdir()
    return tmp_path / ".claude"


def _write_creds(claude_dir, oauth):
    (claude_dir / ".credentials.json").write_text(json.dumps({"claudeAiOauth": oauth}))


def _read_oauth(claude_dir):
    return json.loads((claude_dir / ".credentials.json").read_text())["claudeAiOauth"]


def test_refresh_keeps_subscription_metadata_and_stores_the_granted_scopes(token_endpoint, claude_dir):
    """#83338 + #148136: the rotation keeps ``subscriptionType``/``rateLimitTier`` and writes the granted
    ``scope`` as ``scopes`` even when the stored record had none (Claude Code gates on ``user:inference``)."""
    _write_creds(claude_dir, {"accessToken": "sk-ant-oat01-old", "refreshToken": "rt-old", "expiresAt": 1,
                              "subscriptionType": "max", "rateLimitTier": "default_claude_max_20x"})
    token_endpoint["response"] = {"access_token": "sk-ant-oat01-new", "refresh_token": "rt-new",
                                  "expires_in": 3600, "scope": "user:inference user:profile"}

    assert ac._resolve_claude_code_token_from_credentials() == "sk-ant-oat01-new"

    oauth = _read_oauth(claude_dir)
    assert oauth["refreshToken"] == "rt-new"
    assert oauth["subscriptionType"] == "max"
    assert oauth["rateLimitTier"] == "default_claude_max_20x"
    assert oauth["scopes"] == ["user:inference", "user:profile"]


def test_refresh_without_a_granted_scope_keeps_the_stored_scopes(token_endpoint, claude_dir):
    _write_creds(claude_dir, {"accessToken": "sk-ant-oat01-old", "refreshToken": "rt-old", "expiresAt": 1,
                              "scopes": ["user:inference"]})
    token_endpoint["response"] = {"access_token": "sk-ant-oat01-new", "refresh_token": "rt-new", "expires_in": 3600}

    assert ac._resolve_claude_code_token_from_credentials() == "sk-ant-oat01-new"
    assert _read_oauth(claude_dir)["scopes"] == ["user:inference"]


@pytest.mark.parametrize("corrupt", ["soon", {}, [], True, False, 0.5])
def test_a_corrupt_stored_expiry_reads_as_expired_and_refreshes(token_endpoint, claude_dir, corrupt):
    """#118714: a non-numeric ``expiresAt`` neither crashes the resolver nor counts as a managed key."""
    _write_creds(claude_dir, {"accessToken": "sk-ant-oat01-old", "refreshToken": "rt-old", "expiresAt": corrupt})
    token_endpoint["response"] = {"access_token": "sk-ant-oat01-new", "refresh_token": "rt-new", "expires_in": 3600}

    creds = ac.read_claude_code_credentials()
    assert creds is not None and not ac.is_claude_code_token_valid(creds)
    assert ac._resolve_claude_code_token_from_credentials() == "sk-ant-oat01-new"


def test_a_different_login_in_the_file_keeps_none_of_its_metadata(token_endpoint, claude_dir):
    """The rotated pair belongs to another login (the Keychain's): the file's account ids and plan must not
    end up beside it."""
    _write_creds(claude_dir, {"accessToken": "sk-ant-oat01-other", "refreshToken": "rt-other", "expiresAt": 1,
                              "accountUuid": "acct-other", "subscriptionType": "pro"})

    ac._write_claude_code_credentials("sk-ant-oat01-new", "rt-new", 5, spent_refresh_token="rt-keychain-login")

    assert _read_oauth(claude_dir) == {"accessToken": "sk-ant-oat01-new", "refreshToken": "rt-new", "expiresAt": 5}


@pytest.mark.parametrize("expires_in", ["3600", None, -5, 1e400])
def test_a_corrupt_expires_in_from_the_endpoint_falls_back_to_an_hour(token_endpoint, expires_in):
    token_endpoint["response"] = {"access_token": "a", "refresh_token": "r", "expires_in": expires_in}

    state = ac.refresh_anthropic_oauth_pure("rt")

    assert isinstance(state["expires_at_ms"], int)
    assert 3500_000 < state["expires_at_ms"] - time.time() * 1000 <= 3600_000


@pytest.mark.platforms("macos")
@pytest.mark.allow_macos_keychain
def test_an_oversized_keychain_item_is_never_spent(monkeypatch, token_endpoint):
    """#123184: a Keychain item too big for one ``security -i`` line could not take the rotation, so the
    refresh must not POST (spending the token would sign Claude Code out) and nothing is written."""
    item = ("bob", {"claudeAiOauth": {"accessToken": "A0", "refreshToken": "R0"},
                    "mcpOAuth": {f"srv-{i}": {"t": "x" * 40} for i in range(60)}})
    monkeypatch.setattr(ac, "_find_claude_code_keychain_item", lambda: item)
    run = MagicMock(return_value=MagicMock(returncode=0))
    monkeypatch.setattr(subprocess, "run", run)
    token_endpoint["response"] = {"access_token": "A1", "refresh_token": "R1", "expires_in": 3600}

    with pytest.raises(ValueError, match="Keychain"):
        ac.refresh_anthropic_oauth_pure("R0")
    assert token_endpoint["posts"] == 0
    run.assert_not_called()

    small = ("bob", {"claudeAiOauth": {"accessToken": "A0", "refreshToken": "R0"}})
    monkeypatch.setattr(ac, "_find_claude_code_keychain_item", lambda: small)
    assert ac.refresh_anthropic_oauth_pure("R0")["access_token"] == "A1"
