"""A transient OAuth token-endpoint failure keeps the sign-in and is never reported as a logout.

The refresh POST of an expired pooled Anthropic login hit a token endpoint answering 503. The pool
benched the only credential like an unknown failure, and resolution then said "No Anthropic
credentials found. Run 'hermes auth add anthropic'", which also made cron's preflight skip the
job as "provider credential missing". The endpoint here is a real loopback HTTP server.
"""

from __future__ import annotations

import base64
import http.server
import json
import threading
import time

import pytest

from hermes_cli.auth import AuthError


@pytest.fixture
def token_endpoint(monkeypatch):
    """Loopback OAuth token endpoint: ``state["answer"]`` until ``state["ok"]`` is set, then a fresh token pair."""
    state = {"ok": False, "hits": 0, "answer": (503, {"error": "overloaded"})}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            state["hits"] += 1
            if state["ok"]:
                body = json.dumps({"access_token": "sk-ant-oat01-fresh", "refresh_token": "rt-2",
                                   "expires_in": 3600}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            status, body = state["answer"]
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{server.server_port}/v1/oauth/token"
    monkeypatch.setattr("agent.anthropic_credentials._OAUTH_TOKEN_URLS", [state["url"]])
    yield state
    server.shutdown()


@pytest.fixture
def expired_anthropic_login(tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for var in ("ANTHROPIC_TOKEN", "ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    (home / "config.yaml").write_text("auth:\n  adopt_external_logins: false\n", encoding="utf-8")
    monkeypatch.setattr("agent.anthropic_credentials.read_claude_code_credentials", lambda *a, **k: None)
    from agent.credential_pool import write_credential_pool
    write_credential_pool("anthropic", [dict(
        id="abc12345", label="work", auth_type="oauth", priority=0, source="manual:hermes_pkce",
        access_token="sk-ant-oat01-old", refresh_token="rt-1", expires_at_ms=int(time.time() * 1000) - 1000)])
    return home


@pytest.fixture
def legacy_host_404(token_endpoint, monkeypatch):
    """The second host of the real endpoint list, which answers 404."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_error(404)

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr("agent.anthropic_credentials._OAUTH_TOKEN_URLS",
                        [token_endpoint["url"], f"http://127.0.0.1:{server.server_port}/v1/oauth/token"])
    yield
    server.shutdown()


def test_token_endpoint_503_is_a_retryable_outage_not_a_logout(
        token_endpoint, legacy_host_404, expired_anthropic_login):
    from cron.scheduler_preflight import _preflight_check_provider_key
    from hermes_cli.runtime_provider import resolve_runtime_provider

    with pytest.raises(AuthError) as info:
        resolve_runtime_provider(requested="anthropic")

    assert token_endpoint["hits"] == 1
    assert info.value.retryable is True and not info.value.relogin_required
    assert "temporarily unavailable (HTTP 503)" in str(info.value)
    assert "hermes auth add" not in str(info.value)
    # An overnight cron job is not refused as "provider credential missing" on the blip.
    assert _preflight_check_provider_key({"id": "j1", "provider": "anthropic", "model": "claude-sonnet-4-5"}, {}) is None


def test_local_dns_backoff_is_not_a_server_retry_hint(expired_anthropic_login, monkeypatch):
    import socket
    import urllib.error
    from unittest.mock import Mock

    from agent.credential_pool_refresh_failure import TRANSIENT_REFRESH_BENCH_SECONDS
    from hermes_cli.model_switch_providers import temporary_provider_failure
    from hermes_cli.runtime_provider import resolve_runtime_provider

    offline = Mock(side_effect=urllib.error.URLError(socket.gaierror("DNS unavailable")))
    monkeypatch.setattr("urllib.request.urlopen", offline)
    for _ in range(2):
        with pytest.raises(AuthError) as error:
            resolve_runtime_provider(requested="anthropic")
        assert error.value.retry_after == TRANSIENT_REFRESH_BENCH_SECONDS  # internal backoff only
        message = temporary_provider_failure(error.value)
        assert "network error" in message and "retry" in message.lower()
        assert f"{TRANSIENT_REFRESH_BENCH_SECONDS}s" not in message
    assert offline.called


def _expired_jwt() -> str:
    def part(data):
        return base64.urlsafe_b64encode(json.dumps(data).encode()).decode().rstrip("=")
    return f"{part({'alg': 'none'})}.{part({'exp': int(time.time()) - 60})}.sig"


@pytest.mark.parametrize("answer", [(503, {"error": "overloaded"}), (400, {"error": "invalid_grant"})],
                         ids=["outage", "revoked"])
def test_pool_only_codex_login_separates_an_outage_from_a_revoked_grant(
        answer, token_endpoint, expired_anthropic_login, monkeypatch):
    """``hermes auth add openai-codex`` keeps its login in the pool alone: benched by an outage, it
    read as no login at all. A revoked grant still asks for one."""
    from agent.credential_pool import write_credential_pool
    from hermes_cli.runtime_provider import resolve_runtime_provider

    token_endpoint["answer"] = answer
    monkeypatch.setattr("hermes_cli.auth_codex.CODEX_OAUTH_TOKEN_URL", token_endpoint["url"])
    monkeypatch.setattr("hermes_cli.auth_codex._recover_codex_tokens_from_cli", lambda *a, **k: None)
    write_credential_pool("openai-codex", [dict(
        id="cdx12345", label="work", auth_type="oauth", priority=0, source="manual:device_code",
        access_token=_expired_jwt(), refresh_token="rt-1")])

    with pytest.raises(AuthError) as info:
        resolve_runtime_provider(requested="openai-codex")

    assert token_endpoint["hits"] == 1
    outage = answer[0] == 503
    assert (info.value.retryable is True, info.value.relogin_required) == (outage, not outage)
    assert ("your sign-in is kept" in str(info.value)) is outage
