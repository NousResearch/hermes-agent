"""Tests for the optional HERMES_AGENT_PASSWORD gateway gate.

Remote (non-loopback) callers must present the password; loopback keeps the
legacy session-token flow and also accepts the password. Gated (OAuth) binds
are untouched -- the OAuth gate stays authoritative. With the env var unset
the legacy behavior is preserved.

These exercise the auth middleware at the unit level with a stub request; the
real token helpers are patched only to prove that the session token is *not*
accepted on the remote side in password mode.
"""

import asyncio
from types import SimpleNamespace

import pytest

from hermes_cli import web_server

PASSWORD = "test-agent-password"


class _Req:
    def __init__(self, host, headers=None, path="/api/x"):
        self.client = SimpleNamespace(host=host)
        self.headers = headers or {}
        self.url = SimpleNamespace(path=path)
        self.app = SimpleNamespace(state=SimpleNamespace(auth_required=False))
        self.state = SimpleNamespace(token_authenticated=False, native_http_principal=None)


def _run(req):
    calls = []

    async def call_next(request):
        calls.append(request)
        return "OK"

    result = asyncio.run(web_server.auth_middleware(req, call_next))
    return result, calls


def _set_password(monkeypatch, value=PASSWORD):
    monkeypatch.setattr(web_server, "_AGENT_PASSWORD", value)


def _patch_tokens(monkeypatch, session_valid=False, query_valid=False):
    monkeypatch.setattr(web_server, "_has_valid_session_token", lambda req: session_valid)
    monkeypatch.setattr(web_server, "_has_valid_query_token", lambda req, path: query_valid)


def _unauthorized(result):
    return getattr(result, "status_code", None) == 401


def test_remote_password_accepted(monkeypatch):
    _set_password(monkeypatch)
    result, calls = _run(_Req("203.0.113.9", {"X-Agent-Password": PASSWORD}))
    assert result == "OK" and calls


def test_remote_password_via_session_header_accepted(monkeypatch):
    _set_password(monkeypatch)
    result, calls = _run(
        _Req("203.0.113.9", {"X-Hermes-Session-Token": PASSWORD})
    )
    assert result == "OK" and calls


def test_remote_wrong_password_rejected(monkeypatch):
    _set_password(monkeypatch)
    result, calls = _run(_Req("203.0.113.9", {"X-Agent-Password": "wrong"}))
    assert _unauthorized(result) and not calls


def test_remote_legacy_token_rejected_in_password_mode(monkeypatch):
    _set_password(monkeypatch)
    # Even a valid session token must not bypass the remote password gate.
    _patch_tokens(monkeypatch, session_valid=True)
    result, calls = _run(
        _Req("203.0.113.9", {"X-Hermes-Session-Token": web_server._SESSION_TOKEN})
    )
    assert _unauthorized(result) and not calls


def test_loopback_password_accepted(monkeypatch):
    _set_password(monkeypatch)
    _patch_tokens(monkeypatch)
    result, calls = _run(_Req("127.0.0.1", {"X-Agent-Password": PASSWORD}))
    assert result == "OK" and calls


def test_loopback_session_token_still_accepted(monkeypatch):
    _set_password(monkeypatch)
    _patch_tokens(monkeypatch, session_valid=True)
    result, calls = _run(_Req("127.0.0.1", {"X-Hermes-Session-Token": web_server._SESSION_TOKEN}))
    assert result == "OK" and calls


def test_legacy_behaviour_without_password(monkeypatch):
    _set_password(monkeypatch, None)
    _patch_tokens(monkeypatch, session_valid=True)
    result, calls = _run(_Req("203.0.113.9", {"X-Hermes-Session-Token": web_server._SESSION_TOKEN}))
    assert result == "OK" and calls