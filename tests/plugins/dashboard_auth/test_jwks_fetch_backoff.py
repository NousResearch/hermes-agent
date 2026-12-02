"""#160843 — a JWKS fetch that fails is not repeated on every request.

PyJWKClient caches only a successful key fetch, so while a firewall refused the Portal's
``/.well-known/jwks.json`` every bearer request fetched it again (about 1,200 refused lookups in
40 minutes in the report), which keeps such a block in place. Real ``NousDashboardAuthProvider``
against a real local HTTP JWKS endpoint that answers 403, then recovers.
"""
from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm

import plugins.dashboard_auth._shared as shared
import plugins.dashboard_auth.nous as nous_plugin
from hermes_cli.dashboard_auth import ProviderError

_INSTANCE = "backoff-instance"
_KID = "portal-k1"


@contextmanager
def _portal():
    """A Portal JWKS endpoint whose answer the test flips; yields ``(url, state)``."""
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = {**json.loads(RSAAlgorithm.to_jwk(private.public_key())), "kid": _KID, "use": "sig", "alg": "RS256"}
    state = {"blocked": True, "hits": 0, "private": private}

    class _H(BaseHTTPRequestHandler):
        def do_GET(self):
            state["hits"] += 1
            body = b'{"error":"denied"}' if state["blocked"] else json.dumps({"keys": [jwk]}).encode()
            self.send_response(403 if state["blocked"] else 200)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}", state
    finally:
        srv.shutdown()
        srv.server_close()


def _mint(url: str, private) -> str:
    now = int(time.time())
    claims = {"iss": url, "aud": f"agent:{_INSTANCE}", "sub": "usr_abc", "iat": now, "exp": now + 900,
              "oauth_contract_version": 1, "scope": "agent_dashboard:access"}
    return jwt.encode(claims, private, algorithm="RS256", headers={"kid": _KID})


def test_refused_jwks_is_fetched_once_per_backoff_window_then_recovers(monkeypatch):
    # The back-off reads its own clock; the test moves it instead of waiting, so a slow runner
    # cannot let the window lapse between checks.
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(shared, "time", SimpleNamespace(monotonic=lambda: clock.now), raising=False)
    with _portal() as (url, state):
        provider = nous_plugin.NousDashboardAuthProvider(client_id=f"agent:{_INSTANCE}", portal_url=url)
        token = _mint(url, state["private"])
        for _ in range(8):
            with pytest.raises(ProviderError):
                provider.verify_session(access_token=token)
        assert state["hits"] == 1

        state["blocked"] = False
        clock.now += 29
        with pytest.raises(ProviderError):
            provider.verify_session(access_token=token)
        assert state["hits"] == 1

        clock.now += 2
        session = provider.verify_session(access_token=token)
        assert session is not None and session.user_id == "usr_abc"
        assert state["hits"] == 2
