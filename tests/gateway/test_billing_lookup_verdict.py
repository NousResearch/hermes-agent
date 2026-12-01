"""Every ``/billing`` command reads one lookup verdict: a refused credential → sign in again, an outage → retry.

Drives the real lookups (auth store → token refresh → portal HTTP) against a loopback portal, so the
classification is exercised where each failure is actually caught, not stubbed.
"""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agent.i18n import t
from tests.agent.test_credits_view import _make_gateway_stub
from tests.fakes.providers.catalog_oauth import make_jwt

_ACCOUNT = {"user": {"email": "alice@example.test"}, "organisation": {"id": "org_me", "name": "Alice", "slug": "alice"},
            "paid_service_access": {"allowed": True, "purchased_credits_remaining": 12.34, "total_usable_credits": 12.34}}
_PLAN = {"context": "personal", "org": {"id": "org_me", "name": "Alice", "role": "OWNER"}, "canChangePlan": True,
         "current": None, "tiers": [], "portalUrl": "/billing"}

# case → (token expired?, /api/oauth/token answer, account + subscription answer); None = no auth store.
_CASES = {
    "ok": (False, None, None),
    "revoked_401": (False, None, (401, {"error": "session_revoked", "message": "Session revoked"})),
    "endpoint_503": (False, None, (503, {"error": "service_unavailable"})),
    "refresh_503": (True, (503, {"error": "temporarily_unavailable"}), None),
    "logged_out": None,
}


class _Portal:
    def __init__(self, token_answer, endpoint_answer):
        portal = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_a):
                pass

            def _send(self, status, payload):
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = self.path.split("?")[0]
                ok = {"/api/oauth/account": _ACCOUNT, "/api/billing/subscription": _PLAN}.get(path)
                if ok is None:
                    self._send(404, {"error": "not_found"})
                else:
                    self._send(*(portal.endpoint_answer or (200, ok)))

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self._send(*(portal.token_answer or (400, {"error": "invalid_grant"})))

        self.token_answer, self.endpoint_answer = token_answer, endpoint_answer
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.origin = f"http://127.0.0.1:{self.server.server_address[1]}"


class _Event:
    def __init__(self, args: str):
        self._args = args

    def get_command_args(self) -> str:
        return self._args


def _write_auth(home, origin, *, expired: bool) -> None:
    ttl = -600 if expired else 3600
    state = {"portal_base_url": origin, "inference_base_url": "https://inference-api.nousresearch.com/v1",
             "client_id": "hermes-cli", "token_type": "Bearer", "scope": "inference:invoke",
             "access_token": make_jwt("verdict", ttl_s=ttl), "refresh_token": "rt-verdict",
             "obtained_at": "2026-11-28T00:00:00+00:00", "expires_in": ttl,
             "expires_at": "2000-01-01T00:00:00+00:00" if expired else "2099-01-01T00:00:00+00:00",
             "agent_key": None, "agent_key_id": None, "agent_key_expires_at": None, "agent_key_expires_in": None,
             "agent_key_reused": None, "agent_key_obtained_at": None}
    (home / "auth.json").write_text(json.dumps({"version": 1, "active_provider": "nous", "providers": {"nous": state}}))


@pytest.mark.parametrize("command", ["", "topup", "upgrade"])
@pytest.mark.parametrize("case", list(_CASES))
def test_every_billing_command_reads_one_lookup_verdict(case, command, tmp_path, monkeypatch):
    spec = _CASES[case]
    expired, token_answer, endpoint_answer = spec or (False, None, None)
    portal = _Portal(token_answer, endpoint_answer)
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_PORTAL_BASE_URL", portal.origin)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.delenv("HERMES_DEV_SUBSCRIPTION_FIXTURE", raising=False)
    monkeypatch.delenv("HERMES_DEV_BILLING_FIXTURE", raising=False)
    (home / ".env").write_text(f"HERMES_PORTAL_BASE_URL={portal.origin}\n")
    if spec is not None:
        _write_auth(home, portal.origin, expired=expired)
    from hermes_cli import nous_account, nous_billing
    nous_account.reset_nous_portal_account_info_cache()
    nous_billing._token_cache.clear()
    try:
        reply = asyncio.run(_make_gateway_stub()._handle_billing_command(_Event(command)))
    finally:
        portal.server.shutdown()

    unreachable, signed_out = t("gateway.topup.billing_unreachable"), t("gateway.credits.not_logged_in")
    expected = {"revoked_401": signed_out, "logged_out": signed_out,
                "endpoint_503": unreachable, "refresh_503": unreachable}.get(case)
    if expected is None:  # ok: the real balance or plan link, never a failure line
        assert reply not in (unreachable, signed_out)
        assert ("manage-subscription?org_id=org_me" if command == "upgrade" else "$12.34") in reply
    else:
        assert reply == expected
