"""``billing.route_policies``: the Desktop Billing page's per-account overage policy, through the real
dispatcher (the contract is enforced under test isolation)."""

from __future__ import annotations

import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import tui_gateway.server as srv
from hermes_constants import get_hermes_home

_OAUTH = "sk-ant-oat01-test-not-a-real-token"
_OR_KEY = "sk-or-v1-test-not-a-real-key"


def test_route_policies_name_who_enforces_each_limit_and_never_guess_a_cap(monkeypatch):
    home = get_hermes_home()
    (home / "config.yaml").write_text(
        "model: {provider: anthropic, default: claude-sonnet-4-6}\n"
        "delegation: {provider: nous, model: hermes-4-405b}\n"
        "fallback_providers:\n"
        "  - {provider: openrouter, model: openai/gpt-5.5}\n"
        "  - {provider: custom, model: qwen3-coder, base_url: 'http://127.0.0.1:8099/v1'}\n", encoding="utf-8")
    for key, value in {"ANTHROPIC_TOKEN": _OAUTH, "OPENROUTER_API_KEY": _OR_KEY}.items():
        monkeypatch.setenv(key, value)

    resp = srv.handle_request({"id": "r", "method": "billing.route_policies", "params": {}})
    result = resp["result"]
    assert result["ok"] is True and result["acceptance_required"] is False
    routes = {r["role"]: r for r in result["routes"]}
    seat, nous, metered, local = routes["primary"], routes["worker"], routes["fallback 1"], routes["fallback 2"]
    # An external plan seat: the vendor enforces it and decides overage; only its own page changes that.
    assert (seat["enforced_by"], seat["extra_usage"], seat["cap"]) == ("vendor_plan", "vendor_setting", "unknown")
    assert seat["vendor_url"].startswith("https://claude.ai/")
    # The Nous allowance: Keep going on credits decides, its billing bounds the cap, a reset keeps the model.
    assert (nous["enforced_by"], nous["extra_usage"], nous["at_reset"]) == ("nous_account", "keep_going_setting",
                                                                           "same_model")
    # Per token: no allowance and a cap Hermes cannot see is unknown, never "unlimited".
    assert (metered["extra_usage"], metered["cap"]) == ("always_billed", "unknown")
    assert (local["billing"], local["cap"], local["vendor_url"]) == ("free", "not_billed", "")
    assert result["paid_crossing"] == "fallback 1"
    assert not any(secret in json.dumps(result) for secret in (_OAUTH, _OR_KEY))


def test_only_the_profiles_own_nous_login_is_matched_to_its_billing_state():
    """billing.state (Keep going on credits, monthly cap) is this profile's Nous login; another Nous payer is not it."""
    home = get_hermes_home()
    (home / "auth.json").write_text(json.dumps({"version": 1, "active_provider": "nous", "providers": {"nous": {
        "refresh_token": "rt-test-not-real", "inference_base_url": "https://inference-api.nousresearch.com/v1"}}}),
        encoding="utf-8")
    (home / "config.yaml").write_text(
        "model: {provider: nous, default: hermes-4-405b}\n"
        "fallback_providers:\n  - {provider: nous, model: hermes-4-70b, api_key: sk-other-nous-test-key}\n",
        encoding="utf-8")

    routes = srv.handle_request({"id": "r", "method": "billing.route_policies", "params": {}})["result"]["routes"]
    assert {r["role"]: r["profile_nous_account"] for r in routes} == {
        "primary": True, "worker": True, "fallback 1": False}


def _jwt(sub: str) -> str:
    enc = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()
    return f"{enc({'alg': 'none'})}.{enc({'sub': sub, 'scope': 'inference:invoke', 'exp': int(time.time()) + 86400})}.x"


def test_signing_into_another_nous_account_changes_the_payer_and_the_billing_it_reads():
    """Two FAKE accounts on a loopback portal: after this profile signs into B, the preview names another payer
    and billing.state reads B (Keep going off, no cap reported), never A's cached answer."""
    tokens = {"A": _jwt("acct-A"), "B": _jwt("acct-B")}
    states = {tokens["A"]: {"keepGoingOnCredits": {"enabled": True}, "monthlyCap": {"limitUsd": "50"}},
              tokens["B"]: {"keepGoingOnCredits": {"enabled": False}}}

    class Portal(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = states.get(self.headers.get("Authorization", "").removeprefix("Bearer "))
            self.send_response(200 if body else 404)
            self.end_headers()
            self.wfile.write(json.dumps({"org": {"id": "o", "role": "OWNER"}, **(body or {})}).encode())

    portal = HTTPServer(("127.0.0.1", 0), Portal)
    threading.Thread(target=portal.serve_forever, daemon=True).start()
    home = get_hermes_home()
    (home / "config.yaml").write_text("model: {provider: nous, default: hermes-4-405b}\n", encoding="utf-8")
    expires = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 86400))

    def sign_in(acct):
        (home / "auth.json").write_text(json.dumps({"version": 1, "active_provider": "nous", "providers": {"nous": {
            "access_token": tokens[acct], "refresh_token": f"rt-{acct}", "scope": "inference:invoke",
            "expires_at": expires, "portal_base_url": f"http://127.0.0.1:{portal.server_port}"}}}), encoding="utf-8")
        policies = srv.handle_request({"id": "r", "method": "billing.route_policies", "params": {}})["result"]
        state = srv.handle_request({"id": "s", "method": "billing.state", "params": {}})["result"]
        return policies["fingerprint"], state.get("data", state)

    try:
        fp_a, state_a = sign_in("A")
        fp_b, state_b = sign_in("B")
    finally:
        portal.shutdown()
    assert fp_a != fp_b
    assert (state_a["keep_going_on_credits"], state_a["monthly_cap"]["limit_usd"]) == (True, "50")
    assert (state_b["keep_going_on_credits"], state_b["monthly_cap"]) == (False, None)
