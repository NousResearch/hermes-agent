"""``billing.route_policies``: the Desktop Billing page's per-account overage policy, through the real
dispatcher (the contract is enforced under test isolation)."""

from __future__ import annotations

import json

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
