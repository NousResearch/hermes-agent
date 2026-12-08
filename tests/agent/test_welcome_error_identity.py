"""The anonymous UI is a property of the request credential, not a free model or host (#111970)."""

from types import SimpleNamespace

import pytest

from agent.error_classifier import classify_api_error
from tests.hermes_cli.anon_portal import make_jwt
from agent.error_surface import build_error_surface_from_result
from agent.turn_recovery import max_retries_exhausted_result, nonretryable_client_error_result

WELCOME = "https://welcome-api.nousresearch.com/v1"
NAMED = "https://inference-api.nousresearch.com/v1"


def agent_for(api_key, base_url):
    return SimpleNamespace(
        provider="nous", api_key=api_key, base_url=base_url, model="stepfun/step-3.7-flash:free",
        log_prefix="", _rate_limit_state=None, _has_pending_fallback=lambda: False,
        _dump_api_request_debug=lambda *a, **kw: None, _flush_status_buffer=lambda: None,
        _summarize_api_error=lambda e: str(e), _emit_status=lambda *a, **kw: None,
        _persist_session=lambda *a, **kw: None, _plines=lambda *a, **kw: None, _vprint=lambda *a, **kw: None,
        _buffer_status=lambda *a, **kw: None, _buffer_vprint=lambda *a, **kw: None,
        _emit_diagnostic_status=lambda *a, **kw: None, _buffer_diagnostic_status=lambda *a, **kw: None,
        _try_activate_fallback=lambda: False,
    )


@pytest.mark.parametrize("api_key", [make_jwt(account_tier="free", client_id="hermes-cli"), "sk-named"],
                         ids=["named-free", "api-key"])
@pytest.mark.parametrize("base_url", [NAMED, WELCOME])
@pytest.mark.parametrize("case", ["rate_limited", "model_not_free", "403"])
def test_named_errors_do_not_offer_anonymous_recovery(api_key, base_url, case):
    """A shared fairshare body or wrong welcome URL cannot establish anonymous identity."""
    status = 403 if case == "403" else 429
    message = ("You tried to access something that you don't have permissions for." if case == "403"
               else "The service refused this request.")
    body = {"status": status, "message": message, "reason": case, "retry_after": 158}
    error = Exception(message)
    error.status_code, error.body = status, body
    agent = agent_for(api_key, base_url)
    classified = classify_api_error(error, provider="nous", model=agent.model, base_url=base_url, api_key=api_key)
    common = dict(api_kwargs=None, api_messages=[], messages=[], conversation_history=[],
                  api_call_count=1, approx_tokens=10, provider="nous", base_url=base_url, model=agent.model)
    if status == 403:
        result = nonretryable_client_error_result(agent, error, classified, status_code=status, **common)
    else:
        result = max_retries_exhausted_result(agent, error, classified, attempts=3,
                                             is_rate_limited=status == 429, error_msg=message, **common)
    assert "welcome_refusal" not in classified.error_context
    assert "welcome_route" not in classified.error_context
    assert "free_tier" not in result
    surface = build_error_surface_from_result(result, provider="nous", model=agent.model)
    assert surface["code"] == {403: "provider_policy_blocked", 429: "rate_limit"}[status]  # a Nous 403 never judges the sign-in
    assert "without signing in" not in result["final_response"]


def guard_for(agent):
    from agent.turn_api_call import nous_rate_limit_guard
    return nous_rate_limit_guard(
        agent, _retry=None, api_messages=[], messages=[], conversation_history=[],
        active_system_prompt="system", retry_count=0, compression_attempts=0, api_call_count=0,
    )


def test_signing_in_does_not_inherit_anonymous_cooldown(tmp_path, monkeypatch):
    from agent.agent_runtime_helpers import extract_api_error_context
    from agent.nous_rate_guard import clear_nous_rate_limit, nous_rate_limit_remaining, record_nous_rate_limit
    from agent.turn_recovery import _is_genuine_nous_rate_limit

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    guest = agent_for(make_jwt(), WELCOME)
    error = Exception("refused")
    error.status_code = 429
    error.body = {"status": 429, "message": "refused", "reason": "rate_limited", "retry_after": 600}
    classified = classify_api_error(error, provider="nous", base_url=WELCOME, api_key=guest.api_key)
    assert _is_genuine_nous_rate_limit(guest, error, extract_api_error_context(error), classified)
    blocked = guard_for(guest)
    assert blocked.action == "return"
    assert build_error_surface_from_result(blocked.result)["code"] == "free_tier_rate_limited"

    # Keep the old welcome URL deliberately: the changed credential owns the boundary.
    guest.api_key = make_jwt(account_tier="free", client_id="hermes-cli")
    assert guard_for(guest).action == "fallthrough"
    record_nous_rate_limit(headers={"retry-after": "300"})
    named_blocked = guard_for(guest)
    assert named_blocked.action == "return"
    assert "free_tier" not in named_blocked.result
    clear_nous_rate_limit()
    assert nous_rate_limit_remaining() is None
    assert nous_rate_limit_remaining(anonymous=True) > 0


def _quota_429(agent, *, exhausted=True):
    from agent.agent_runtime_helpers import extract_api_error_context
    from agent.turn_recovery import _is_genuine_nous_rate_limit

    error = Exception("rate limit")
    error.status_code = 429
    error.response = SimpleNamespace(headers={
        "x-ratelimit-remaining-tokens-1h": "0" if exhausted else "800",
        "x-ratelimit-reset-tokens-1h": "600",
        "x-ratelimit-remaining-requests": "80", "x-ratelimit-reset-requests": "12",
    })
    classified = classify_api_error(error, provider=agent.provider, base_url=agent.base_url, api_key=agent.api_key)
    return _is_genuine_nous_rate_limit(agent, error, extract_api_error_context(error), classified)


def test_free_model_limit_pins_the_subscription_and_clears_only_on_its_upgrade(monkeypatch):
    import time
    from agent.subscription_view import build_subscription_state

    # An account with no subscription is Free even if the picker only lists paid plans.
    payload = {"org": {"id": "org_acme"}, "current": None,
               "tiers": [{"tierId": "plus", "tierOrder": 1, "name": "Plus", "dollarsPerMonthDisplay": "20"}]}
    monkeypatch.setattr("hermes_cli.nous_billing.get_subscription_state", lambda **_: payload)
    agent = agent_for(make_jwt(account_tier="free", client_id="hermes-cli", org_id="org_acme"), NAMED)
    assert not _quota_429(agent, exhausted=False)  # upstream capacity
    assert guard_for(agent).action == "fallthrough"
    now = time.time()
    assert _quota_429(agent)
    surface = build_error_surface_from_result(guard_for(agent).result)
    assert surface["code"] == "free_plan_limit"
    assert surface["resets_at"] == pytest.approx(now + 600, abs=2)
    assert surface["org_id"] == "org_acme" and surface["billing_url"].endswith("/manage-subscription?org_id=org_acme")
    # Another key cannot inherit the upgrade offer; returning without purchase cannot clear it.
    other = agent_for("opaque-key", NAMED)
    assert build_error_surface_from_result(guard_for(other).result)["code"] == "rate_limit"
    build_subscription_state()
    assert guard_for(agent).action == "return"
    payload["current"] = {"tierId": "plus"}
    build_subscription_state()
    assert guard_for(agent).action == "fallthrough"  # the retained agent still has yesterday's JWT


@pytest.mark.parametrize("plan,org,model", [
    ("mid", "org_acme", "model:free"), ("free", "other-org", "model:free"), ("free", "org_acme", "paid-model"),
])
def test_other_org_paid_subscription_or_paid_model_keeps_account_limit(plan, org, model, monkeypatch):
    from agent.subscription_view import build_subscription_state

    monkeypatch.setenv("HERMES_DEV_SUBSCRIPTION_FIXTURE", plan)
    agent = agent_for(make_jwt(account_tier="free", client_id="hermes-cli", org_id=org), NAMED)
    agent.model = model
    assert _quota_429(agent)
    build_subscription_state()
    assert build_error_surface_from_result(guard_for(agent).result)["code"] == "rate_limit"


def test_auxiliary_anonymous_cooldown_does_not_outlive_signing_in(tmp_path, monkeypatch):
    """An anonymous cooldown marks the provider unhealthy only briefly: a named sign-in
    mid-cooldown must not inherit the anonymous allowance's wait."""
    import agent.auxiliary_client as aux
    from agent.nous_rate_guard import record_nous_rate_limit

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    record_nous_rate_limit(headers={"retry-after": "600"}, anonymous=True)
    runtime = [make_jwt(), WELCOME]
    monkeypatch.setattr(aux, "_read_nous_auth", dict)
    monkeypatch.setattr(aux, "_resolve_nous_runtime_api", lambda **kw: tuple(runtime))
    unhealthy = []
    monkeypatch.setattr(aux, "_mark_provider_unhealthy", lambda *a, **kw: unhealthy.append(kw.get("ttl")))
    client = object()
    monkeypatch.setattr(aux, "_create_openai_client", lambda **kw: client)
    monkeypatch.setattr(aux, "_aux_probe_active", lambda: True)
    assert aux._try_nous() == (None, None)
    assert unhealthy and all(ttl <= 60 for ttl in unhealthy)
    runtime[:] = [make_jwt(account_tier="free", client_id="hermes-cli"), NAMED]
    assert aux._try_nous()[0] is client


@pytest.mark.parametrize("tier", ["anonymous", "free"])
def test_401_diagnostics_follow_request_identity_on_welcome_host(tier, capsys, monkeypatch):
    import agent.conversation_loop as loop
    from agent.turn_recovery import _print_nous_401_diagnostics

    monkeypatch.setattr(loop, "_print_nous_entitlement_guidance", lambda *a: False)
    _print_nous_401_diagnostics(agent_for(make_jwt(account_tier=tier), WELCOME), Exception("unauthorized"))
    output = capsys.readouterr().out
    assert ("Hermes couldn't start a new one" in output) == (tier == "anonymous")
    assert ("hermes auth add nous" in output) == (tier != "anonymous")


def test_anonymous_claim_does_not_classify_other_providers_as_nous():
    error = Exception("refused")
    error.status_code = 429
    error.body = {"reason": "rate_limited", "retry_after": 600}
    classified = classify_api_error(error, provider="custom", api_key=make_jwt(), base_url=WELCOME)
    assert "welcome_refusal" not in classified.error_context


def test_named_account_on_welcome_host_gets_reconnect_copy_without_signin_card():
    """The gateway's mirror 400 keeps its reconnect copy for a signed-in user; the sign-in card would
    ask for a sign-in that already happened."""
    message = "This endpoint serves anonymous Hermes Agent accounts only. Use https://inference-api.nousresearch.com with your API key or signed-in account."
    error = Exception(message)
    error.status_code, error.body = 400, {"status": 400, "message": message}
    agent = agent_for(make_jwt(account_tier="free", client_id="hermes-cli"), WELCOME)
    classified = classify_api_error(error, provider="nous", model=agent.model, base_url=WELCOME, api_key=agent.api_key)
    result = nonretryable_client_error_result(
        agent, error, classified, status_code=400, api_kwargs=None, api_messages=[], messages=[],
        conversation_history=[], api_call_count=1, approx_tokens=10, provider="nous", base_url=WELCOME, model=agent.model)
    assert "needs to reconnect" in result["final_response"]
    assert "free_tier" not in result
    assert "sign in" not in result["final_response"].lower()


def test_escaped_exception_surface_keeps_the_anonymous_verdict():
    """The desktop's escaped-exception card classifies with the request credential too."""
    from agent.error_surface import build_error_surface_from_exception
    error = Exception("refused")
    error.status_code = 429
    error.body = {"status": 429, "message": "refused", "reason": "model_not_free", "alternates": ["nous/welcome"]}
    anonymous = build_error_surface_from_exception(error, provider="nous", model="gpt-5", api_key=make_jwt())
    named = build_error_surface_from_exception(error, provider="nous", model="gpt-5", api_key=make_jwt(account_tier="free"))
    assert anonymous["retryable"] is False
    assert named["retryable"] is True
