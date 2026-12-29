"""Terminal failed-turn results carry a specific ``failure_reason`` and plain-language chat
copy on every surface (the CLI-only 💡 hints used to be the only place with a next step).

Behaviour contracts, not snapshots: each test asserts the relationship between a result
and what ``agent/error_surface.py`` derives from it, plus the presence of the exact command
the user is told to run.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.error_classifier import classify_api_error
from agent.error_surface import LAYER_GATEWAY, LAYER_PROVIDER, build_error_surface_from_result
from agent.turn_loop_errors import handle_outer_loop_error
from agent.turn_recovery import max_retries_exhausted_result, nonretryable_client_error_result
from agent.turn_failure_copy import SITE_FAILURE_CODES
from agent.turn_response_check import retry_invalid_response


class _Agent:
    log_prefix = ""
    verbose = False
    verbose_logging = False
    provider = "openrouter"
    model = "gpt-5-turbo"
    base_url = "https://openrouter.ai/api/v1"
    max_iterations = 30
    suppress_status_output = True
    _fallback_chain = ()
    _fallback_index = 0

    def _summarize_api_error(self, error):
        return str(error)

    def _clean_error_message(self, msg):
        return msg

    def _has_pending_fallback(self):
        return False

    def _try_activate_fallback(self):
        return False

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


class _Http(Exception):
    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code


def _nonretryable(status, message, provider="openrouter", model="gpt-5-turbo", agent=None):
    error = _Http(status, message)
    classified = classify_api_error(error, provider=provider, model=model)
    return nonretryable_client_error_result(
        agent or _Agent(), error, classified, status_code=status, api_kwargs=None, api_messages=[], messages=[],
        conversation_history=None, api_call_count=1, approx_tokens=10, provider=provider,
        base_url="https://openrouter.ai/api/v1", model=model,
    )


def test_model_not_found_chat_text_points_at_model_picker_not_http():
    result = _nonretryable(404, "HTTP 404: The model `gpt-5-turbo` does not exist")
    text = result["final_response"]
    assert "/model" in text and "gpt-5-turbo" in text
    assert not text.startswith("HTTP")
    assert result["failure_reason"] == "model_not_found"
    assert build_error_surface_from_result(result, provider="openrouter")["retryable"] is False




def test_oauth_rejection_chat_text_names_the_provider_slug_and_the_failing_profile(tmp_path, monkeypatch):
    """A revoked Codex grant must send the user to THAT profile's own sign-in (profiles are
    islands, 93889b770da) and put the provider slug in the text the goal judge reads (#114012)."""
    profile_home = tmp_path / ".hermes" / "profiles" / "codex"
    profile_home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    hints = []

    class _Recorder(_Agent):
        def _vprint(self, msg, **_kw):
            hints.append(msg)

    result = _nonretryable(
        401, "HTTP 401: Encountered invalidated oauth token for user, failing request (code: token_revoked)",
        provider="openai-codex", model="gpt-5.6-sol", agent=_Recorder(),
    )
    text = result["final_response"]
    assert "`hermes -p codex auth add openai-codex --type oauth`" in text
    assert "<provider>" not in text
    assert "token_revoked" in text  # the raw error survives for the judge to quote
    # The CLI 💡 hint names the same command; it no longer sends the user to a bare `hermes auth`.
    cli_hint = "\n".join(hints)
    assert "`hermes -p codex auth add openai-codex --type oauth`" in cli_hint, cli_hint
    assert "`hermes auth`" not in cli_hint, cli_hint


def test_max_retries_exhausted_chat_text_has_next_step_and_no_mechanism_lead():
    error = _Http(503, "HTTP 503: upstream unavailable")
    classified = classify_api_error(error, provider="openrouter", model="m")
    result = max_retries_exhausted_result(
        _Agent(), error, classified, attempts=3, is_rate_limited=False, error_msg=str(error).lower(),
        api_kwargs=None, api_messages=[], messages=[], conversation_history=None, api_call_count=1,
        approx_tokens=10, provider="openrouter", base_url="https://openrouter.ai/api/v1", model="m",
    )
    text = result["final_response"]
    assert "/retry" in text and "/model" in text
    assert result["failure_reason"] == classified.reason.value
    assert result["failure_retryable"] is True


def test_exhausted_plan_quota_429_names_the_reset_window_not_wait_a_minute():
    """The real usage-limit envelope: ``_summarize_api_error`` reduces the body to ``HTTP 429: The
    usage limit has been reached``, so the reset must travel through the classifier, not the text (#89401)."""
    import httpx
    import openai
    from agent.api_error_summary import ApiErrorSummaryMixin

    body = {"error": {"type": "usage_limit_reached", "message": "The usage limit has been reached",
                      "resets_in_seconds": 30995, "plan_type": "pro"}}
    response = httpx.Response(429, json=body, request=httpx.Request("POST", "https://chatgpt.com/backend-api/codex/responses"))
    error = openai.RateLimitError(f"Error code: 429 - {body}", response=response, body=body)
    classified = classify_api_error(error, provider="openai-codex", model="gpt-5.3-codex")
    agent = _Agent()
    agent._summarize_api_error = ApiErrorSummaryMixin._summarize_api_error
    result = max_retries_exhausted_result(
        agent, error, classified, attempts=3, is_rate_limited=True, error_msg=str(error).lower(),
        api_kwargs=None, api_messages=[], messages=[], conversation_history=None, api_call_count=3,
        approx_tokens=10, provider="openai-codex", base_url="https://chatgpt.com/backend-api/codex", model="gpt-5.3-codex",
    )
    text = result["final_response"]
    assert result["error"] == "HTTP 429: The usage limit has been reached"
    assert "resets in ~9h" in text and "/retry" in text and "/model" in text
    assert "Wait a minute" not in text
    # A throttle with no reset window keeps the short-wait copy.
    short = _Http(429, "HTTP 429: Rate limit exceeded")
    plain = max_retries_exhausted_result(
        _Agent(), short, classify_api_error(short, provider="openrouter", model="m"), attempts=3,
        is_rate_limited=True, error_msg=str(short).lower(), api_kwargs=None, api_messages=[], messages=[],
        conversation_history=None, api_call_count=3, approx_tokens=10, provider="openrouter",
        base_url="https://openrouter.ai/api/v1", model="m",
    )
    assert "Wait a minute" in plain["final_response"] and "resets in" not in plain["final_response"]


def test_invalid_response_stamps_reason_from_embedded_provider_code():
    """An HTTP-200 body carrying a 429 is rate limiting for the UI, not 'unknown'."""
    agent = _Agent()
    response = SimpleNamespace(error=SimpleNamespace(code=429, metadata={"provider_name": "Acme"}), choices=[])
    verdict = retry_invalid_response(
        agent, response=response, error_details=["no choices"],
        _retry=SimpleNamespace(restart_with_redirected_messages=False), thinking_spinner=None,
        messages=[], api_kwargs=None, conversation_history=None,
        retry_count=2, max_retries=3, compression_attempts=0, api_call_count=1, api_request_id="r",
        api_start_time=0.0, api_duration=0.4, effective_task_id="t", turn_id="turn",
    )
    assert verdict.action == "return"
    result = verdict.result
    assert result["failure_reason"] == "rate_limit"
    assert "Acme" in result["final_response"]


def test_outer_loop_error_copy_has_no_apology_and_routes_to_gateway_layer():
    """Deterministic local bugs are failed, non-retryable turns with a plain what-now."""
    agent = _Agent()
    try:
        raise TypeError("expected str, got list")
    except TypeError as exc:
        verdict = handle_outer_loop_error(
            agent, e=exc, _outer_error_count=7, api_call_count=2, messages=[], conversation_history=None,
            _turn_exit_reason="unknown", failed=False, final_response=None,
        )
    assert verdict.action == "break" and verdict.failed is True
    text = verdict.final_response
    assert text.rstrip().endswith("expected str, got list")  # raw detail last, not first
    from agent.turn_failure_copy import exit_reason_failure

    exit_failure = exit_reason_failure(verdict._turn_exit_reason)
    assert exit_failure.fails_turn is True  # the outer-error cap IS a failed turn
    surface = build_error_surface_from_result(
        {"failed": True, "error": text, "failure_reason": exit_failure.reason,
         "failure_retryable": exit_failure.retryable}
    )
    assert surface["layer"] == LAYER_GATEWAY and surface["code"] == "loop_error"




def test_interpreter_shutdown_copy_substitutes_the_real_session_id():
    agent = _Agent()
    agent.session_id = "20260914_abc"
    verdict = handle_outer_loop_error(
        agent, e=RuntimeError("cannot schedule new futures after interpreter shutdown"),
        _outer_error_count=0, api_call_count=1, messages=[], conversation_history=None,
        _turn_exit_reason="unknown", failed=False, final_response=None,
    )
    assert "hermes --resume 20260914_abc" in verdict.final_response
    assert "<session-id>" not in verdict.final_response


@pytest.mark.parametrize("code", sorted(SITE_FAILURE_CODES))
def test_site_failure_codes_never_collapse_to_unknown(code):
    """Every site code is listed in error_surface's layer table (no fall-through guesswork)."""
    from agent.error_surface import _REASON_TO_LAYER

    surface = build_error_surface_from_result({"failed": True, "error": "x", "failure_reason": code})
    assert surface["code"] == code
    assert code in _REASON_TO_LAYER
    assert surface["layer"] in (LAYER_GATEWAY, LAYER_PROVIDER)


def test_model_caused_codes_stay_on_the_provider_layer_and_runtime_codes_on_gateway():
    """Cut-off / empty / broken replies come from the model (provider layer, so the client's
    per-code copy applies); a busy session or loop bug is Hermes-side (gateway layer, so the
    client never offers Switch provider for it)."""
    layers = {c: build_error_surface_from_result({"failed": True, "error": "x", "failure_reason": c})["layer"]
              for c in ("truncated", "empty_response", "invalid_response", "session_busy", "loop_error")}
    assert layers["truncated"] == layers["empty_response"] == layers["invalid_response"] == LAYER_PROVIDER
    assert layers["session_busy"] == layers["loop_error"] == LAYER_GATEWAY


def _anthropic_agent(token):
    """An agent on Anthropic whose OAuth verdict comes from the adapter's own route predicate."""
    from agent.anthropic_credentials import anthropic_route_is_oauth

    class _AnthropicAgent(_Agent):
        provider = "anthropic"
        model = "claude-sonnet-4-6"
        base_url = "https://api.anthropic.com"
        _credential_pool = None
        _is_anthropic_oauth = anthropic_route_is_oauth("https://api.anthropic.com", token, provider="anthropic")

    return _AnthropicAgent()


@pytest.mark.parametrize("token, signed_in", [
    ("sk-ant-oat01-" + "x" * 40, True),   # Claude Code / Hermes login, or an ANTHROPIC_TOKEN setup-token
    ("sk-ant-api03-" + "k" * 40, False),  # a Console API key keeps the key copy
])
def test_anthropic_401_on_a_sign_in_gets_relogin_copy_not_api_key_copy(token, signed_in, monkeypatch, tmp_path):
    """Anthropic sits on the API-keys tab, but a rejected OAuth grant is fixed by signing in
    again, not by `hermes setup` or a key field (#158828)."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    result = _nonretryable(
        401, "HTTP 401: {'type': 'error', 'error': {'type': 'authentication_error', "
             "'message': 'OAuth access token is invalid'}}",
        provider="anthropic", model="claude-sonnet-4-6", agent=_anthropic_agent(token),
    )
    text = result["final_response"]
    surface = build_error_surface_from_result(result, provider="anthropic")
    if signed_in:
        assert "rejected your sign-in" in text and "`hermes auth add anthropic --type oauth`" in text
        assert "hermes setup" not in text and "API key" not in text
        assert surface["auth_kind"] == "oauth" and "api_key_env" not in surface
    else:
        assert "rejected your API key" in text
        assert surface["auth_kind"] == "api_key" and surface["api_key_env"] == "ANTHROPIC_API_KEY"


def test_relogin_hint_follows_the_turn_agents_credential_only_for_its_own_provider(monkeypatch, tmp_path):
    """The gateway 401 status hint names the sign-in for an OAuth Anthropic turn; a pooled OAuth
    row on a fallback provider never re-labels the provider that failed."""
    from agent.turn_failure_copy import relogin_command_hint

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    signed_in = _anthropic_agent("sk-ant-oat01-" + "x" * 40)
    assert relogin_command_hint("anthropic", signed_in) == "hermes auth add anthropic --type oauth"
    assert relogin_command_hint("anthropic") == "hermes auth add anthropic"
    fallback = SimpleNamespace(provider="openrouter", _is_anthropic_oauth=True,
                               _credential_pool=SimpleNamespace(current=lambda: SimpleNamespace(auth_type="oauth")))
    assert relogin_command_hint("anthropic", fallback) == "hermes auth add anthropic"

def _plan_429(claim: str, reset: float, retry_after: float = 120):
    """A spent Claude subscription window's 429, with the unified headers Anthropic sends."""
    import anthropic
    import httpx

    body = {"type": "error", "error": {"type": "rate_limit_error",
            "message": "This request would exceed your account's rate limit. Please try again later."}}
    response = httpx.Response(
        429, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"), json=body,
        headers={
            "retry-after": str(int(retry_after)),
            "anthropic-ratelimit-unified-status": "rejected",
            "anthropic-ratelimit-unified-representative-claim": claim,
            "anthropic-ratelimit-unified-reset": str(int(reset)),
        },
    )
    return anthropic.RateLimitError(f"Error code: 429 - {body}", response=response, body=body)


def test_exhausted_copy_withholds_model_switch_when_the_plan_window_is_account_wide():
    """A spent account-wide Claude plan window refuses every model on the credential, so the
    exhausted-turn copy must not advertise ``/model`` as a way out."""
    import time as _time

    error = _plan_429("seven_day", _time.time() + 3 * 3600)
    classified = classify_api_error(error, provider="anthropic", model="claude-opus-5-5")
    from agent.agent_runtime_helpers import extract_api_error_context
    agent = _Agent()
    agent.provider = "anthropic"
    agent.base_url = "https://api.anthropic.com"
    agent._extract_api_error_context = extract_api_error_context
    result = max_retries_exhausted_result(
        agent, error, classified, attempts=3, is_rate_limited=True, error_msg=str(error).lower(),
        api_kwargs=None, api_messages=[], messages=[], conversation_history=None, api_call_count=3,
        approx_tokens=10, provider="anthropic", base_url="https://api.anthropic.com",
        model="claude-opus-5-5",
    )
    text = result["final_response"]
    assert "/retry" in text
    assert "/model" not in text
    assert "resets in ~3h" in text
    assert result.get("failure_resets_at") is not None
    assert abs(result["failure_resets_at"] - (_time.time() + 3 * 3600)) < 300
    assert "Limit resets at" in text and "in 3h" in text


def test_exhausted_copy_keeps_model_switch_for_a_model_family_plan_window():
    """A family window (``seven_day_opus``) leaves the sibling models usable: the switch hint stays."""
    import time as _time

    error = _plan_429("seven_day_opus", _time.time() + 3 * 3600, retry_after=3600)
    classified = classify_api_error(error, provider="anthropic", model="claude-opus-5-5")
    agent = _Agent()
    agent.provider = "anthropic"
    agent.base_url = "https://api.anthropic.com"
    result = max_retries_exhausted_result(
        agent, error, classified, attempts=3, is_rate_limited=True, error_msg=str(error).lower(),
        api_kwargs=None, api_messages=[], messages=[], conversation_history=None, api_call_count=3,
        approx_tokens=10, provider="anthropic", base_url="https://api.anthropic.com",
        model="claude-opus-5-5",
    )
    text = result["final_response"]
    assert "/model" in text
    assert "resets in ~60 min" in text


def test_exhausted_copy_keeps_model_switch_for_a_long_generic_throttle():
    """A long Retry-After with no account-wide proof can be a model-scoped throttle; keep the hint."""
    import httpx

    response = httpx.Response(429, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"),
                              headers={"retry-after": "3600"})
    error = _Http(429, "HTTP 429: Rate limit exceeded")
    error.response = response
    classified = classify_api_error(error, provider="anthropic", model="claude-opus-5-5")
    agent = _Agent()
    agent.provider = "anthropic"
    agent.base_url = "https://api.anthropic.com"
    result = max_retries_exhausted_result(
        agent, error, classified, attempts=3, is_rate_limited=True, error_msg=str(error).lower(),
        api_kwargs=None, api_messages=[], messages=[], conversation_history=None, api_call_count=3,
        approx_tokens=10, provider="anthropic", base_url="https://api.anthropic.com",
        model="claude-opus-5-5",
    )
    text = result["final_response"]
    assert "/model" in text
    assert "resets in ~60 min" in text

def test_exhausted_copy_handles_a_string_reset_on_an_account_wide_window():
    """A rejected ``seven_day`` 429 whose reset survives only as the x-ratelimit-reset header
    (a string) must render the copy, not raise in the failure handler."""
    import time as _time

    import anthropic
    import httpx

    body = {"type": "error", "error": {"type": "rate_limit_error",
            "message": "This request would exceed your account's rate limit. Please try again later."}}
    response = httpx.Response(
        429, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"), json=body,
        headers={
            "x-ratelimit-reset": str(int(_time.time() + 3 * 3600)),
            "anthropic-ratelimit-unified-status": "rejected",
            "anthropic-ratelimit-unified-representative-claim": "seven_day",
        },
    )
    error = anthropic.RateLimitError(f"Error code: 429 - {body}", response=response, body=body)
    classified = classify_api_error(error, provider="anthropic", model="claude-opus-5-5")
    from agent.agent_runtime_helpers import extract_api_error_context
    agent = _Agent()
    agent.provider = "anthropic"
    agent.base_url = "https://api.anthropic.com"
    agent._extract_api_error_context = extract_api_error_context
    result = max_retries_exhausted_result(
        agent, error, classified, attempts=3, is_rate_limited=True, error_msg=str(error).lower(),
        api_kwargs=None, api_messages=[], messages=[], conversation_history=None, api_call_count=3,
        approx_tokens=10, provider="anthropic", base_url="https://api.anthropic.com",
        model="claude-opus-5-5",
    )
    text = result["final_response"]
    assert "/retry" in text
    assert "/model" not in text
    assert "failure_resets_at" not in result
    assert "resets in" not in text

def test_exhausted_copy_keeps_model_switch_on_a_proxy_route_with_claude_headers():
    """Claude plan headers on a non-Anthropic route do not prove the rejected quota is the active
    credential: keep the switch hint."""
    import time as _time

    import anthropic
    import httpx

    body = {"type": "error", "error": {"type": "rate_limit_error",
            "message": "This request would exceed your account's rate limit. Please try again later."}}
    response = httpx.Response(
        429, request=httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions"), json=body,
        headers={
            "retry-after": "3600",
            "anthropic-ratelimit-unified-status": "rejected",
            "anthropic-ratelimit-unified-representative-claim": "seven_day",
            "anthropic-ratelimit-unified-reset": str(int(_time.time() + 3 * 3600)),
        },
    )
    error = anthropic.RateLimitError(f"Error code: 429 - {body}", response=response, body=body)
    classified = classify_api_error(error, provider="openrouter", model="anthropic/claude-opus-5-5")
    result = max_retries_exhausted_result(
        _Agent(), error, classified, attempts=3, is_rate_limited=True, error_msg=str(error).lower(),
        api_kwargs=None, api_messages=[], messages=[], conversation_history=None, api_call_count=3,
        approx_tokens=10, provider="openrouter", base_url="https://openrouter.ai/api/v1",
        model="anthropic/claude-opus-5-5",
    )
    assert "/model" in result["final_response"]
    assert "resets in ~60 min" in result["final_response"]
    assert abs(result["failure_resets_at"] - (_time.time() + 3600)) < 300


def test_exhausted_copy_keeps_model_switch_on_a_custom_endpoint_wearing_the_anthropic_provider():
    """A custom ANTHROPIC_BASE_URL proxy can relay the upstream account's plan headers; the
    rejected quota is not proven to be the active credential, so the hint stays."""
    import time as _time

    import anthropic
    import httpx

    body = {"type": "error", "error": {"type": "rate_limit_error",
            "message": "This request would exceed your account's rate limit. Please try again later."}}
    response = httpx.Response(
        429, request=httpx.Request("POST", "https://proxy.example.com/v1/messages"), json=body,
        headers={
            "retry-after": "3600",
            "anthropic-ratelimit-unified-status": "rejected",
            "anthropic-ratelimit-unified-representative-claim": "seven_day",
            "anthropic-ratelimit-unified-reset": str(int(_time.time() + 3 * 3600)),
        },
    )
    error = anthropic.RateLimitError(f"Error code: 429 - {body}", response=response, body=body)
    classified = classify_api_error(error, provider="anthropic", model="claude-opus-5-5")
    agent = _Agent()
    agent.provider = "anthropic"
    agent.base_url = "https://proxy.example.com"
    result = max_retries_exhausted_result(
        agent, error, classified, attempts=3, is_rate_limited=True, error_msg=str(error).lower(),
        api_kwargs=None, api_messages=[], messages=[], conversation_history=None, api_call_count=3,
        approx_tokens=10, provider="anthropic", base_url="https://proxy.example.com",
        model="claude-opus-5-5",
    )
    assert "/model" in result["final_response"]
    assert "resets in ~60 min" in result["final_response"]
    assert abs(result["failure_resets_at"] - (_time.time() + 3600)) < 300


def test_exhausted_copy_account_wide_without_a_usable_reset_does_not_guess_one_minute():
    """A rejected seven_day window whose headers carry no reset still withholds `/model`, and the
    copy must not estimate a one-minute wait."""
    import anthropic
    import httpx

    body = {"type": "error", "error": {"type": "rate_limit_error",
            "message": "This request would exceed your account's rate limit. Please try again later."}}
    response = httpx.Response(
        429, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"), json=body,
        headers={
            "anthropic-ratelimit-unified-status": "rejected",
            "anthropic-ratelimit-unified-representative-claim": "seven_day",
        },
    )
    error = anthropic.RateLimitError(f"Error code: 429 - {body}", response=response, body=body)
    classified = classify_api_error(error, provider="anthropic", model="claude-opus-5-5")
    agent = _Agent()
    agent.provider = "anthropic"
    agent.base_url = "https://api.anthropic.com"
    result = max_retries_exhausted_result(
        agent, error, classified, attempts=3, is_rate_limited=True, error_msg=str(error).lower(),
        api_kwargs=None, api_messages=[], messages=[], conversation_history=None, api_call_count=3,
        approx_tokens=10, provider="anthropic", base_url="https://api.anthropic.com",
        model="claude-opus-5-5",
    )
    text = result["final_response"]
    assert "Wait a minute" not in text
    assert "/model" not in text
    assert "/retry" in text


def test_exhausted_copy_account_wide_ignores_a_retry_after_as_a_reset_time():
    """A rejected seven_day response carrying only Retry-After: 3600 does not name the plan
    window's reset; the copy stays untimed rather than calling an hour the reset."""
    import anthropic
    import httpx

    body = {"type": "error", "error": {"type": "rate_limit_error",
            "message": "This request would exceed your account's rate limit. Please try again later."}}
    response = httpx.Response(
        429, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"), json=body,
        headers={
            "retry-after": "3600",
            "anthropic-ratelimit-unified-status": "rejected",
            "anthropic-ratelimit-unified-representative-claim": "seven_day",
        },
    )
    error = anthropic.RateLimitError(f"Error code: 429 - {body}", response=response, body=body)
    classified = classify_api_error(error, provider="anthropic", model="claude-opus-5-5")
    from agent.agent_runtime_helpers import extract_api_error_context
    agent = _Agent()
    agent.provider = "anthropic"
    agent.base_url = "https://api.anthropic.com"
    agent._extract_api_error_context = extract_api_error_context
    result = max_retries_exhausted_result(
        agent, error, classified, attempts=3, is_rate_limited=True, error_msg=str(error).lower(),
        api_kwargs=None, api_messages=[], messages=[], conversation_history=None, api_call_count=3,
        approx_tokens=10, provider="anthropic", base_url="https://api.anthropic.com",
        model="claude-opus-5-5",
    )
    text = result["final_response"]
    assert "resets in" not in text
    assert "/model" not in text
    assert "failure_resets_at" not in result


def test_exhausted_copy_account_wide_tolerates_a_non_finite_unified_reset():
    """A malformed ``anthropic-ratelimit-unified-reset: inf`` header must not raise."""
    import anthropic
    import httpx

    body = {"type": "error", "error": {"type": "rate_limit_error",
            "message": "This request would exceed your account's rate limit. Please try again later."}}
    response = httpx.Response(
        429, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"), json=body,
        headers={
            "anthropic-ratelimit-unified-status": "rejected",
            "anthropic-ratelimit-unified-representative-claim": "seven_day",
            "anthropic-ratelimit-unified-reset": "inf",
        },
    )
    error = anthropic.RateLimitError(f"Error code: 429 - {body}", response=response, body=body)
    classified = classify_api_error(error, provider="anthropic", model="claude-opus-5-5")
    from agent.agent_runtime_helpers import extract_api_error_context
    agent = _Agent()
    agent.provider = "anthropic"
    agent.base_url = "https://api.anthropic.com"
    agent._extract_api_error_context = extract_api_error_context
    result = max_retries_exhausted_result(
        agent, error, classified, attempts=3, is_rate_limited=True, error_msg=str(error).lower(),
        api_kwargs=None, api_messages=[], messages=[], conversation_history=None, api_call_count=3,
        approx_tokens=10, provider="anthropic", base_url="https://api.anthropic.com",
        model="claude-opus-5-5",
    )
    text = result["final_response"]
    assert "/retry" in text
    assert "/model" not in text
    assert "failure_resets_at" not in result


def test_exhausted_copy_account_wide_tolerates_an_out_of_range_unified_reset():
    """A finite but out-of-range unified reset (``1e100``) must not reach ``time.localtime``."""
    import anthropic
    import httpx

    body = {"type": "error", "error": {"type": "rate_limit_error",
            "message": "This request would exceed your account's rate limit. Please try again later."}}
    response = httpx.Response(
        429, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"), json=body,
        headers={
            "anthropic-ratelimit-unified-status": "rejected",
            "anthropic-ratelimit-unified-representative-claim": "seven_day",
            "anthropic-ratelimit-unified-reset": "1e100",
        },
    )
    error = anthropic.RateLimitError(f"Error code: 429 - {body}", response=response, body=body)
    classified = classify_api_error(error, provider="anthropic", model="claude-opus-5-5")
    from agent.agent_runtime_helpers import extract_api_error_context
    agent = _Agent()
    agent.provider = "anthropic"
    agent.base_url = "https://api.anthropic.com"
    agent._extract_api_error_context = extract_api_error_context
    result = max_retries_exhausted_result(
        agent, error, classified, attempts=3, is_rate_limited=True, error_msg=str(error).lower(),
        api_kwargs=None, api_messages=[], messages=[], conversation_history=None, api_call_count=3,
        approx_tokens=10, provider="anthropic", base_url="https://api.anthropic.com",
        model="claude-opus-5-5",
    )
    text = result["final_response"]
    assert "/retry" in text
    assert "/model" not in text
    assert "failure_resets_at" not in result


def test_rate_limited_terminal_line_names_only_the_validated_plan_reset():
    """The ``❌ Rate limited`` diagnostic line uses the same validated account-wide reset as the copy."""
    import time as _time

    import anthropic
    import httpx

    from agent.agent_runtime_helpers import extract_api_error_context
    body = {"type": "error", "error": {"type": "rate_limit_error",
            "message": "This request would exceed your account's rate limit. Please try again later."}}
    for base, headers, expected, forbidden, has_reset in (
        ("https://api.anthropic.com",
         {"retry-after": "120", "anthropic-ratelimit-unified-status": "rejected",
          "anthropic-ratelimit-unified-representative-claim": "seven_day",
          "anthropic-ratelimit-unified-reset": str(int(_time.time() + 3 * 3600))},
         "(resets in ~2h 5", "~inf", True),
        ("https://api.anthropic.com",
         {"retry-after": "120", "anthropic-ratelimit-unified-status": "rejected",
          "anthropic-ratelimit-unified-representative-claim": "seven_day",
          "anthropic-ratelimit-unified-reset": "inf"},
         "Rate limited after 3", "resets in", False),
        ("https://proxy.example.com",
         {"retry-after": "3600", "anthropic-ratelimit-unified-status": "rejected",
          "anthropic-ratelimit-unified-representative-claim": "seven_day",
          "anthropic-ratelimit-unified-reset": str(int(_time.time() + 3 * 3600))},
         "(resets in ~60m", "2h 5", True),
    ):
        response = httpx.Response(429, request=httpx.Request("POST", base + "/v1/messages"),
                                  json=body, headers=headers)
        error = anthropic.RateLimitError(f"Error code: 429 - {body}", response=response, body=body)
        classified = classify_api_error(error, provider="anthropic", model="claude-opus-5-5", base_url=base)
        agent = _Agent()
        agent.provider = "anthropic"
        agent.base_url = base
        agent._extract_api_error_context = extract_api_error_context
        lines = []
        agent._emit_diagnostic_status = lines.append
        result = max_retries_exhausted_result(
            agent, error, classified, attempts=3, is_rate_limited=True, error_msg=str(error).lower(),
            api_kwargs=None, api_messages=[], messages=[], conversation_history=None, api_call_count=3,
            approx_tokens=10, provider="anthropic", base_url=base, model="claude-opus-5-5",
        )
        joined = " ".join(str(line) for line in lines)
        assert expected in joined
        assert forbidden not in joined
        assert ("(resets in" in joined) is has_reset
        if not base.endswith("anthropic.com"):
            assert "resets in ~60 min" in result["final_response"]
            assert abs(result["failure_resets_at"] - (_time.time() + 3600)) < 300


def test_exhausted_copy_account_wide_treats_an_expired_unified_reset_as_untimed():
    """A plan reset already in the past is no wait at all: no stamp, no timed copy."""
    import time as _time

    error = _plan_429("seven_day", _time.time() - 60)
    classified = classify_api_error(error, provider="anthropic", model="claude-opus-5-5")
    from agent.agent_runtime_helpers import extract_api_error_context
    agent = _Agent()
    agent.provider = "anthropic"
    agent.base_url = "https://api.anthropic.com"
    agent._extract_api_error_context = extract_api_error_context
    result = max_retries_exhausted_result(
        agent, error, classified, attempts=3, is_rate_limited=True, error_msg=str(error).lower(),
        api_kwargs=None, api_messages=[], messages=[], conversation_history=None, api_call_count=3,
        approx_tokens=10, provider="anthropic", base_url="https://api.anthropic.com",
        model="claude-opus-5-5",
    )
    text = result["final_response"]
    assert "/retry" in text
    assert "/model" not in text
    assert "resets in" not in text
    assert "failure_resets_at" not in result


def test_rate_limited_terminal_line_keeps_the_per_bucket_reset_hint():
    """A generic 429 with only a per-bucket reset header keeps main's terminal wait hint."""
    import time as _time

    import anthropic
    import httpx

    from agent.agent_runtime_helpers import extract_api_error_context
    body = {"type": "error", "error": {"type": "rate_limit_error", "message": "Rate limit exceeded"}}
    stamps = {"anthropic-ratelimit-tokens-reset": _time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                 _time.gmtime(_time.time() + 3600))}
    response = httpx.Response(429, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"),
                              json=body, headers=stamps)
    error = anthropic.RateLimitError(f"Error code: 429 - {body}", response=response, body=body)
    classified = classify_api_error(error, provider="anthropic", model="claude-opus-5-5")
    agent = _Agent()
    agent.provider = "anthropic"
    agent.base_url = "https://api.anthropic.com"
    agent._extract_api_error_context = extract_api_error_context
    lines = []
    agent._emit_diagnostic_status = lines.append
    max_retries_exhausted_result(
        agent, error, classified, attempts=3, is_rate_limited=True, error_msg=str(error).lower(),
        api_kwargs=None, api_messages=[], messages=[], conversation_history=None, api_call_count=3,
        approx_tokens=10, provider="anthropic", base_url="https://api.anthropic.com",
        model="claude-opus-5-5",
    )
    assert "(resets in ~" in " ".join(str(line) for line in lines)


def test_exhausted_copy_account_wide_deadline_expiring_while_persisting(monkeypatch):
    """A plan reset that passes while the turn persists is stamped nowhere."""
    import time as _time

    now = _time.time()
    error = _plan_429("seven_day", now + 2)
    classified = classify_api_error(error, provider="anthropic", model="claude-opus-5-5")
    clock = [now + 0.1]
    monkeypatch.setattr("agent.turn_recovery.time.time", lambda: clock[0])
    from agent.agent_runtime_helpers import extract_api_error_context
    agent = _Agent()
    agent.provider = "anthropic"
    agent.base_url = "https://api.anthropic.com"
    agent._extract_api_error_context = extract_api_error_context
    agent._persist_session = lambda *a, **k: clock.__setitem__(0, clock[0] + 5)
    result = max_retries_exhausted_result(
        agent, error, classified, attempts=3, is_rate_limited=True, error_msg=str(error).lower(),
        api_kwargs=None, api_messages=[], messages=[], conversation_history=None, api_call_count=3,
        approx_tokens=10, provider="anthropic", base_url="https://api.anthropic.com",
        model="claude-opus-5-5",
    )
    assert "/retry" in result["final_response"]
    assert "resets in" not in result["final_response"]
    assert "failure_resets_at" not in result
