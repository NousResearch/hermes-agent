"""Tests for agent/error_surface.py — turn-error → UI layer descriptors."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent import turn_tool_tally
from agent.error_surface import (
    LAYER_AUTH,
    LAYER_BILLING,
    LAYER_DISK,
    LAYER_ENDPOINT,
    LAYER_GATEWAY,
    LAYER_PROVIDER,
    LAYER_STREAMING,
    LAYER_STORAGE,
    build_error_surface_from_exception,
    build_error_surface_from_result,
)
from agent.managed_worker import accept_result, result_frame
from gateway.run_turn_runner import _FAILURE_DESCRIPTOR_KEYS


# ── build_error_surface_from_result ──────────────────────────────────────


def _failed_result(reason: str = "", error: str = "provider exploded", **extra) -> dict:
    result = {"completed": False, "failed": True, "error": error}
    if reason:
        result["failure_reason"] = reason
    result.update(extra)
    return result


def test_result_none_for_non_dict():
    assert build_error_surface_from_result("boom") is None
    assert build_error_surface_from_result(None) is None


def test_result_none_for_healthy_result():
    assert (
        build_error_surface_from_result({"completed": True, "final_response": "hi"})
        is None
    )


def test_result_auth_reasons_map_to_auth_layer():
    # Both auth reasons are non-retryable, matching classify_api_error's own
    # verdict (a bare retry replays the same rejected credential).
    surface = build_error_surface_from_result(_failed_result("auth"))
    assert surface == {"layer": LAYER_AUTH, "code": "auth", "retryable": False}

    surface = build_error_surface_from_result(_failed_result("auth_permanent"))
    assert surface["layer"] == LAYER_AUTH
    assert surface["retryable"] is False


def test_auth_surface_names_oauth_vs_api_key_recovery():
    """The desktop's one-click fix differs by credential kind: an OAuth provider
    (Accounts tab) needs a re-login, an API-key provider a new key. The descriptor
    carries the kind + display label so the client never guesses from the slug."""
    oauth = build_error_surface_from_result(_failed_result("auth"), provider="nous")
    assert oauth["auth_kind"] == "oauth"
    assert oauth["provider_label"] == "Nous Portal"

    key = build_error_surface_from_result(_failed_result("auth"), provider="openrouter")
    assert key["auth_kind"] == "api_key"
    assert key["api_key_env"] == "OPENROUTER_API_KEY"
    assert "api_key_env" not in oauth

    opencode = build_error_surface_from_result(_failed_result("auth"), provider="opencode-go")
    assert opencode["api_key_env"] == "OPENCODE_GO_API_KEY"

    # Non-auth layers never carry the field (clients gate the button on it).
    assert "auth_kind" not in build_error_surface_from_result(_failed_result("rate_limit"), provider="nous")


def test_every_provider_surface_carries_the_display_label():
    """Card copy names the provider ("OpenCode Go did not answer…"); without the
    label on non-auth layers clients fell back to the config slug."""
    surface = build_error_surface_from_result(_failed_result("timeout"), provider="opencode-go")
    assert surface["provider_label"] == "OpenCode Go"
    assert "provider_label" not in build_error_surface_from_result(_failed_result("timeout"))


def test_result_billing_block_wins():
    surface = build_error_surface_from_result(
        _failed_result("rate_limit", billing_block={"provider": "nous"})
    )
    assert surface["layer"] == LAYER_BILLING
    assert surface["retryable"] is False


def test_result_billing_reason_without_block():
    surface = build_error_surface_from_result(_failed_result("billing"))
    assert surface == {"layer": LAYER_BILLING, "code": "billing", "retryable": False}


def test_result_provider_default_for_classified_reasons():
    for reason in (
        "rate_limit",
        "server_error",
        "overloaded",
        "unknown",
        "format_error",
    ):
        surface = build_error_surface_from_result(_failed_result(reason))
        assert surface["layer"] == LAYER_PROVIDER, reason
        assert surface["code"] == reason


def test_result_non_retryable_reasons():
    for reason in (
        "auth",
        "format_error",
        "content_policy_blocked",
        "model_not_found",
        "ssl_cert_verification",
    ):
        surface = build_error_surface_from_result(_failed_result(reason))
        assert surface["retryable"] is False, reason


def test_result_prefers_classifier_retry_verdict():
    """conversation_loop stamps ``failure_retryable`` from the real
    ClassifiedError — it must win over the fallback reason set."""
    surface = build_error_surface_from_result(
        _failed_result("unknown", failure_retryable=False)
    )
    assert surface["retryable"] is False

    surface = build_error_surface_from_result(
        _failed_result("format_error", failure_retryable=True)
    )
    assert surface["retryable"] is True


def test_data_policy_denied_marks_only_a_free_model():
    refused = _failed_result("data_policy_denied", failure_retryable=False)
    free = build_error_surface_from_result(refused, provider="nous", model="stepfun/step-3.7-flash:free")
    paid = build_error_surface_from_result(refused, provider="nous", model="moonshotai/kimi-k3")
    assert (free["code"], free["retryable"], free.get("free_model")) == ("data_policy_denied", False, True)
    assert "free_model" not in paid


def test_result_stamps_failing_session_identity():
    surface = build_error_surface_from_result(
        _failed_result("rate_limit"), provider="openrouter", model="test/m1"
    )
    assert surface["provider"] == "openrouter"
    assert surface["model"] == "test/m1"

    # Absent identity omits the keys instead of stamping empty strings.
    surface = build_error_surface_from_result(_failed_result("rate_limit"))
    assert "provider" not in surface and "model" not in surface


def test_result_timeout_on_custom_endpoint_is_endpoint_layer():
    surface = build_error_surface_from_result(
        _failed_result("timeout"), provider="custom"
    )
    assert surface["layer"] == LAYER_ENDPOINT

    # Same reason on a vendor provider stays provider-layer.
    surface = build_error_surface_from_result(
        _failed_result("timeout"), provider="anthropic"
    )
    assert surface["layer"] == LAYER_PROVIDER


def test_result_stream_drop_text_maps_to_streaming():
    surface = build_error_surface_from_result(
        _failed_result(error="The provider's stream connection keeps dropping")
    )
    assert surface["layer"] == LAYER_STREAMING
    assert surface["code"] == "stream_drop"
    assert surface["retryable"] is True


def test_result_unclassified_failure_defaults_to_provider_unknown():
    surface = build_error_surface_from_result(_failed_result(error="something odd"))
    assert surface == {"layer": LAYER_PROVIDER, "code": "unknown", "retryable": True}


def test_result_disk_full_wins_over_reason():
    surface = build_error_surface_from_result(
        _failed_result(
            "server_error", error="OSError: [Errno 28] No space left on device"
        )
    )
    assert surface["layer"] == LAYER_DISK
    assert surface["retryable"] is False


# ── build_error_surface_from_exception ───────────────────────────────────


def test_exception_non_api_is_gateway_layer():
    surface = build_error_surface_from_exception(KeyError("history"))
    assert surface["layer"] == LAYER_GATEWAY
    assert surface["code"] == "KeyError"
    assert surface["retryable"] is True


def test_exception_disk_full_is_disk_layer():
    surface = build_error_surface_from_exception(OSError(28, "No space left on device"))
    assert surface["layer"] == LAYER_DISK


def test_exception_compression_busy_is_storage_layer_and_retryable():
    from persistence.sqlite._state.errors import (
        CompressionSessionBusyError,
        SessionCompressionInProgressError,
    )

    busy = build_error_surface_from_exception(CompressionSessionBusyError("session locked"))
    assert busy["layer"] == LAYER_STORAGE
    assert busy["code"] == "compression_busy"
    assert busy["retryable"] is True

    in_progress = build_error_surface_from_exception(SessionCompressionInProgressError("still running"))
    assert in_progress["layer"] == LAYER_STORAGE
    assert in_progress["code"] == "compression_busy"
    assert in_progress["retryable"] is True


def test_exception_with_status_code_routes_through_classifier():
    class FakeAPIError(Exception):
        status_code = 429

    surface = build_error_surface_from_exception(
        FakeAPIError("rate limited"), provider="openrouter"
    )
    # 429 → rate_limit → provider layer via the real classifier.
    assert surface["layer"] == LAYER_PROVIDER
    assert surface["code"] in ("rate_limit", "upstream_rate_limit")


def test_anthropic_usage_limit_routes_to_billing_recovery():
    class FakeAPIError(Exception):
        status_code = 429

    surface = build_error_surface_from_exception(
        FakeAPIError("usage limit reached"),
        provider="anthropic",
        model="claude-opus-5",
    )

    assert surface == {
        "layer": LAYER_BILLING,
        "code": "billing",
        "retryable": False,
        "provider": "anthropic",
        "provider_label": "Anthropic",
        "model": "claude-opus-5",
    }


def test_exception_auth_status_routes_to_auth_layer():
    class FakeAuthError(Exception):
        status_code = 401

    surface = build_error_surface_from_exception(FakeAuthError("invalid api key"))
    assert surface["layer"] == LAYER_AUTH


def test_exception_auth_error_marks_provider_and_auth_kind():
    from hermes_cli.auth import AuthError

    direct = AuthError("Hermes is not logged into Nous Portal.", provider="nous",
                       code="nous_auth_missing", relogin_required=True)
    surface = build_error_surface_from_exception(direct, model="google/gemini-4-neon")
    assert surface == {
        "layer": LAYER_AUTH,
        "code": "auth_permanent",
        "retryable": False,
        "provider": "nous",
        "model": "google/gemini-4-neon",
        "provider_label": "Nous Portal",
        "auth_kind": "oauth",
    }

    try:
        raise RuntimeError("wrapped auth failure") from direct
    except RuntimeError as wrapped:
        wrapped_surface = build_error_surface_from_exception(wrapped)
    assert wrapped_surface["layer"] == LAYER_AUTH
    assert wrapped_surface["provider"] == "nous"
    assert wrapped_surface["auth_kind"] == "oauth"

    api_key_err = AuthError("No usable credentials found for provider 'zai'.",
                            provider="zai", code="missing_api_key")
    key_surface = build_error_surface_from_exception(api_key_err)
    assert (key_surface["layer"], key_surface["auth_kind"], key_surface["provider"]) == (LAYER_AUTH, "api_key", "zai")

    unconfigured = AuthError("No LLM provider configured", code="no_provider_configured")
    bare_surface = build_error_surface_from_exception(unconfigured, provider="nous")
    assert (bare_surface["layer"], bare_surface["code"]) == (LAYER_AUTH, "auth_permanent")
    assert "provider" not in bare_surface and "auth_kind" not in bare_surface
    assert bare_surface["provider_missing"] is True and "provider_missing" not in key_surface

    removed = AuthError("Unknown provider 'sohuplus'", provider="sohuplus", code="invalid_provider")
    removed_surface = build_error_surface_from_exception(removed)
    assert (removed_surface["layer"], removed_surface["code"], removed_surface["retryable"]) == (
        LAYER_PROVIDER, "invalid_provider", False)
    assert removed_surface["message"] == "Unknown provider 'sohuplus'"
    assert "auth_kind" not in removed_surface


def test_exception_never_raises_on_weird_input():
    class Hostile(Exception):
        @property
        def status_code(self):  # pragma: no cover - exercised via classifier
            raise RuntimeError("hostile attribute")

    # Must not raise, whatever it returns.
    build_error_surface_from_exception(Hostile("x"))


# ── Nous free tier ────────────────────────────────────────────────────────


def test_free_tier_block_gets_its_own_code_and_carries_the_sentence():
    """A free-tier refusal is never an OAuth re-login: its own ``free_tier_<kind>`` code on the
    provider layer, with the chat sentence riding along as the card body."""
    result = _failed_result("auth_permanent", error="HTTP 403: no permissions",
                            free_tier={"kind": "disabled", "message": "Using Hermes without signing in is switched off."})
    surface = build_error_surface_from_result(result, provider="nous", model="nous/welcome")
    assert surface["layer"] == LAYER_PROVIDER and surface["code"] == "free_tier_disabled"
    assert surface["retryable"] is False and "auth_kind" not in surface
    assert surface["message"] == "Using Hermes without signing in is switched off."


@pytest.mark.parametrize("kind,retryable", [
    ("rate_limited", True), ("at_capacity", True), ("outage", True),
    ("disabled", False), ("model_not_free", False), ("route", False), ("refused", False),
])
def test_free_tier_kinds_say_whether_a_later_send_can_succeed(kind, retryable):
    surface = build_error_surface_from_result(_failed_result("rate_limit", free_tier={"kind": kind}), provider="nous")
    assert surface["code"] == f"free_tier_{kind}" and surface["retryable"] is retryable
    assert "message" not in surface


def test_a_free_tier_block_without_a_kind_is_ignored():
    surface = build_error_surface_from_result(_failed_result("auth_permanent", free_tier={}), provider="nous")
    assert surface["code"] == "auth_permanent" and surface["layer"] == LAYER_AUTH


def test_rate_limit_reset_rides_the_surface():
    """#98852: a 429 whose Retry-After (or ``resets_at`` body field) names when the limit lifts
    surfaces that moment as ``resets_at`` (epoch seconds) so the card can say "Limit resets at
    HH:mm" next to Retry; a 429 without any reset signal carries no ``resets_at``."""
    import time

    import httpx
    import openai

    def _rate_limit(headers: dict, body: dict):
        request = httpx.Request("POST", "http://fake/v1/chat/completions")
        response = httpx.Response(429, headers=headers, request=request)
        return openai.RateLimitError("HTTP 429: The usage limit has been reached", response=response, body=body)

    before = time.time()
    exc = _rate_limit({"Retry-After": "3600"},
                      {"error": {"message": "The usage limit has been reached", "type": "usage_limit_reached"}})
    surface = build_error_surface_from_exception(exc, provider="openai", model="gpt-5")
    assert surface["code"] == "rate_limit" and surface["retryable"] is True
    assert before + 3500 <= surface["resets_at"] <= time.time() + 3600

    result = {"error": "HTTP 429: The usage limit has been reached", "failure_reason": "rate_limit",
              "failure_retryable": True, "failure_resets_at": 1_800_000_000}
    assert build_error_surface_from_result(result, provider="openai")["resets_at"] == 1_800_000_000.0

    bare = _rate_limit({}, {"error": {"message": "Rate limit exceeded"}})
    assert "resets_at" not in build_error_surface_from_exception(bare, provider="openai", model="gpt-5")


def test_exception_rate_limited_and_transient_auth_errors_do_not_blame_credentials():
    import time
    import types
    from hermes_cli.auth import AuthError
    from hermes_cli.auth_constants import CODEX_RATE_LIMITED_CODE, MODEL_RATE_LIMITED_CODE

    before = time.time()
    cooling = AuthError(
        "All Anthropic credentials are cooling down after 429.",
        provider="anthropic",
        code=MODEL_RATE_LIMITED_CODE,
        retry_after=120,
    )
    surface = build_error_surface_from_exception(cooling, model="claude-sonnet-4-6")
    assert surface["layer"] == LAYER_PROVIDER
    assert surface["code"] == "rate_limit"
    assert surface["retryable"] is True
    assert surface["provider"] == "anthropic"
    assert "auth_kind" not in surface and "api_key_env" not in surface
    assert before + 115 <= surface["resets_at"] <= time.time() + 125

    codex_429 = AuthError(
        "Codex usage limit reached.",
        provider="openai-codex",
        code=CODEX_RATE_LIMITED_CODE,
    )
    codex_surface = build_error_surface_from_exception(codex_429)
    assert (codex_surface["layer"], codex_surface["code"], codex_surface["retryable"]) == (
        LAYER_PROVIDER, "rate_limit", True
    )
    assert codex_surface["provider"] == "openai-codex" and "auth_kind" not in codex_surface
    assert "resets_at" not in codex_surface

    outage = AuthError(
        "Nous Portal is temporarily unavailable.",
        provider="nous",
        code="temporarily_unavailable",
        retryable=True,
    )
    outage_surface = build_error_surface_from_exception(outage)
    assert (outage_surface["layer"], outage_surface["code"], outage_surface["retryable"]) == (
        LAYER_PROVIDER, "overloaded", True
    )
    assert outage_surface["provider"] == "nous" and "auth_kind" not in outage_surface

    edge_challenge = AuthError(
        "Nous Portal's edge firewall challenged the token refresh (HTTP 429, x-vercel-mitigated=challenge).",
        provider="nous",
        code="upstream_blocked",
        retryable=True,
    )
    challenge_surface = build_error_surface_from_exception(edge_challenge)
    assert (challenge_surface["layer"], challenge_surface["code"], challenge_surface["retryable"]) == (
        LAYER_PROVIDER, "overloaded", True
    )
    assert challenge_surface["provider"] == "nous" and "auth_kind" not in challenge_surface

    # Real Nous token-refresh HTTP 429 boundary (plain 429 without x-vercel-mitigated).
    from hermes_cli.auth import _refresh_access_token

    class _RateLimitedRefreshClient:
        def post(self, *args, **kwargs):
            return types.SimpleNamespace(
                status_code=429,
                headers={"Retry-After": "45"},
                json=lambda: {"code": "429", "message": "rate limited"},
            )

    with pytest.raises(AuthError) as exc_info:
        _refresh_access_token(
            client=_RateLimitedRefreshClient(),
            portal_base_url="https://portal.nousresearch.com",
            client_id="hermes-cli",
            refresh_token="refresh-still-valid",
        )
    nous_429_surface = build_error_surface_from_exception(exc_info.value)
    assert (nous_429_surface["layer"], nous_429_surface["code"], nous_429_surface["retryable"]) == (
        LAYER_PROVIDER, "rate_limit", True
    )
    assert nous_429_surface["provider"] == "nous" and "auth_kind" not in nous_429_surface
    assert before + 40 <= nous_429_surface["resets_at"] <= time.time() + 50


@pytest.mark.parametrize(
    "result_kwargs",
    [
        {"reason": "rate_limit", "failure_retryable": True, "failure_resets_at": 1900000000.0},
        {"reason": "", "error": "stream ended prematurely"},
        {"reason": "billing", "billing_block": True, "usage_window_message": "Window limit reached.",
         "failure_resets_at": 1900000000.0},
        {"reason": "rate_limit", "free_tier": {"kind": "rate_limited", "message": "Slow down"}},
    ],
    ids=["rate_limit", "stream_drop", "usage_window", "free_tier_retryable"],
)
def test_tools_may_have_run_clears_retryable_on_every_error_surface_branch(result_kwargs):
    clean = build_error_surface_from_result(_failed_result(**result_kwargs), provider="nous", model="m")
    assert clean is not None and clean["retryable"] is True
    assert "tools_may_have_run" not in clean

    after_tools = build_error_surface_from_result(
        _failed_result(**result_kwargs, tools_may_have_run=True), provider="nous", model="m",
    )
    assert after_tools is not None
    assert after_tools["retryable"] is False
    assert after_tools["tools_may_have_run"] is True
    assert "resets_at" not in after_tools


def test_turn_tool_tally_exports_tools_may_have_run_through_worker_and_gateway_projection():
    agent = SimpleNamespace()
    turn_tool_tally.reset(agent)
    turn_tool_tally.count_attempt(agent)
    result = _failed_result("rate_limit", failure_retryable=True, final_response="")
    turn_tool_tally.export(agent, result)
    assert result["tools_may_have_run"] is True

    # Full worker-to-owner round trip preserves tools_may_have_run.
    accepted, _ = accept_result(result_frame(result))
    assert accepted["tools_may_have_run"] is True
    # Gateway authority projection keeps every _FAILURE_DESCRIPTOR_KEYS field for error_surface.
    projected = {k: accepted[k] for k in _FAILURE_DESCRIPTOR_KEYS if k in accepted}
    projected.update(error=accepted["error"], failure_reason=accepted["failure_reason"])
    surface = build_error_surface_from_result(projected, provider="nous", model="m")
    assert surface is not None and surface["retryable"] is False and surface["tools_may_have_run"] is True


def test_turn_tool_tally_keeps_retryable_when_all_calls_were_not_started_or_explicitly_false():
    # All attempted calls stopped before handler -> tools_may_have_run is False, retry stays allowed.
    agent = SimpleNamespace()
    turn_tool_tally.reset(agent)
    tally = turn_tool_tally.count_attempt(agent)
    turn_tool_tally.count_not_started(tally)
    not_started = _failed_result("rate_limit", failure_retryable=True)
    turn_tool_tally.export(agent, not_started)
    assert not_started["tools_may_have_run"] is False
    surface = build_error_surface_from_result(not_started, provider="nous", model="m")
    assert surface is not None and surface["retryable"] is True

    # An explicit False from session_persistence_failed is never overwritten by export even when tally > 0.
    ran_agent = SimpleNamespace()
    turn_tool_tally.reset(ran_agent)
    turn_tool_tally.count_attempt(ran_agent)
    explicit_false = _failed_result("session_persistence_failed:locked", tools_may_have_run=False)
    turn_tool_tally.export(ran_agent, explicit_false)
    assert explicit_false["tools_may_have_run"] is False


def test_compression_deferred_survives_worker_framing_and_maps_to_gateway_surface():
    """Soft compression_deferred turns keep their deferral message on the gateway layer."""
    deferred_msg = (
        "Context compression is already running for this session. Please retry in a moment - "
        "your next message will be processed once the concurrent compression finishes."
    )
    deferred = {
        "final_response": deferred_msg,
        "error": deferred_msg,
        "completed": False,
        "partial": True,
        "failed": False,
        "compression_deferred": True,
    }
    accepted, _ = accept_result(result_frame(deferred))
    assert accepted["compression_deferred"] is True

    surface = build_error_surface_from_result(accepted, provider="openai-codex", model="gpt-5.4")
    assert surface is not None
    assert surface["layer"] == LAYER_GATEWAY
    assert surface["code"] == "compression_deferred"
    assert surface["retryable"] is True
    assert surface["message"] == deferred_msg

    # When tools already ran before deferral, effect evidence still suppresses blind retry.
    after_tools = build_error_surface_from_result(
        {**accepted, "tools_may_have_run": True}, provider="openai-codex", model="gpt-5.4"
    )
    assert after_tools is not None
    assert after_tools["layer"] == LAYER_GATEWAY
    assert after_tools["code"] == "compression_deferred"
    assert after_tools["retryable"] is False
    assert after_tools["tools_may_have_run"] is True
    assert after_tools["message"] == deferred_msg
