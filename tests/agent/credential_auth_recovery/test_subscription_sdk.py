"""Structured Anthropic permission errors through the conversation loop (#166644)."""

import time
from dataclasses import replace
from unittest.mock import patch

import anthropic
import httpx
import pytest

from agent.credential_pool import AUTH_TYPE_API_KEY, STATUS_EXHAUSTED, CredentialPool
from agent.error_classifier import FailoverReason, classify_api_error
from tests.agent import test_run_agent as base
from tests.agent.credential_auth_recovery.test_entitlement_rotation import _DENIAL, _MODEL, _PROVIDER, _login

agent = base.agent
_mock_plugin_discovery = base._mock_plugin_discovery
_URL = "https://api.anthropic.com"
_CODE = "oauth_not_allowed_for_organization"
_DISABLED = "Your organization has disabled Claude subscription access for Claude Code."


def _refusal(message, code):
    body = {"type": "error", "error": {"type": "permission_error", "message": message,
                                       "details": {"error_code": code}}}
    response = httpx.Response(403, request=httpx.Request("POST", _URL + "/v1/messages"), json=body)
    return anthropic.PermissionDeniedError(f"Error code: 403 - {body}", response=response, body=body)


@pytest.mark.parametrize("provider", ["anthropic", _PROVIDER, "other"])
def test_only_explicit_claude_refusals_are_auth(provider):
    for message, code in [(_DENIAL, ""), (_DISABLED, ""), ("Forbidden", _CODE), ("Forbidden", _CODE + "_other")]:
        verdict = classify_api_error(_refusal(message, code), provider=provider)
        if provider == "other" or code.endswith("_other"):
            assert verdict.reason == FailoverReason.provider_policy_blocked
            assert not verdict.should_rotate_credential and verdict.should_fallback
        else:
            # A generic rotation hint also requests token refresh in auxiliary clients.
            assert verdict.is_auth and not verdict.should_rotate_credential


@pytest.mark.parametrize("case", ["healthy", "message", "code", "partial", "both", "alone", "generic"])
def test_sdk_subscription_handoff(agent, fake_pool_store, case):
    rows = [replace(_login("anthropic", name, i), source="manual:hermes_pkce", base_url=_URL,
                    access_token=f"login-{name}", expires_at_ms=int((time.time() + 7200) * 1000))
            for i, name in enumerate(["a", "paid", "b"])]
    rows[1] = replace(rows[1], auth_type=AUTH_TYPE_API_KEY)
    pool = CredentialPool("anthropic", rows[:2] if case == "alone" else rows)
    agent.provider, agent.model, agent.base_url = "anthropic", _MODEL, _URL
    agent.api_mode, agent.api_key = "anthropic_messages", rows[0].access_token
    agent._credential_pool, agent._credential_pool_entry_id = pool, "a"
    agent._cached_system_prompt = "Test"
    agent.compression_enabled = agent.save_trajectories = False
    calls, output = [], []
    agent.stream_delta_callback = output.append

    def send(kwargs, **_):
        calls.append((agent.api_key, kwargs["model"]))
        if len(calls) == 1 or case == "both":
            if case == "partial":
                agent._fire_stream_delta("started")
            message = "Forbidden" if case in ("code", "generic") else _DISABLED if case == "message" else _DENIAL
            raise _refusal(message, "" if case in ("generic", "message") else _CODE)
        agent._fire_stream_delta("OK")
        return anthropic.types.Message(
            id="msg_test", type="message", role="assistant", model=_MODEL, stop_reason="end_turn",
            content=[anthropic.types.TextBlock(type="text", text="OK")],
            usage=anthropic.types.Usage(input_tokens=1, output_tokens=1),
        )

    with (
        patch.object(agent, "_interruptible_streaming_api_call", side_effect=send),
        patch.object(agent, "_build_direct_anthropic_client"),
        patch.object(agent, "_try_activate_fallback", return_value=False) as fallback,
        patch.object(pool, "try_refresh_matching", wraps=pool.try_refresh_matching) as refresh,
    ):
        result = agent.run_conversation("hello")
    refresh.assert_not_called()
    handoff = case in ("healthy", "message", "code", "both")
    assert calls == [(f"login-{k}", _MODEL) for k in ("ab" if handoff else "a")]
    assert [r.id for r in pool.entries() if r.last_status == STATUS_EXHAUSTED] == (["a"] if handoff else [])
    if case == "generic":
        fallback.assert_called()
    else:
        fallback.assert_not_called()
    if handoff and case != "both":
        assert output == ["OK"] and result["final_response"] == "OK"
    else:
        assert output == (["started"] if case == "partial" else [])
        assert result["failed"]
