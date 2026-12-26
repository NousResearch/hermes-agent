"""Tests for surfacing overflow compression auth/quota failures through worker, gateway, and error_surface."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.error_surface import LAYER_GATEWAY, LAYER_PROVIDER, build_error_surface_from_result
from agent.managed_worker import accept_result, result_frame
from agent.redact import redact_sensitive_text
from agent.turn_overflow import _Recovery, _recover_context_length, _recover_payload_too_large
from agent.turn_retry_state import TurnRetryState
from gateway.run_turn_context_overflow import is_context_overflow_failure_result
from gateway.run_turn_runner import _FAILURE_DESCRIPTOR_KEYS


def _make_overflow_recovery(
    *,
    messages: list[dict],
    summary_error: str,
    attempt_id: str | None = "att-1",
    telemetry_attempt_id: str | None = "att-1",
    failure_class: str = "summary_auth_failure",
    aborted: bool = True,
    auth_failure: bool = True,
):
    def _aborted_compress(msgs, system, **_kw):
        agent.context_compressor._last_compress_aborted = aborted
        agent.context_compressor._last_summary_auth_failure = auth_failure
        agent.context_compressor._last_summary_error = summary_error
        agent.context_compressor._last_compression_telemetry = None if telemetry_attempt_id is None else {
            "attempt_id": telemetry_attempt_id,
            "failure_class": failure_class,
        }
        return msgs, system

    agent = SimpleNamespace(
        model="gpt-5.4",
        provider="openai-codex",
        base_url="https://chatgpt.com/backend-api/codex",
        api_key="k",
        api_mode="codex_responses",
        tools=None,
        max_tokens=None,
        session_id="s",
        log_prefix="",
        _interrupt_requested=False,
        _compression_attempt_id=attempt_id,
        context_compressor=SimpleNamespace(context_length=272_000, update_model=lambda **kw: None),
        _compress_context=_aborted_compress,
        _buffer_vprint=lambda *a, **k: None,
        _buffer_diagnostic_status=lambda *a, **k: None,
        _flush_status_buffer=lambda: None,
        _vprint=lambda *a, **k: None,
        _persist_session=lambda *a: None,
        _try_strip_image_parts_from_tool_messages=lambda *a, **k: False,
    )
    return _Recovery(
        agent=agent,
        api_messages=messages,
        system_message="sys",
        active_system_prompt="sys",
        effective_task_id="t",
        api_call_count=1,
        max_compression_attempts=3,
        messages=messages,
        conversation_history=messages,
        approx_tokens=948_000,
        compression_attempts=0,
    )


@pytest.mark.parametrize("redaction_enabled", [True, False])
@pytest.mark.parametrize(
    ("kind", "user_dominates", "expected_reason"),
    [
        ("context_length", False, "context_overflow"),
        ("payload_too_large", False, "context_overflow"),
        ("payload_too_large", True, "payload_too_large"),
    ],
)
def test_overflow_surfaces_redacted_compression_error_through_worker_and_gateway(
    kind: str, user_dominates: bool, expected_reason: str, redaction_enabled: bool, monkeypatch
):
    """Overflow compression auth/quota failure redacts secrets, preserves 413 reason, and survives framing."""
    # security.redact_secrets is bridged to HERMES_REDACT_SECRETS and snapshotted at import.
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", redaction_enabled)
    secret = "sk-proj-secret1234567890abcdef123456"
    raw_err = f"402 quota/auth rejected for key {secret}"
    if not redaction_enabled:
        assert redact_sensitive_text(raw_err) == raw_err
    messages = (
        [{"role": "assistant", "content": "y" * 40}, {"role": "user", "content": "z" * 4_000}]
        if user_dominates
        else [{"role": "user", "content": "x" * 400}, {"role": "assistant", "content": "y" * 400}]
    )
    st = _make_overflow_recovery(messages=messages, summary_error=raw_err)
    verdict = (
        _recover_context_length(st, TurnRetryState(), "Your input exceeds the context window of this model.")
        if kind == "context_length"
        else _recover_payload_too_large(st, TurnRetryState(), "413 payload too large")
    )
    result = verdict.result

    assert result is not None
    assert result["failed"] is True
    assert "compression_exhausted" not in result
    assert result["failure_reason"] == expected_reason
    assert secret not in result["final_response"]
    assert secret not in result["compression_auth_error"]
    assert "402 quota/auth rejected" in result["compression_auth_error"]
    assert result["compression_auth_error"] in result["final_response"]
    if kind == "payload_too_large":
        assert "including attachments" in result["final_response"]
        assert "too large to send to gpt-5.4" in result["final_response"]
        assert "context window" not in result["final_response"]
    else:
        assert "exceeded gpt-5.4's context window" in result["final_response"]
    assert is_context_overflow_failure_result(result, len(messages)) is True

    # Survives managed-worker framing and gateway authority projection.
    accepted, _ = accept_result(result_frame(result))
    assert accepted["compression_auth_error"] == result["compression_auth_error"]
    projected = {k: accepted[k] for k in _FAILURE_DESCRIPTOR_KEYS if k in accepted}
    projected.update(error=accepted["error"], failure_reason=accepted["failure_reason"])

    surface = build_error_surface_from_result(projected, provider="openai-codex", model="gpt-5.4")
    assert surface is not None
    assert surface["layer"] == LAYER_GATEWAY
    assert surface["code"] == "compression_auth_failure"
    assert surface["retryable"] is False
    assert secret not in surface["message"]
    assert result["compression_auth_error"] in surface["message"]
    assert "compression provider" in surface["message"]


@pytest.mark.parametrize("overrides", [
    {"attempt_id": "att-2"},
    {"attempt_id": None},
    {"telemetry_attempt_id": None},
    {"attempt_id": None, "telemetry_attempt_id": None},
    {"failure_class": "summary_server_failure"},
])
def test_uncorrelated_auth_failure_does_not_misclassify_normal_overflow(overrides):
    """Only an auth failure confirmed by the current attempt can override normal overflow."""
    messages = [{"role": "user", "content": "x" * 400}, {"role": "assistant", "content": "y" * 400}]
    st = _make_overflow_recovery(
        messages=messages,
        summary_error="stale 401 from an earlier pass",
        **overrides,
    )
    verdict = _recover_context_length(st, TurnRetryState(), "Your input exceeds the context window of this model.")
    result = verdict.result

    assert result is not None
    assert "compression_auth_error" not in result
    assert result["failure_reason"] == "context_overflow"
    surface = build_error_surface_from_result(result, provider="openai-codex", model="gpt-5.4")
    assert surface is not None
    assert surface["layer"] == LAYER_PROVIDER
    assert surface["code"] == "context_overflow"
