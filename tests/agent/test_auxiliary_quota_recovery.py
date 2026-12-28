"""Regression: provider capacity and uncertain billing do not poison other auxiliary routes."""
import asyncio
from types import SimpleNamespace
import pytest
from agent import auxiliary_client as aux
from agent.error_classifier import FailoverReason, classify_api_error

NVIDIA="https://integrate.api.nvidia.com/v1"
NIM_LIMITED="test-model-limited"
NIM_HEALTHY="test-model-healthy"

class _ReviewError(Exception):
    def __init__(self, message, status_code=None, body=None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


def _drive_review_ladder(mode, ladder, perform):
    if mode == "sync":
        return aux._drive_ladder(ladder, perform)

    async def async_perform(step):
        return perform(step)

    return asyncio.run(aux._drive_ladder_async(ladder, async_perform))


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_capacity_after_parameter_strip_reaches_fallback(monkeypatch, mode):
    client = SimpleNamespace(api_key="offline-key", base_url=NVIDIA)
    param_error = _ReviewError("Unsupported parameter: temperature", 400)
    worker_error = _ReviewError(
        "ResourceExhausted: Worker local total request limit reached (32/32)", 429
    )
    assert classify_api_error(worker_error,provider="nvidia", base_url=NVIDIA).reason == FailoverReason.overloaded
    healthy_response = object()
    fallback_client = object()
    monkeypatch.setattr(aux, "_recoverable_pool_provider", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        aux, "_try_configured_fallback_chain",
        lambda *args, **kwargs: (
            fallback_client, NIM_HEALTHY, "fallback_chain[0](nvidia)"
        ),
    )
    seen = []

    def perform(step):
        seen.append(step.kind)
        if step.kind == "call":
            _, kwargs = step.args
            assert "temperature" not in kwargs
            raise worker_error
        if step.kind == "fallback":
            return healthy_response
        raise AssertionError(step)

    ladder = aux._aux_recovery_ladder(
        param_error, client=client,
        kwargs={"model": NIM_LIMITED, "messages": [], "temperature": 0.2},
        task="moa_reference", async_mode=(mode == "async"), base_info=NVIDIA,
        resolved_provider="nvidia", resolved_model=NIM_LIMITED,
        resolved_base_url=NVIDIA, resolved_api_key="offline-key",
        resolved_api_mode="chat_completions", final_model=NIM_LIMITED,
        max_tokens=None, main_runtime=None, route_info={},
    )
    assert _drive_review_ladder(mode, ladder, perform) is healthy_response
    assert seen == ["call", "fallback"]


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    "message,status_code,should_quarantine",
    [("You're out of extra usage", 400, False),
     ("Payment required: insufficient credits", 402, True)],
)
def test_unverified_billing_falls_back_without_health_quarantine(
    monkeypatch, mode, message, status_code, should_quarantine,
):
    base_url = "https://claude-proxy.invalid/v1"
    client = SimpleNamespace(api_key="offline-key", base_url=base_url)
    error = _ReviewError(message, status_code)
    classified = classify_api_error(error, provider="anthropic", model="claude-test")
    assert classified.reason == FailoverReason.billing
    assert classified.billing_unverified is (not should_quarantine)
    fallback_client = object()
    healthy_response = object()
    quarantined = []
    monkeypatch.setattr(aux, "_recoverable_pool_provider", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        aux, "_mark_provider_unhealthy",
        lambda *args, **kwargs: quarantined.append((args, kwargs)),
    )
    monkeypatch.setattr(
        aux, "_try_configured_fallback_chain",
        lambda *args, **kwargs: (fallback_client, "healthy-model", "fallback_chain[0](healthy)"),
    )

    def perform(step):
        assert step.kind == "fallback"
        return healthy_response

    ladder = aux._aux_recovery_ladder(
        error, client=client, kwargs={"model": "claude-test", "messages": []},
        task="title", async_mode=(mode == "async"), base_info=base_url,
        resolved_provider="anthropic", resolved_model="claude-test",
        resolved_base_url=base_url, resolved_api_key="offline-key",
        resolved_api_mode="chat_completions", final_model="claude-test",
        max_tokens=None, main_runtime=None, route_info={},
    )
    assert _drive_review_ladder(mode, ladder, perform) is healthy_response
    assert bool(quarantined) is should_quarantine
