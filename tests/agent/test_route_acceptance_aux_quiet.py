"""The paid-route gate covers auxiliary calls, and a refused fallback stays visible under ``-Q``.

Auxiliary tasks (compression, titles, vision, web extraction) build their own client, so a gate on the
chat agent alone let them reach a paid relay unaccepted. ``-Q`` suppresses the status rail, which hid a
refused fallback behind the primary's own error. The relay is the loopback proxy standing in for a
non-local host; GETs (model metadata) are told apart from completion POSTs, the only billed requests.
"""

from __future__ import annotations

import pytest

from tests.agent import test_route_acceptance_relay as _relay_case
from tests.agent.test_route_acceptance_relay import _KEY, _profile

relay = _relay_case.relay  # the loopback relay fixture

_BASE = "http://relay.example.test/v1"


def _completions(srv) -> list[str]:
    return [p for p in srv.paths if p.startswith("http://") and "/chat/completions" in p]


def _aux(url: str):
    from agent.auxiliary_client import call_llm
    return call_llm(provider="custom", model="m", base_url=url, api_key=_KEY,
                    messages=[{"role": "user", "content": "title this"}], max_tokens=8)


def test_an_auxiliary_call_sends_no_completion_to_an_unaccepted_paid_route(relay):
    _profile(_BASE + "?key=account-A")
    with pytest.raises(Exception) as refused:
        _aux(_BASE + "?key=account-B")
    assert "require_paid_route_acceptance" in str(refused.value), refused.value
    assert not _completions(relay), relay.paths  # metadata GETs may happen; no completion was sent

    from agent.auxiliary_client import extract_content_or_reasoning
    assert extract_content_or_reasoning(_aux(_BASE + "?key=account-A")) == "relay answered"
    assert _completions(relay) and all("key=account-A" in p for p in _completions(relay)), relay.paths


def test_a_refused_fallback_is_kept_for_a_quiet_run(relay):
    """With the status rail suppressed (``hermes chat -Q``), the refusal rides the turn's result for the driver to print."""
    from run_agent import AIAgent

    local = f"http://127.0.0.1:{relay.server_address[1]}/v1"
    fallback = [{"provider": "custom", "model": "m", "base_url": _BASE + "?key=account-B", "api_key": _KEY}]
    _profile("", f"model: {{provider: custom, default: m, base_url: '{local}', api_key: no-key-required}}\n", accept=False)
    agent = AIAgent(provider="custom", base_url=local, api_key="no-key-required", model="m", quiet_mode=True,
                    platform="cli", skip_memory=True, session_id="quiet-refusal", fallback_model=fallback)
    agent.suppress_status_output = True
    try:
        result = agent.run_conversation("hi", conversation_history=[], task_id="t")
    finally:
        agent.close()
    assert result.get("failed"), result
    assert not _completions(relay), relay.paths
    notes = result.get("paid_route_refusals") or []
    assert len(notes) == 1 and "fallback route custom / m" in notes[0], result
    assert "account-" not in notes[0]


@pytest.mark.parametrize(("code", "falls_back"), [("usage_window_and_credits_exhausted", False), ("", True)],
                         ids=["plan-limit", "credits-control"])
def test_a_helper_call_does_not_switch_models_on_a_nous_plan_limit(code, falls_back):
    """The chat turn never moves to another model on a Nous usage-window 402; a helper call (a title) on the
    same limit must not move to the configured backup either, nor bench Nous past the reset."""
    from unittest.mock import MagicMock

    from tests.agent.test_auxiliary_error_policy import run_ladder, sdk

    nous = MagicMock(base_url="https://inference-api.nousresearch.com/v1", api_key="sk-primary")
    nous.chat.completions.create = MagicMock(side_effect=sdk(402, "Usage window used up", wrapped=True, code=code))
    out = run_ladder(None, provider="auto", client=nous, task="title_generation")
    assert out.fell_back is falls_back, out
    assert out.unhealthy is falls_back, out
