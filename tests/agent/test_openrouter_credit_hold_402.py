"""OpenRouter's in-flight 402 clears by waiting (#102517).

OpenRouter sets credit aside for running requests. When they fill the budget it refuses the next one
with 402 ``in_flight_budget_exhausted`` and a ``Retry-After``; the account still has credit. Every other
402 stays billing: OpenRouter documents that waiting does not clear them.
"""

import json
import os
import time
from pathlib import Path

import pytest

from agent.error_classifier import FailoverReason, classify_api_error
from tests.agent.test_credential_pool_bench_kinds import _bench, _pool, _ProviderError
from tests.e2e.core.history._helpers import NO_BACKGROUND_REVIEW, OFFLINE_CONFIG
from tests.fakes.fake_llm_provider import FakeLLMServer, Raw, Text, write_hermes_home

_IN_FLIGHT = {"reason": "in_flight_budget_exhausted", "limit_source": "openrouter_in_flight_budget"}


def _body(metadata, message="This request would exceed your available credits given your current in-flight "
                            "requests. Retry after in-flight requests settle, or add credits."):
    return {"error": {"message": message, "code": 402, "metadata": metadata}}


def test_turn_waits_out_the_hold_and_resends_the_same_request():
    from run_agent import AIAgent

    home = Path(os.environ["HERMES_HOME"])
    refusal = Raw(status=402, body=json.dumps(_body({**_IN_FLIGHT, "headers": {"Retry-After": "1"}})),
                  content_type="application/json")
    with FakeLLMServer([refusal, Text("answered")]) as srv:
        write_hermes_home(home, srv.base_url, extra_config=OFFLINE_CONFIG + NO_BACKGROUND_REVIEW)
        agent = AIAgent(provider="custom", base_url=srv.base_url, api_key="sk-fake", model="fake-model",
                        session_id="credit-hold-402", quiet_mode=True, platform="cli", skip_memory=True,
                        max_tokens=65536)
        agent._api_max_retries = 2  # the offline config allows one attempt, so nothing would be resent
        started = time.monotonic()
        try:
            result = agent.run_conversation("hi", conversation_history=[], task_id="t")
        finally:
            agent.close()
        first, second = srv.main_requests()
    assert result.get("final_response") == "answered", result
    assert first == second and time.monotonic() - started >= 1


@pytest.mark.parametrize("metadata", [
    {"reason": "weight_exceeds_budget", "limit_source": "openrouter_credits", "headers": {"Retry-After": "120"}},
    {"limit_source": "openrouter_credits"}, {"limit_source": "openrouter_key_limit"}, None,
])
def test_every_other_402_stays_billing(metadata):
    error = _ProviderError(402, _body(metadata, "Insufficient credits. Add credits and try again."), {"Retry-After": "120"})
    result = classify_api_error(error, provider="openrouter")
    assert (result.reason, result.retryable) == (FailoverReason.billing, False)


def test_a_held_key_is_benched_as_throttled_until_the_retry_after(tmp_path, monkeypatch):
    error = _ProviderError(402, _body({**_IN_FLIGHT, "headers": {"Retry-After": "120"}}), {})
    now = time.time()
    benched = _bench(_pool(tmp_path, monkeypatch), error, "sk-or-test-key-0000")
    assert (benched.last_error_code, benched.failure_reason) == (429, "rate_limit")
    assert float(benched.last_error_reset_at) - now == pytest.approx(120, abs=15)


@pytest.mark.parametrize("seconds", ["2", "120"])
def test_an_idle_second_key_takes_over_at_once_and_a_sole_key_waits(tmp_path, monkeypatch, seconds):
    from agent.agent_runtime_helpers import extract_api_error_context
    from agent.credential_pool_model_cooldowns import first_429_rotates

    context = extract_api_error_context(_ProviderError(402, _body({**_IN_FLIGHT, "headers": {"Retry-After": seconds}}), {}))
    pool = _pool(tmp_path, monkeypatch)
    held, *others = pool.entries()
    assert others, "premise: the pool has a second key"
    assert first_429_rotates(context, pool, held, "m", held.base_url)
    monkeypatch.setattr(pool, "candidates", lambda: [held])
    assert not first_429_rotates(context, pool, held, "m", held.base_url)
