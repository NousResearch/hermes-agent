"""A 429 from a single-key custom endpoint is waited out when no other provider can take the call (#180031).

Real ``call_llm`` recovery ladder over loopback HTTP; only ``time.sleep`` is captured, so no wall clock is burned.
"""
from __future__ import annotations

from unittest.mock import patch

import openai
import pytest

from agent import auxiliary_rate_limit_backoff as backoff
from agent.auxiliary_client import call_llm
from tests.fakes.fake_llm_provider import FakeLLMServer, Raw

# tests/agent/conftest.py zeroes jittered_backoff for the directory; this file asserts on the real schedule.
pytestmark = pytest.mark.real_retry_backoff

# What an ingress in front of vLLM sends: plain text, no Retry-After.
_THROTTLED = Raw(status=429, body="Too Many Requests\n", content_type="text/plain")


def _approval_call(base_url: str) -> tuple[object, list[float]]:
    """``(answer or error, backoff waits)`` for one approval call to a one-key custom endpoint."""
    slept: list[float] = []
    with patch("time.sleep", side_effect=slept.append):
        try:
            out: object = call_llm(
                "approval", provider="custom", model="stub-model", base_url=base_url, api_key="sk-one",
                api_mode="chat_completions", max_tokens=16, timeout=15,
                messages=[{"role": "user", "content": "wc -l notes.md"}]).choices[0].message.content
        except openai.RateLimitError as exc:
            out = exc
    return out, [w for w in slept if w >= backoff.RATE_LIMIT_BACKOFF_BASE]


@pytest.mark.parametrize("refused", [1, backoff.SOLE_KEY_RETRIES, backoff.SOLE_KEY_RETRIES + 1])
def test_sole_key_waits_out_a_throttle_within_a_bound(refused):
    with FakeLLMServer(aux=[_THROTTLED] * refused) as endpoint:
        out, waits = _approval_call(endpoint.base_url)
    recovered = refused <= backoff.SOLE_KEY_RETRIES
    assert isinstance(out, str if recovered else openai.RateLimitError)
    assert len(waits) == min(refused, backoff.SOLE_KEY_RETRIES)


def test_a_ready_fallback_answers_without_any_wait():
    from hermes_cli.config import load_config, save_config
    with FakeLLMServer(aux=[_THROTTLED]) as endpoint, FakeLLMServer() as backup:
        config = load_config()
        config["auxiliary"]["approval"] = {**(config["auxiliary"].get("approval") or {}), "fallback_chain": [
            {"provider": "custom", "model": "backup-model", "base_url": backup.base_url, "api_key": "sk-two"}]}
        save_config(config)
        out, waits = _approval_call(endpoint.base_url)
        assert isinstance(out, str) and waits == []
        assert (len(endpoint.requests), len(backup.requests)) == (1, 1)
