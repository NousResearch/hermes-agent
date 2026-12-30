"""A 429 from a SINGLE-credential custom endpoint is waited out, not surrendered to instantly.

The same-key rate-limit backoff sat inside the credential-pool branch of the ladder
(``if pool_provider and should_rotate_credential``), so a custom endpoint with one key — a
self-hosted vLLM behind an ingress that answers 429 "Too Many Requests" with no
``Retry-After`` — never waited: it surrendered on the first refusal and every auxiliary
caller that fails closed (the smart-approval guardian) turned a momentary throttle into a
human prompt. Measured in the field on 2026-12-29: 15/15 approval prompts were dead calls
caused by gateway throttle, 0 real escalations. The backoff belongs to the verdict, not to
the pool; payment/quota verdicts still never back off, because ``same_key_retry`` excludes
them.

Real ``call_llm`` recovery ladder and a real ``openai.RateLimitError`` carrying the exact
ingress refusal (text/plain, no Retry-After); only the wire client is replaced.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
import openai
import openai.types.chat
import pytest
from openai.types.chat.chat_completion import Choice as ChatCompletionChoice

from agent import auxiliary_rate_limit_backoff as backoff
from agent.auxiliary_client import call_llm

_BASE_URL = "http://127.0.0.1:9/v1"  # never dialed: the client is stubbed
_ANSWER = "APPROVE"
# tests/agent/conftest.py zeroes jittered_backoff for every test in the directory;
# this file asserts on the real schedule. No wall clock is burned: time.sleep is
# captured below, never executed.
pytestmark = pytest.mark.real_retry_backoff


def _ingress_429() -> openai.RateLimitError:
    """The refusal the ingress sends: 429, bare 'Too Many Requests', no Retry-After."""
    response = httpx.Response(
        429, request=httpx.Request("POST", _BASE_URL + "/chat/completions"),
        headers={"content-type": "text/plain"}, content=b"Too Many Requests\n")
    return openai.RateLimitError("Error code: 429 - Too Many Requests", response=response, body=None)


def _completion() -> openai.types.chat.ChatCompletion:
    return openai.types.chat.ChatCompletion(
        id="chatcmpl-stub", object="chat.completion", created=0, model="stub-model",
        choices=[ChatCompletionChoice(
            index=0, finish_reason="stop",
            message=openai.types.chat.ChatCompletionMessage(role="assistant", content=_ANSWER))])


def _run(refuse: int):
    """One-key custom endpoint: the first ``refuse`` requests get the ingress 429.

    Returns ``(served, slept, response_or_error)``.
    """
    client = MagicMock()
    served: list[int] = []
    slept: list[float] = []

    def _create(**_kwargs):
        served.append(1)
        if len(served) <= refuse:
            raise _ingress_429()
        return _completion()

    client.chat.completions.create.side_effect = _create

    with patch("agent.auxiliary_client.resolve_provider_client", return_value=(client, "stub-model")), \
            patch("time.sleep", side_effect=slept.append):
        try:
            resp = call_llm(
                "approval", provider="custom", model="stub-model",
                base_url=_BASE_URL, api_key="***", api_mode="chat_completions",
                temperature=0, max_tokens=16, timeout=15,
                messages=[{"role": "user", "content": "wc -l ~/kb/esb/*.md"}],
            )
            return len(served), slept, resp
        except openai.RateLimitError as exc:
            return len(served), slept, exc


@pytest.mark.parametrize("refuse", [1, backoff.RATE_LIMIT_RETRIES])
def test_transient_429_is_waited_out_and_resent_on_the_same_key(refuse):
    """The single key is refused ``refuse`` times, then answers: the call must arrive."""
    served, slept, resp = _run(refuse)

    assert served == refuse + 1, "the ladder must re-send on the same key, not surrender"
    # The schedule is jittered_backoff(attempt, base=1.0, cap=4.0) plus up to 50% jitter;
    # other machinery also yields sub-second polling sleeps that are not the ladder waiting.
    waits = [w for w in slept if w >= backoff.RATE_LIMIT_BACKOFF_BASE]
    assert len(waits) == refuse, "each re-send must be preceded by a backoff wait"
    assert all(w <= backoff.RATE_LIMIT_BACKOFF_CAP * 1.5 for w in waits), "the wait must stay bounded"
    assert resp.choices[0].message.content == _ANSWER


def test_a_persistent_refusal_still_surrenders_after_the_bound():
    """The wait is bounded: once the retries are spent the error surfaces to the caller."""
    attempts = backoff.RATE_LIMIT_RETRIES + 1
    served, slept, outcome = _run(refuse=attempts)

    assert served == attempts, "the ladder must not retry past RATE_LIMIT_RETRIES"
    waits = [w for w in slept if w >= backoff.RATE_LIMIT_BACKOFF_BASE]
    assert len(waits) == backoff.RATE_LIMIT_RETRIES
    assert isinstance(outcome, openai.RateLimitError), (
        "an endpoint that never recovers must still end in the rate-limit error, not a hang")
