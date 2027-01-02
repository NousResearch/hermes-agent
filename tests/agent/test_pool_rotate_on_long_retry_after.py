"""A 429 whose provider reset outlasts a live wait rotates the pool on the FIRST hit (#147070).

Anthropic answers a spent account window with 429 + a ``Retry-After`` of minutes, and not always with the
unified plan-window headers. The retry-once-then-rotate ladder sat that wait out (capped at 600 s) on the
spent credential while a second pooled account stood idle; a short wait still gets its one retry first.

Real ``anthropic`` errors, the real ``extract_api_error_context`` the turn loop feeds the pool, a real
``CredentialPool``.
"""
from __future__ import annotations

import time

import anthropic
import httpx
import pytest

from agent.agent_runtime_helpers import extract_api_error_context, recover_with_credential_pool
from agent.credential_pool import CredentialPool, PooledCredential
from agent.error_classifier import classify_api_error
from agent.turn_recovery import recover_after_classification
from agent.turn_retry_state import TurnRetryState

_MSG = "This request would exceed your account's rate limit. Please try again later."


def _entry(entry_id: str, priority: int) -> PooledCredential:
    return PooledCredential.from_dict("anthropic", {
        "id": entry_id, "label": entry_id, "auth_type": "oauth", "priority": priority,
        "access_token": f"sk-ant-oat01-{entry_id}", "refresh_token": f"rt-{entry_id}",
        "base_url": "https://api.anthropic.com", "source": "manual",
        "expires_at_ms": int((time.time() + 30 * 86400) * 1000),
    })


def _429(*, retry_after=None, message=_MSG, top_level_retry_after=None) -> anthropic.RateLimitError:
    body = {"type": "error", "error": {"type": "rate_limit_error", "message": message}}
    if top_level_retry_after is not None:
        body["retry_after"] = top_level_retry_after
    headers = {"retry-after": str(retry_after)} if retry_after is not None else {}
    response = httpx.Response(429, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"),
                              json=body, headers=headers)
    return anthropic.RateLimitError(f"Error code: 429 - {body}", response=response, body=body)


class _Agent:
    log_prefix, provider, api_mode = "", "anthropic", "anthropic_messages"
    base_url, model = "https://api.anthropic.com", "claude-opus-5-5"
    _fallback_activated = False

    def __init__(self, pool: CredentialPool):
        self._credential_pool = pool
        first = pool.select()
        self._credential_pool_entry_id, self.api_key = first.id, first.runtime_api_key

    def _recover_with_credential_pool(self, **kwargs):
        return recover_with_credential_pool(self, **kwargs)

    def _swap_credential(self, entry):
        self._credential_pool_entry_id, self.api_key = entry.id, entry.runtime_api_key
        return True

    def __getattr__(self, name):  # the other recovery rungs this 429 passes through are no-ops here
        return lambda *args, **kwargs: None


@pytest.mark.parametrize("error, rotates_now", [
    (_429(retry_after=524), True),
    (_429(top_level_retry_after=168), True),  # a body-level retry_after beside the nested error object
    (_429(message="Rate limit reached. Resets in 3 minutes."), True),
    (_429(retry_after=5), False),
    (_429(message="Rate limit reached. Retry after 5 seconds."), False),
    (_429(retry_after=5, message="Rate limit reached. Resets in 3 minutes."), False),  # the header wins
    (_429(retry_after=5, top_level_retry_after=168), False),  # over a body retry_after too
    (_429(), False),
])
def test_first_429_rotates_only_when_the_provider_reset_outlasts_a_live_wait(error, rotates_now):
    agent = _Agent(CredentialPool(provider="anthropic", entries=[_entry("acct1", 0), _entry("acct2", 1)]))
    classified = classify_api_error(error, provider=agent.provider, model=agent.model)

    retry_now, rotated = recover_after_classification(
        agent, error, classified, TurnRetryState(), status_code=429,
        error_context=extract_api_error_context(error), messages=[], api_messages=[],
    )

    assert (bool(retry_now and rotated), agent._credential_pool_entry_id) == (
        (True, "acct2") if rotates_now else (False, "acct1"))


def test_a_sole_credential_stays_selectable_after_a_long_retry_after():
    """With nothing to rotate to, a long reset keeps the retry-once ladder: the only credential is not
    benched, so the next selection still hands it back."""
    pool = CredentialPool(provider="anthropic", entries=[_entry("acct1", 0)])
    agent, error = _Agent(pool), _429(retry_after=600)

    recover_after_classification(
        agent, error, classify_api_error(error, provider=agent.provider, model=agent.model), TurnRetryState(),
        status_code=429, error_context=extract_api_error_context(error), messages=[], api_messages=[],
    )

    assert getattr(pool.select(model=agent.model), "id", None) == "acct1"
