"""A watched turn's first Cloudflare-generated 5xx page retries at once, not after the page's
boilerplate ``retry_after: 60`` (a TUI turn waited 67 s to its first character on a Nous 502).
A cooldown the provider itself sent (a ``Retry-After`` header, a 429/503/529) is still honoured."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent.turn_recovery import compute_error_backoff

# The body Cloudflare returned for an origin 502 on inference-api.nousresearch.com.
_CF_PAGE = {"status": 502, "cloudflare_error": True, "retryable": True, "retry_after": 60}


def _error(status: int, body: dict, headers: dict | None = None) -> Exception:
    err = Exception(f"Error code: {status}")
    err.status_code, err.body = status, body
    err.response = SimpleNamespace(status_code=status, headers=headers or {})
    return err


def _agent(platform: str) -> MagicMock:
    agent = MagicMock(platform=platform, _edge_page_fast_retry_used=False)
    agent._client_log_context.return_value = ""
    return agent


def _wait(agent, err: Exception) -> float:
    return compute_error_backoff(
        agent, err, retry_count=1, max_retries=3, is_rate_limited=False, is_zai_coding_overload=False,
        base_url="https://inference-api.example.test/v1", model="test/model",
    )


@pytest.mark.parametrize("platform", ["tui", "desktop", "cli"])
def test_attended_turn_retries_a_cloudflare_page_fast_once_per_turn(platform, monkeypatch):
    monkeypatch.delenv("HERMES_SESSION_SOURCE", raising=False)
    agent = _agent(platform)
    # A cooldown the provider chose is honoured and does not spend the turn's fast retry.
    assert _wait(agent, _error(502, {"error": "bad gateway"}, {"Retry-After": "60"})) == 60
    # A header that differs from the Cloudflare body's value came from the origin.
    assert _wait(agent, _error(502, _CF_PAGE, {"Retry-After": "120"})) == 120
    # Not a 5xx page: a 400, or a 429/529 the classifier reads as "overloaded" (is_rate_limited=False).
    assert _wait(agent, _error(400, {**_CF_PAGE, "status": 400})) == 60
    assert _wait(agent, _error(429, {**_CF_PAGE, "status": 429, "message": "overloaded"})) == 60
    assert _wait(agent, _error(529, {"error": {"type": "overloaded_error"}, "retry_after": 60})) == 60
    # Cloudflare echoes the body's retry_after in a Retry-After header: still its boilerplate.
    assert _wait(agent, _error(502, _CF_PAGE, {"Retry-After": "60"})) <= 1.0
    # Once per turn: a second page in the same turn (any recovery cycle, retry_count restarted
    # at 1) waits out the cooldown.
    assert _wait(agent, _error(502, _CF_PAGE)) == 60
    # A page without the header is fast too (a fresh turn).
    assert _wait(_agent(platform), _error(502, _CF_PAGE)) <= 1.0


@pytest.mark.parametrize("platform", ["cron", "telegram", "subagent"])
def test_unattended_runs_still_honour_a_cloudflare_page_retry_after(platform, monkeypatch):
    monkeypatch.delenv("HERMES_SESSION_SOURCE", raising=False)
    assert _wait(_agent(platform), _error(502, _CF_PAGE)) == 60
