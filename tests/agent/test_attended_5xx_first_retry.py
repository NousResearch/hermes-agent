"""A watched turn's first retry of a server error goes out at once, not after Cloudflare's
boilerplate ``retry_after: 60`` (a TUI turn waited 67 s to its first character on a Nous 502)."""

from unittest.mock import MagicMock

import pytest

from agent.turn_recovery import compute_error_backoff


def _error(status: int) -> Exception:
    # The body Cloudflare returns for an origin 502 on inference-api.nousresearch.com.
    err = Exception(f"Error code: {status}")
    err.status_code = status
    err.body = {"status": status, "cloudflare_error": True, "retryable": True, "retry_after": 60}
    return err


def _wait(platform: str, status: int, retry_count: int) -> float:
    agent = MagicMock(platform=platform)
    agent._client_log_context.return_value = ""
    return compute_error_backoff(
        agent, _error(status), retry_count=retry_count, max_retries=3,
        is_rate_limited=status == 429, is_zai_coding_overload=False,
        base_url="https://inference-api.example.test/v1", model="test/model",
    )


@pytest.mark.parametrize("platform", ["tui", "desktop", "cli"])
def test_attended_first_5xx_retry_is_fast_then_honours_retry_after(platform, monkeypatch):
    monkeypatch.delenv("HERMES_SESSION_SOURCE", raising=False)
    assert _wait(platform, 502, retry_count=1) <= 1.0
    # Only the first retry is fast: a second failure waits out the provider's cooldown.
    assert _wait(platform, 502, retry_count=2) == 60
    # Rate limits keep their Retry-After on every attempt.
    assert _wait(platform, 429, retry_count=1) == 60


@pytest.mark.parametrize("platform", ["cron", "telegram", "subagent"])
def test_unattended_runs_still_honour_5xx_retry_after(platform, monkeypatch):
    monkeypatch.delenv("HERMES_SESSION_SOURCE", raising=False)
    assert _wait(platform, 502, retry_count=1) == 60
