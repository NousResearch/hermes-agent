"""A 403 that says "try again later" is retried on the same key, not read as a bad key.

Proxies soft-throttle with 403 and the reset window in the body (#42167); relays wrap a
transient upstream failure as 403 ``server_error`` (#117869). Both used to abort the turn on
attempt 1 with API-key guidance.
"""

import json
import time
from unittest.mock import patch

import pytest

from agent.error_classifier import FailoverReason, classify_api_error

THROTTLE = {"error": {"message": "[kiro/claude-opus-4.8] [403]: HTTP 403 (reset after 2m)"}}
RELAY_BLIP = {"error": {"type": "server_error", "code": "server_error",
                        "message": "Upstream request failed: [server_error] Upstream response was not valid JSON"}}


@pytest.mark.parametrize("body", [THROTTLE, RELAY_BLIP], ids=["reset-after", "relay-blip"])
def test_transient_403_retries_the_same_route_and_recovers(tmp_path, monkeypatch, body):
    from run_agent import AIAgent
    from tests.fakes.fake_llm_provider import FakeLLMServer, Raw, Text, write_hermes_home

    with FakeLLMServer([Raw(body=json.dumps(body), status=403), Text("recovered")]) as primary:
        home = write_hermes_home(tmp_path / ".hermes", primary.base_url)
        config = home / "config.yaml"  # one retry after the 403 (the fake home allows none)
        config.write_text(config.read_text().replace("api_max_retries: 1", "api_max_retries: 2"))
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = AIAgent(model="test-model", provider="custom", base_url=primary.base_url, api_key="fake-key",
                        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["memory"])
        with patch("agent.retry_utils.jittered_backoff", return_value=0.0):
            result = agent.run_conversation("hello")
        assert result["final_response"] == "recovered"
        assert len(primary.main_requests()) == 2


class _APIError(Exception):
    def __init__(self, message, status_code=403, body=None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body or {}


def test_403_relay_blip_is_transient_not_auth():
    result = classify_api_error(_APIError("Forbidden", body=RELAY_BLIP), provider="custom")
    assert result.reason == FailoverReason.overloaded
    assert result.retryable is True and result.should_rotate_credential is False


@pytest.mark.parametrize("error", [
    {"type": "server_error", "message": "Forbidden"},
    # The same relay wrapper around a wall retrying cannot fix (#117869 comment).
    {"type": "server_error", "code": "server_error",
     "message": "Upstream request failed: An active OpenCode Go subscription is required to use Go models."},
])
def test_403_server_error_without_the_relay_blip_stays_auth(error):
    result = classify_api_error(_APIError("Forbidden", body={"error": error}), provider="custom")
    assert result.reason == FailoverReason.auth
    assert result.retryable is False


def test_403_with_a_reset_window_is_a_rate_limit_not_auth():
    """A proxy soft throttle as 403 with the window in the body retries like a 429 (#42167)."""
    e = _APIError("Error code: 403 - [kiro/claude-opus-4.8] [403]: HTTP 403 (reset after 2m)")
    result = classify_api_error(e, provider="custom", model="kr/claude-opus-4.8")
    assert result.reason == FailoverReason.rate_limit
    assert result.retryable is True
    assert 100 < result.error_context["reset_at"] - time.time() <= 120
