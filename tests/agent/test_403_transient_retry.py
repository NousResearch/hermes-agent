"""A 403 that says "try again later" is retried on the same key, not reported as a bad key.

Proxies soft-throttle with 403 and the reset window in the body (#42167); relays wrap a
transient upstream failure as 403 ``server_error`` (#117869). Both used to abort the turn on
attempt 1 with API-key guidance.
"""

import json
from unittest.mock import patch

import pytest

THROTTLE = {"error": {"message": "[kiro/claude-opus-4.8] [403]: HTTP 403 (reset after 2m)"}}
RELAY_BLIP = {"error": {"type": "server_error", "code": "server_error",
                        "message": "Upstream request failed: [server_error] Upstream response was not valid JSON"}}


@pytest.mark.parametrize("body", [THROTTLE, RELAY_BLIP], ids=["reset-after", "relay-blip"])
def test_transient_403_retries_the_same_route_and_recovers(tmp_path, monkeypatch, body):
    from run_agent import AIAgent
    from tests.fakes.fake_llm_provider import FakeLLMServer, Raw, Text, write_hermes_home

    with FakeLLMServer([Raw(body=json.dumps(body), status=403), Text("recovered")]) as primary:
        home = write_hermes_home(tmp_path / ".hermes", primary.base_url)
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = AIAgent(model="test-model", provider="custom", base_url=primary.base_url, api_key="fake-key",
                        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["memory"])
        with patch("agent.retry_utils.jittered_backoff", return_value=0.0):
            result = agent.run_conversation("hello")
        assert result["final_response"] == "recovered"
        assert len(primary.main_requests()) == 2
