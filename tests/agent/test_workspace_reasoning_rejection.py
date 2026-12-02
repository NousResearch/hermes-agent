"""Workspace reasoning restrictions fail without retrying, mutating effort or switching models."""

import json
from unittest.mock import patch

import httpx
import openai
import pytest

from agent.error_classifier import FailoverReason, classify_api_error

BODY = {"error": {
    "type": "invalid_request_error", "code": "reasoning_effort_not_allowed",
    "message": "This reasoning level isn't available for the selected model in your workspace. "
               "Choose an available reasoning level or another model.",
}}


def rejection(status=403, shape="full"):
    body = BODY if shape == "full" else {"error": {shape: BODY["error"][shape]}}
    return openai.APIStatusError(
        "Rejected request", response=httpx.Response(status, request=httpx.Request("POST", "https://chatgpt.com")),
        body=body,
    )


@pytest.mark.parametrize("status", [400, 403])
@pytest.mark.parametrize("shape", ["full", "code", "message"])
def test_workspace_refusal_is_a_terminal_configuration_failure(status, shape):
    verdict = classify_api_error(rejection(status, shape), provider="openai-codex", model="gpt-6.1-terra")
    assert verdict.reason == FailoverReason.reasoning_configuration
    assert not any([verdict.retryable, verdict.should_compress, verdict.should_fallback, verdict.should_rotate_credential])
    assert not verdict.is_auth


@pytest.mark.parametrize("enabled", [False, True])
def test_main_failure_keeps_settings_and_configured_fallback_unused(tmp_path, monkeypatch, enabled):
    from agent.error_surface import build_error_surface_from_result
    from run_agent import AIAgent
    from tests.fakes.fake_llm_provider import FakeLLMServer, Raw, Text, write_hermes_home

    config = {"enabled": enabled, "effort": "high" if enabled else "none"}
    with FakeLLMServer([Raw(body=json.dumps(BODY), status=403), Text("configured level works")]) as primary, \
         FakeLLMServer([Text("must not fall back")]) as fallback:
        home = write_hermes_home(tmp_path / ".hermes", primary.base_url)
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = AIAgent(model="test-model", provider="custom", base_url=primary.base_url, api_key="fake-key",
                        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["memory"],
                        reasoning_config=config, fallback_model={"provider": "custom", "model": "fallback-model",
                        "base_url": fallback.base_url, "api_key": "fake-fallback-key"})
        with patch.object(agent, "_try_refresh_codex_client_credentials") as refresh:
            failed = agent.run_conversation("hello")
            assert failed["failed"] and not failed["completed"]
            assert "reasoning_effort" in failed["final_response"]
            surface = build_error_surface_from_result(failed, provider="openai-codex", model="gpt-6.1-terra")
            assert surface["layer"] != "auth" and not surface["retryable"]
            assert len(primary.main_requests()) == 1
            assert agent.reasoning_config == config
            assert not getattr(agent, "_reasoning_disable_rejected", False)
            assert not getattr(agent, "_reasoning_effort_rejected", False)
            agent.reasoning_config = {"enabled": True, "effort": "medium"}
            fixed = agent.run_conversation("try the configured level")
        assert fixed["final_response"] == "configured level works"
        assert [r["reasoning_effort"] for r in primary.main_requests()] == [config["effort"], "medium"]
        assert fallback.main_requests() == []
        refresh.assert_not_called()
