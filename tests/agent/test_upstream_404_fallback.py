"""Regression for #164170: a relay without a serving upstream should fail over immediately."""

import json

import httpx
import openai

from agent.error_classifier import FailoverReason, classify_api_error
from tests.e2e.core.history._helpers import NO_BACKGROUND_REVIEW, OFFLINE_CONFIG
from tests.fakes.fake_llm_provider import FakeLLMServer, Raw, Text, write_hermes_home


_UPSTREAM_UNAVAILABLE = {"error": {"message": "No credentials are serving test-model right now"}}


def test_upstream_credentials_404_has_availability_verdict():
    error = openai.NotFoundError(
        "Not Found",
        response=httpx.Response(404, request=httpx.Request("POST", "http://127.0.0.1/v1/chat/completions")),
        body=_UPSTREAM_UNAVAILABLE,
    )
    verdict = classify_api_error(error)
    assert verdict.reason == FailoverReason.upstream_unavailable
    assert verdict.should_fallback is True
    assert verdict.retryable is False
    assert verdict.should_rotate_credential is False


def test_upstream_credentials_404_uses_configured_fallback_before_retrying(tmp_path, monkeypatch):
    from hermes_cli.config import load_config
    from hermes_cli.fallback_config import get_fallback_chain
    from run_agent import AIAgent

    with (
        FakeLLMServer([Raw(body=json.dumps(_UPSTREAM_UNAVAILABLE), status=404), Text("primary retry answered")]) as primary,
        FakeLLMServer([Text("fallback answered")]) as fallback,
    ):
        home = write_hermes_home(
            tmp_path / ".hermes",
            primary.base_url,
            extra_config=OFFLINE_CONFIG + NO_BACKGROUND_REVIEW + (
                "fallback_providers:\n"
                "  - provider: custom\n"
                "    model: fallback-model\n"
                f"    base_url: {fallback.base_url}\n"
                "    api_key: sk-fake-fallback\n"
            ),
        )
        config = home / "config.yaml"
        config.write_text(
            config.read_text(encoding="utf-8").replace("api_max_retries: 1", "api_max_retries: 2"),
            encoding="utf-8",
        )
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = AIAgent(
            model="test-model", provider="custom", base_url=primary.base_url, api_key="sk-fake",
            fallback_model=get_fallback_chain(load_config()),
            quiet_mode=True, skip_context_files=True, skip_memory=True,
        )
        try:
            result = agent.run_conversation("hello")
        finally:
            agent.close()

        assert result["final_response"] == "fallback answered"
        assert len(primary.main_requests()) == 1
        assert [request["model"] for request in fallback.main_requests()] == ["fallback-model"]
