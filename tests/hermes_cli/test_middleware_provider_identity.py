"""Resolved provider identity in the LLM middleware context (#164487).

``provider`` is the config spelling (``nous`` / ``custom`` / ``custom:<name>``); the host resolves it
to ``provider_id`` (+ ``provider_id_source``) so provider-keyed middleware can key its state on one
identity instead of re-deriving it from a URL or guessing across providers.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from hermes_cli.middleware import provider_identity


@pytest.mark.parametrize(("provider", "kwargs", "expected"), [
    ("nous", {}, ("nous", "builtin")),
    ("custom:nous", {}, ("nous", "alias")),
    ("custom:opencode-go", {}, ("opencode-go", "alias")),
    ("custom:my-proxy", {}, ("my-proxy", "custom")),
    ("custom", {"base_url": "https://inference-api.nousresearch.com/v1"}, ("nous", "alias")),
    ("custom", {"base_url": "https://opencode.ai/zen/go/v1"}, ("opencode-go", "alias")),
    ("custom", {"requested": "custom:opencode-go"}, ("opencode-go", "alias")),
    ("custom", {"base_url": "http://localhost:11434/v1"}, ("custom", "custom")),
    ("custom", {}, ("custom", "custom")),
    ("", {}, ("", "")),
])
def test_provider_identity_resolves_the_config_spelling(provider, kwargs, expected):
    assert provider_identity(provider, **kwargs) == expected


def _agent(provider, base_url="", **kwargs):
    from run_agent import AIAgent

    with patch("agent.process_bootstrap.OpenAI") as mock_openai:
        mock_openai.return_value = MagicMock()
        return AIAgent(api_key="***", base_url=base_url, provider=provider,
                       model="deepseek/deepseek-v4.1-flash-1214", quiet_mode=True,
                       skip_context_files=True, skip_memory=True, **kwargs)


def test_llm_request_middleware_context_carries_resolved_provider_id(monkeypatch):
    from hermes_cli import middleware
    from agent.turn_api_request import build_request_payload

    seen = {}

    def capture(request, **context):
        seen.update(context)
        return middleware.RequestMiddlewareResult(payload=request, original_payload=request)

    monkeypatch.setattr(middleware, "apply_llm_request_middleware", capture)
    agent = _agent("nous", "https://inference-api.nousresearch.com/v1")
    agent._empty_content_retries = 0
    build_request_payload(
        agent, api_messages=[{"role": "user", "content": "hi"}], _moa_prepared_request=None,
        tools_for_api=agent.tools, system_message="", api_call_count=1, api_request_id="r",
        effective_task_id="t", turn_id="u",
    )
    assert seen["provider"] == "nous"
    assert (seen["provider_id"], seen["provider_id_source"]) == ("nous", "builtin")


def test_llm_execution_middleware_context_carries_resolved_provider_id(monkeypatch):
    from agent import turn_api_call
    from hermes_cli import middleware

    seen = {}

    def capture(request, next_call, **context):
        seen.update(context)
        return MagicMock()

    monkeypatch.setattr(middleware, "run_llm_execution_middleware", capture)
    monkeypatch.setattr(turn_api_call, "bind_turn_trace", lambda agent: None)
    monkeypatch.setattr(turn_api_call, "_should_stream", lambda agent: False)
    agent = SimpleNamespace(
        provider="custom", requested_provider="custom:nous", base_url="", model="m",
        api_mode="chat_completions", session_id="s", platform="cli",
        _pending_redirect=False, _has_pending_redirect=lambda: False,
    )
    verdict = turn_api_call.perform_api_call(
        agent, api_kwargs={"model": "m"}, _original_api_kwargs={"model": "m"},
        _llm_middleware_trace=[], _moa_prepared_request=None, _retry=SimpleNamespace(),
        thinking_spinner=None, retry_count=0, api_call_count=1, api_request_id="r",
        effective_task_id="t", turn_id="u", interrupted=False,
    )
    assert verdict.action == "fallthrough"
    assert seen["provider"] == "custom"
    assert (seen["provider_id"], seen["provider_id_source"]) == ("nous", "alias")
