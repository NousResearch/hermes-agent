"""Resolved provider identity in the LLM middleware context (#164487).

``provider`` is the config spelling (``nous`` / ``custom`` / ``custom:<name>``); the host resolves it
to ``provider_id`` (+ ``provider_id_source``) so provider-keyed middleware can key its state on one
identity instead of re-deriving it from a URL or guessing across providers. Configured
``providers:`` / ``custom_providers:`` entries keep the canonical ``custom:<key>`` namespace so an
endpoint whose key collides with a built-in alias cannot collapse onto the built-in's identity.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from hermes_cli.middleware import provider_identity

RELAY = "http://127.0.0.1:9999/v1"


def _write_config(config: dict) -> None:
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text(json.dumps(config))


@pytest.mark.parametrize(("provider", "kwargs", "expected"), [
    ("nous", {}, ("nous", "builtin")),
    ("custom:nous", {}, ("nous", "alias")),
    ("custom:opencode-go", {}, ("opencode-go", "alias")),
    ("custom:my-proxy", {}, ("custom:my-proxy", "custom")),
    ("custom", {"base_url": "https://inference-api.nousresearch.com/v1"}, ("nous", "alias")),
    ("custom", {"base_url": "https://opencode.ai/zen/go/v1"}, ("opencode-go", "alias")),
    ("custom", {"requested": "custom:opencode-go"}, ("opencode-go", "alias")),
    ("custom", {"base_url": "http://localhost:11434/v1"}, ("custom", "custom")),
    ("custom", {}, ("custom", "custom")),
    ("", {}, ("", "")),
])
def test_provider_identity_resolves_the_config_spelling(provider, kwargs, expected):
    assert provider_identity(provider, **kwargs) == expected


@pytest.mark.parametrize("name", ["kimi", "nous"])
@pytest.mark.parametrize("requested", ["custom:{name}", "{name}"])
def test_configured_entry_colliding_with_builtin_keeps_custom_namespace(name, requested):
    """A configured ``providers:`` entry wins over a built-in alias/name of the same spelling."""
    from hermes_cli.runtime_provider import canonical_custom_identity, resolve_runtime_provider

    _write_config({
        "model": {"provider": f"custom:{name}", "default": "test-model"},
        "providers": {
            name: {
                "name": f"{name.title()} Relay",
                "api": RELAY,
                "api_key": f"{name}-key-1234",
                "default_model": "test-model",
                "models": ["test-model"],
            }
        },
    })
    requested = requested.format(name=name)
    rt = resolve_runtime_provider(requested=requested, target_model="test-model")

    assert rt["provider"] == "custom"
    assert rt["base_url"].rstrip("/") == RELAY
    assert rt["api_key"] == f"{name}-key-1234"
    assert rt["source"].startswith("pool:custom:")
    assert canonical_custom_identity(base_url=RELAY, model="test-model") == f"custom:{name}"
    assert provider_identity(
        rt["provider"], base_url=rt["base_url"], model="test-model",
        requested=rt["requested_provider"],
    ) == (f"custom:{name}", "custom")


def test_bare_custom_at_url_owned_by_configured_entry_uses_owner_identity():
    from hermes_cli.runtime_provider import resolve_runtime_provider

    _write_config({
        "model": {"provider": "custom", "base_url": RELAY, "default": "test-model"},
        "providers": {
            "kimi": {
                "name": "Kimi Relay",
                "api": RELAY,
                "api_key": "kimi-key-1234",
                "models": ["test-model"],
            }
        },
    })
    rt = resolve_runtime_provider(requested="custom", target_model="test-model")

    assert rt["provider"] == "custom"
    assert rt["base_url"].rstrip("/") == RELAY
    assert rt["api_key"] == "kimi-key-1234"
    assert provider_identity(
        rt["provider"], base_url=rt["base_url"], model="test-model",
        requested=rt["requested_provider"],
    ) == ("custom:kimi", "custom")


def test_bare_custom_shared_url_disambiguates_by_model():
    from hermes_cli.runtime_provider import canonical_custom_identity, resolve_runtime_provider

    _write_config({
        "model": {"provider": "custom", "base_url": RELAY, "default": "model-b"},
        "providers": {
            "first": {
                "name": "First", "api": RELAY, "api_key": "first-key-1234",
                "models": ["model-a"],
            },
            "second": {
                "name": "Second", "api": RELAY, "api_key": "second-key-1234",
                "models": ["model-b"],
            },
        },
    })
    rt = resolve_runtime_provider(requested="custom", target_model="model-b")

    assert rt["provider"] == "custom"
    assert rt["base_url"].rstrip("/") == RELAY
    for model, expected in (
        ("model-a", "custom:first"),
        ("model-b", "custom:second"),
        ("unlisted", "custom:first"),
    ):
        assert canonical_custom_identity(base_url=RELAY, model=model) == expected
        assert provider_identity(
            rt["provider"], base_url=rt["base_url"], model=model,
            requested=rt["requested_provider"],
        ) == (expected, "custom")


def test_fallback_activation_from_primary_custom_entry_to_custom_entry():
    from agent.chat_completion_helpers import try_activate_fallback
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from run_agent import AIAgent

    primary_url = "http://127.0.0.1:9998/v1"
    fallback_url = "http://127.0.0.1:9997/v1"
    _write_config({
        "model": {"provider": "custom:primaryp", "default": "primary-model"},
        "providers": {
            "primaryp": {
                "name": "Primary", "api": primary_url, "api_key": "primary-key-1234",
                "default_model": "primary-model", "models": ["primary-model"],
            },
            "fallbackp": {
                "name": "Fallback", "api": fallback_url, "api_key": "fallback-key-1234",
                "default_model": "fallback-model", "models": ["fallback-model"],
            },
        },
    })
    rt = resolve_runtime_provider(requested="custom:primaryp", target_model="primary-model")
    assert rt["provider"] == "custom"
    assert rt["requested_provider"] == "custom:primaryp"
    assert provider_identity(
        rt["provider"], base_url=rt["base_url"], model="primary-model",
        requested=rt["requested_provider"],
    ) == ("custom:primaryp", "custom")

    with patch("agent.process_bootstrap.OpenAI") as mock_openai:
        mock_openai.return_value = MagicMock()
        agent = AIAgent(
            api_key=rt["api_key"], base_url=rt["base_url"], model="primary-model",
            provider=rt["provider"], requested_provider=rt["requested_provider"],
            quiet_mode=True, skip_context_files=True, skip_memory=True,
            fallback_model={"provider": "custom:fallbackp", "model": "fallback-model"},
        )

    assert try_activate_fallback(agent) is True
    # Runtime fallback activation writes the raw ``custom:<name>`` spelling on both fields; the
    # canonical configured-entry identity resolves it to the same namespace as the primary.
    assert agent.provider == "custom:fallbackp"
    assert agent.requested_provider == "custom:fallbackp"
    assert agent.base_url.rstrip("/") == fallback_url
    assert agent.model == "fallback-model"
    assert agent.api_key == "fallback-key-1234"
    assert provider_identity(
        agent.provider, base_url=agent.base_url, model=agent.model,
        requested=agent.requested_provider,
    ) == ("custom:fallbackp", "custom")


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
    monkeypatch.setattr("hermes_cli.plugins.has_middleware",
                        lambda kind: kind == middleware.LLM_REQUEST_MIDDLEWARE)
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
    monkeypatch.setattr("hermes_cli.plugins.has_middleware",
                        lambda kind: kind == middleware.LLM_EXECUTION_MIDDLEWARE)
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


def test_call_sites_skip_identity_resolution_without_middleware(monkeypatch):
    from agent import turn_api_call
    from agent.turn_api_request import build_request_payload
    from hermes_cli import middleware

    calls = []

    def record(*args, **kwargs):
        calls.append((args, kwargs))
        return "", ""

    monkeypatch.setattr(middleware, "provider_identity", record)
    monkeypatch.setattr("hermes_cli.plugins.has_middleware", lambda kind: False)
    monkeypatch.setattr(turn_api_call, "bind_turn_trace", lambda agent: None)
    monkeypatch.setattr(turn_api_call, "_should_stream", lambda agent: False)
    monkeypatch.setattr(middleware, "run_llm_execution_middleware",
                        lambda request, next_call, **context: MagicMock())

    agent = _agent("nous", "https://inference-api.nousresearch.com/v1")
    agent._empty_content_retries = 0
    build_request_payload(
        agent, api_messages=[{"role": "user", "content": "hi"}], _moa_prepared_request=None,
        tools_for_api=agent.tools, system_message="", api_call_count=1, api_request_id="r",
        effective_task_id="t", turn_id="u",
    )
    stub = SimpleNamespace(
        provider="custom", requested_provider="custom:kimi", base_url="", model="m",
        api_mode="chat_completions", session_id="s", platform="cli",
        _pending_redirect=False, _has_pending_redirect=lambda: False,
    )
    verdict = turn_api_call.perform_api_call(
        stub, api_kwargs={"model": "m"}, _original_api_kwargs={"model": "m"},
        _llm_middleware_trace=[], _moa_prepared_request=None, _retry=SimpleNamespace(),
        thinking_spinner=None, retry_count=0, api_call_count=1, api_request_id="r",
        effective_task_id="t", turn_id="u", interrupted=False,
    )
    assert verdict.action == "fallthrough"
    assert calls == []


def test_execution_call_site_identity_failure_fails_open(monkeypatch):
    """A provider-identity lookup failure must not stop the provider call."""
    from agent import turn_api_call
    from hermes_cli import middleware

    def boom(*args, **kwargs):
        raise RuntimeError("identity lookup failed")

    seen = {}

    def capture(request, next_call, **context):
        seen.update(context)
        return MagicMock()

    monkeypatch.setattr(middleware, "provider_identity", boom)
    monkeypatch.setattr(middleware, "run_llm_execution_middleware", capture)
    monkeypatch.setattr("hermes_cli.plugins.has_middleware",
                        lambda kind: kind == middleware.LLM_EXECUTION_MIDDLEWARE)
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
    assert (seen["provider_id"], seen["provider_id_source"]) == ("", "")
