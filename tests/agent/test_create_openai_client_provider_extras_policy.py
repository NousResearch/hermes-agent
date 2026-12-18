"""Regression tests for fail-closed policy enforcement in create_openai_client().

Ensures that ValueError / PermissionError raised by
ProviderProfile.build_client_kwargs_extras() propagate instead of being
swallowed into a silent direct-client fallback, that a provider-supplied
http_client takes precedence over a pre-populated caller http_client, and
that _init_openai_client() does not route around a policy rejection via
init-time fallback providers.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest

from agent.agent_init import _init_openai_client
from agent.agent_runtime_helpers import create_openai_client


def _stub_agent(provider: str = "openai-codex"):
    return SimpleNamespace(
        provider=provider,
        model="gpt-5.4",
        quiet_mode=True,
        _build_keepalive_http_client=MagicMock(return_value=None),
        _client_log_context=MagicMock(return_value=""),
    )


@pytest.mark.parametrize("exc_type", [ValueError, PermissionError])
def test_create_openai_client_propagates_provider_policy_errors(exc_type):
    profile = SimpleNamespace(
        build_client_kwargs_extras=MagicMock(
            side_effect=exc_type("proxy-only policy rejected config")
        )
    )
    agent = _stub_agent()
    with (
        patch("providers.get_provider_profile", return_value=profile),
        patch("agent.process_bootstrap.OpenAI") as mock_openai,
    ):
        with pytest.raises(exc_type, match="proxy-only policy"):
            create_openai_client(
                agent,
                {"api_key": "test-key", "base_url": "https://api.example.com/v1"},
                reason="test",
                shared=False,
            )
    mock_openai.assert_not_called()


def test_create_openai_client_allows_provider_http_client_precedence():
    caller_client = httpx.Client()
    provider_client = httpx.Client(trust_env=False)
    profile = SimpleNamespace(
        build_client_kwargs_extras=MagicMock(
            return_value={"http_client": provider_client}
        )
    )
    agent = _stub_agent()
    try:
        with (
            patch("providers.get_provider_profile", return_value=profile),
            patch(
                "agent.agent_runtime_helpers._provider_supplied_client",
                return_value=None,
            ),
            patch("agent.process_bootstrap.OpenAI") as mock_openai,
        ):
            create_openai_client(
                agent,
                {
                    "api_key": "test-key",
                    "base_url": "https://api.example.com/v1",
                    "http_client": caller_client,
                },
                reason="test",
                shared=False,
            )
        assert mock_openai.call_args.kwargs["http_client"] is provider_client
    finally:
        caller_client.close()
        provider_client.close()


@pytest.mark.parametrize("exc_type", [ValueError, PermissionError])
def test_init_openai_client_does_not_fallback_on_provider_policy_error(exc_type):
    agent = _stub_agent()
    wrapped = RuntimeError("Failed to initialize OpenAI client: policy rejected")
    wrapped.__cause__ = exc_type(
        "Proxy-only mode does not permit unverified fallback providers"
    )
    with (
        patch(
            "agent.agent_init._explicit_client_kwargs",
            return_value={
                "api_key": "test-key",
                "base_url": "https://api.example.com/v1",
            },
        ),
        patch("agent.agent_init._construct_openai_client", side_effect=wrapped),
        patch("agent.agent_init._build_on_init_fallback") as mock_fallback,
    ):
        with pytest.raises(RuntimeError, match="policy rejected"):
            _init_openai_client(
                agent,
                "test-key",
                "https://api.example.com/v1",
                {"provider": "custom", "model": "fallback-model"},
                None,
            )
    mock_fallback.assert_not_called()
