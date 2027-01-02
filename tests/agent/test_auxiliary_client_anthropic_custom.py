"""Tests for agent.auxiliary_client._try_custom_endpoint's anthropic_messages branch.

When a user configures a custom endpoint with ``api_mode: anthropic_messages``
(e.g. MiniMax, Zhipu GLM, LiteLLM in Anthropic-proxy mode), auxiliary tasks
(compression, web_extract, session_search, title generation) must use the
native Anthropic transport rather than being silently downgraded to an
OpenAI-wire client that speaks the wrong protocol.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in (
        "OPENAI_API_KEY", "OPENAI_BASE_URL",
        "ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN",
    ):
        monkeypatch.delenv(key, raising=False)


def _install_anthropic_adapter_mocks():
    """Patch build_anthropic_client so the test doesn't need the SDK."""
    fake_client = MagicMock(name="anthropic_client")
    return patch(
        "agent.anthropic_adapter.build_anthropic_client",
        return_value=fake_client,
    ), fake_client


def test_custom_endpoint_anthropic_messages_builds_anthropic_wrapper():
    """api_mode=anthropic_messages → returns AnthropicAuxiliaryClient, not OpenAI."""
    from agent.auxiliary_client import _try_custom_endpoint, AnthropicAuxiliaryClient

    with patch(
        "agent.auxiliary_client._resolve_custom_runtime",
        return_value=(
            "https://api.minimax.io/anthropic",
            "minimax-key",
            "anthropic_messages",
        ),
    ), patch(
        "agent.auxiliary_client._read_main_model",
        return_value="claude-sonnet-4-6",
    ):
        adapter_patch, _fake_client = _install_anthropic_adapter_mocks()
        with adapter_patch:
            client, model = _try_custom_endpoint()

    assert isinstance(client, AnthropicAuxiliaryClient), (
        "Custom endpoint with api_mode=anthropic_messages must return the "
        f"native Anthropic wrapper, got {type(client).__name__}"
    )
    assert model == "claude-sonnet-4-6"
    # Wrapper should NOT be marked as OAuth — third-party endpoints are
    # always API-key authenticated.
    assert client.api_key == "minimax-key"
    assert client.base_url == "https://api.minimax.io/anthropic"


def test_custom_endpoint_anthropic_messages_falls_back_when_sdk_missing():
    """Graceful degradation when anthropic SDK is unavailable."""
    from agent.auxiliary_client import _try_custom_endpoint

    import_error = ImportError("anthropic package not installed")

    with patch(
        "agent.auxiliary_client._resolve_custom_runtime",
        return_value=("https://api.minimax.io/anthropic", "k", "anthropic_messages"),
    ), patch(
        "agent.auxiliary_client._read_main_model",
        return_value="claude-sonnet-4-6",
    ), patch(
        "agent.anthropic_adapter.build_anthropic_client",
        side_effect=import_error,
    ):
        client, model = _try_custom_endpoint()

    # Should fall back to an OpenAI-wire client rather than returning
    # (None, None) — the tool still needs to do *something*.
    assert client is not None
    assert model == "claude-sonnet-4-6"
    # OpenAI client, not AnthropicAuxiliaryClient.
    from agent.auxiliary_client import AnthropicAuxiliaryClient
    assert not isinstance(client, AnthropicAuxiliaryClient)


def test_custom_endpoint_chat_completions_still_uses_openai_wire():
    """Regression: default path (no api_mode) must remain OpenAI client."""
    from agent.auxiliary_client import _try_custom_endpoint, AnthropicAuxiliaryClient

    with patch(
        "agent.auxiliary_client._resolve_custom_runtime",
        return_value=("https://api.example.com/v1", "key", None),
    ), patch(
        "agent.auxiliary_client._read_main_model",
        return_value="my-model",
    ):
        client, model = _try_custom_endpoint()

    assert client is not None
    assert model == "my-model"
    assert not isinstance(client, AnthropicAuxiliaryClient)


# ---------------------------------------------------------------------------
# A fallback entry's client and destination share one api_mode (#180500 follow-up)
# ---------------------------------------------------------------------------

_FALLBACK_GATEWAY = "http://127.0.0.1:8080"
_FALLBACK_ENTRY = {"provider": "custom", "model": "claude-sonnet-4", "base_url": _FALLBACK_GATEWAY}


@pytest.fixture
def fallback_gateway_config(monkeypatch):
    """The main ``model`` block names an Anthropic-Messages gateway at that URL."""
    model_cfg = {"provider": "custom", "default": "claude-sonnet-4",
                 "base_url": _FALLBACK_GATEWAY, "api_mode": "anthropic_messages"}
    monkeypatch.setattr("hermes_cli.runtime_provider._get_model_config", lambda: dict(model_cfg))
    monkeypatch.setattr("hermes_cli.runtime_provider.load_config", lambda *a, **k: {"model": dict(model_cfg)})


def test_fallback_client_and_destination_agree_on_anthropic_messages(fallback_gateway_config):
    """An OpenAI-wire client would post the planned cache_control sections to /v1/chat/completions."""
    from agent import auxiliary_client as aux

    fake = MagicMock(name="anthropic_client")
    with patch("agent.anthropic_adapter.build_anthropic_client", return_value=fake):
        client, resolved_model = aux._resolve_fallback_entry(dict(_FALLBACK_ENTRY))
    destination = aux._fallback_destination("title", client, resolved_model, "fallback_chain[0](custom)")

    assert isinstance(client, aux.AnthropicAuxiliaryClient), (
        f"the gateway must get the Messages client, not {type(client).__name__}")
    assert destination.api_mode == "anthropic_messages"
    assert getattr(client, "_hermes_fallback_destination", None) == destination


def test_fallback_entry_with_declared_chat_completions_keeps_the_openai_client(fallback_gateway_config):
    """An entry that names its own wire still gets exactly that client and destination mode."""
    from agent import auxiliary_client as aux

    with patch("agent.anthropic_adapter.build_anthropic_client") as build:
        client, resolved_model = aux._resolve_fallback_entry({**_FALLBACK_ENTRY, "api_mode": "chat_completions"})
    destination = aux._fallback_destination("title", client, resolved_model, "fallback_chain[0](custom)")

    assert build.call_count == 0
    assert not isinstance(client, aux.AnthropicAuxiliaryClient)
    assert destination.api_mode == "chat_completions"
