"""Tests for acp_adapter.auth and the editor's ``authenticate`` call."""

import asyncio

import pytest

from acp_adapter.auth import TERMINAL_SETUP_AUTH_METHOD_ID, detect_provider
from acp_adapter.gateway_server import GatewayACPAgent

class TestDetectProviderPresence:

    def test_has_provider_false_without_credentials(self, monkeypatch):
        monkeypatch.setattr(
            "hermes_cli.runtime_provider.resolve_runtime_provider",
            lambda: {"provider": "openrouter", "api_key": ""},
        )
        assert detect_provider() is None

class TestDetectProvider:
    def test_detect_openrouter(self, monkeypatch):
        monkeypatch.setattr(
            "hermes_cli.runtime_provider.resolve_runtime_provider",
            lambda: {"provider": "openrouter", "api_key": "sk-or-test"},
        )
        assert detect_provider() == "openrouter"


@pytest.mark.parametrize("provider, method_id, accepted", [
    ("openrouter", "openrouter", True),
    ("openrouter", " OpenRouter ", True),
    ("openrouter", "totally-invalid-method", False),
    ("openrouter", TERMINAL_SETUP_AUTH_METHOD_ID, True),
    ("openrouter", None, False),
    (None, "openrouter", False),
    (None, TERMINAL_SETUP_AUTH_METHOD_ID, False),
])
def test_authenticate_accepts_only_an_advertised_method_once_credentials_resolve(
    monkeypatch, provider, method_id, accepted,
):
    monkeypatch.setattr("acp_adapter.auth.detect_provider", lambda: provider)
    assert (asyncio.run(GatewayACPAgent().authenticate(method_id)) is not None) is accepted
