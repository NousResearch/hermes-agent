from __future__ import annotations

import pytest

from agent.connector_provider import ConnectorProvider, PortalConnectorProvider
from agent import connector_provider_registry as reg
from tools.connectors.gateway.config import ConnectorConfig, connectors_available


class FakeProvider(ConnectorProvider):
    def __init__(self, name="acme", available=True):
        self.name = name
        self.available = available
        self.clients = []

    def is_available(self) -> bool:
        return self.available

    def create_client(self, *, creates_guest=False, initiator=None, call=None):
        client = {"creates_guest": creates_guest, "initiator": initiator, "call": call}
        self.clients.append(client)
        return client


@pytest.fixture(autouse=True)
def clean_registry(monkeypatch):
    reg._reset_for_tests()
    monkeypatch.delenv("HERMES_CONNECTOR_PROVIDER", raising=False)
    monkeypatch.setattr(reg, "_configured_provider_name", lambda: "nous_portal")
    yield
    reg._reset_for_tests()


def test_default_provider_is_native_portal(monkeypatch):
    pytest.importorskip("tools.connectors.gateway.config")
    provider = reg.get_active_provider()
    assert isinstance(provider, PortalConnectorProvider)
    assert provider.name == "nous_portal"


def test_plugin_provider_selected_and_creates_client(monkeypatch):
    provider = FakeProvider("acme")
    reg.register_provider(provider)
    monkeypatch.setattr(reg, "_configured_provider_name", lambda: "acme")
    active = reg.get_active_provider()
    assert active is provider
    client = active.create_client(creates_guest=False, initiator="agent_tool", call="cb")
    assert client == {"creates_guest": False, "initiator": "agent_tool", "call": "cb"}


def test_missing_or_unavailable_configured_provider_fails_closed(monkeypatch):
    monkeypatch.setattr(reg, "_configured_provider_name", lambda: "missing")
    with pytest.raises(RuntimeError, match="not installed"):
        reg.get_active_provider()
    provider = FakeProvider("acme", available=False)
    reg.register_provider(provider)
    monkeypatch.setattr(reg, "_configured_provider_name", lambda: "acme")
    with pytest.raises(RuntimeError, match="unavailable"):
        reg.get_active_provider()


def test_availability_uses_configured_provider(monkeypatch):
    provider = FakeProvider("acme", available=True)
    reg.register_provider(provider)
    monkeypatch.setenv("HERMES_CONNECTOR_PROVIDER", "acme")
    assert connectors_available(config_loader=lambda: ConnectorConfig(enabled=True, provider="acme")) is True
    provider.available = False
    assert connectors_available(config_loader=lambda: ConnectorConfig(enabled=True, provider="acme")) is False
    assert connectors_available(config_loader=lambda: ConnectorConfig(enabled=False, provider="acme")) is False
