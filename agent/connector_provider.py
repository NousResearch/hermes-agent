"""Connector provider contract.

A connector provider owns the hosted-connector lifecycle used by the
``manage_connections`` tool: account inventory, OAuth link minting, status reads
and account selection. The default provider is Hermes' hosted Nous Portal
gateway; bundled plugins may register another provider and deployments select it
with ``tools.connectors.provider`` (or ``HERMES_CONNECTOR_PROVIDER``).

The client returned by :meth:`ConnectorProvider.create_client` must provide the
same duck-typed surface as ``tools.connectors.gateway.client.ConnectorClient``:
``list_connectors()``, ``connections(...)``, ``account_status(...)``,
``list_accounts()`` and the account-management methods the desktop uses.
"""

from __future__ import annotations

from typing import Any


class ConnectorProvider:
    """Base class for hosted connector brokers."""

    name: str = ""

    def is_available(self) -> bool:
        """Whether this provider can serve connector requests in this profile."""
        raise NotImplementedError

    def create_client(self, *, creates_guest: bool = False, initiator: Any = None, call: Any = None) -> Any:
        """Return a connector client bound to the active profile/account."""
        raise NotImplementedError


class PortalConnectorProvider(ConnectorProvider):
    """Built-in provider for the native Nous Portal connector gateway."""

    name = "nous_portal"

    def is_available(self) -> bool:
        from tools.connectors.gateway.config import _portal_connectors_available
        return _portal_connectors_available()

    def create_client(self, *, creates_guest: bool = False, initiator: Any = None, call: Any = None) -> Any:
        from tools.connectors.managed import _portal_managed_client
        return _portal_managed_client(creates_guest=creates_guest, initiator=initiator, call=call)
