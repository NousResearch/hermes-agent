"""Connector provider registry.

Populated by plugins via :meth:`PluginContext.register_connector_provider`.
``tools.connectors.provider`` selects the provider (default ``nous_portal``);
a configured provider that is not installed or reports unavailable fails closed
in ``connectors_available``/``managed_client`` rather than silently falling back
to the native portal broker.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Mapping, Optional

from agent.connector_provider import ConnectorProvider, PortalConnectorProvider
from agent.provider_registry import ProviderRegistry, is_available_safe, lower_key

logger = logging.getLogger(__name__)

DEFAULT_PROVIDER = "nous_portal"

_registry: ProviderRegistry[ConnectorProvider] = ProviderRegistry(
    label="Connector", provider_cls=ConnectorProvider, logger=logger, normalize=lower_key,
)
_registry.export(globals())


def configured_provider_name(config: Optional[Mapping[str, Any]] = None) -> str:
    """Selected provider name: ``HERMES_CONNECTOR_PROVIDER`` then ``tools.connectors.provider``."""
    env = os.environ.get("HERMES_CONNECTOR_PROVIDER")
    if isinstance(env, str) and env.strip():
        return lower_key(env)
    tools = config.get("tools") if isinstance(config, Mapping) else None
    connectors = tools.get("connectors") if isinstance(tools, Mapping) else None
    raw = connectors.get("provider") if isinstance(connectors, Mapping) else None
    return lower_key(raw) if isinstance(raw, str) and raw.strip() else DEFAULT_PROVIDER


def _configured_provider_name() -> str:
    if os.environ.get("HERMES_CONNECTOR_PROVIDER", "").strip():
        return configured_provider_name()
    try:
        from hermes_cli.config import load_config_readonly
        return configured_provider_name(load_config_readonly() or {})
    except Exception:  # noqa: BLE001 - unreadable config keeps the native default
        return DEFAULT_PROVIDER


def _usable(provider: Optional[ConnectorProvider]) -> bool:
    return provider is not None and is_available_safe(
        provider, logger, "connector provider %s.is_available() raised %s"
    )


def get_provider(name: str) -> Optional[ConnectorProvider]:
    key = lower_key(name)
    if key == DEFAULT_PROVIDER:
        return PortalConnectorProvider()
    provider = _registry.get_provider(key)
    if provider is None:
        from hermes_cli.plugins import discover_plugins
        discover_plugins()
        provider = _registry.get_provider(key)
    return provider


def get_active_provider() -> ConnectorProvider:
    """The configured provider, or the native portal provider by default.

    A configured third-party provider that is missing or unavailable raises so
    callers surface an actionable error and never route through another broker.
    """
    name = _configured_provider_name()
    provider = get_provider(name)
    if provider is None:
        raise RuntimeError(
            f"Connector provider {name!r} is not installed. Install or enable the plugin that provides it, "
            "or set tools.connectors.provider back to 'nous_portal'."
        )
    if not _usable(provider):
        raise RuntimeError(
            f"Connector provider {name!r} is unavailable in this profile. Fix its setup, or set "
            "tools.connectors.provider back to 'nous_portal'."
        )
    return provider
