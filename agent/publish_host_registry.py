"""Publish host registry.

Populated by plugins via :meth:`PluginContext.register_publish_host`; read by
:mod:`agent.publications`, which lists every registered host in the preview's Publish menu.
Core registers no host of its own: with none installed the menu offers only the private preview.
"""

from __future__ import annotations

import logging

from agent.provider_registry import ProviderRegistry, lower_key
from agent.publish_host import PublishHost

logger = logging.getLogger(__name__)

_registry: ProviderRegistry[PublishHost] = ProviderRegistry(
    label="Publish host", provider_cls=PublishHost, logger=logger, normalize=lower_key,
)
_registry.export(globals())


def list_hosts() -> list[PublishHost]:
    """Every host registered for the active profile, sorted by name."""
    return _registry.list_providers()


def get_host(name: str) -> PublishHost | None:
    """The host registered under ``name`` for the active profile, or None."""
    return _registry.get_provider(name)
