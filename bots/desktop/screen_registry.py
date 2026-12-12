"""Screen provider registry: plugins register a Bot Screen here via
:meth:`PluginContext.register_screen_provider`, and :mod:`bots.desktop.runtime` consults it before
its own Linux path. No rule configured here can override a provider's own answer.

There is no configured name to resolve (unlike the ``*_provider`` registries keyed by a config
value): a provider claims a profile by answering :meth:`BotScreenProvider.serves` for that profile's
home, asked under the served profile's own scope, so its answer is authoritative. Several providers
may claim the same profile (a user plugin beside a bundled one); the first in name order wins, so
the choice is stable from call to call. Scope semantics mirror :mod:`agent.browser_registry`.
"""

from __future__ import annotations

import logging
from typing import Optional

from agent.provider_registry import ProviderRegistry
from bots.desktop.screen_provider import BotScreenProvider
from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)


_registry: ProviderRegistry[BotScreenProvider] = ProviderRegistry(
    label="Bot Screen", provider_cls=BotScreenProvider, logger=logger,
)
_registry.export(globals())


def active(profile_key: Optional[str] = None) -> Optional[BotScreenProvider]:
    """The provider serving ``profile_key`` (default: the active profile home), or ``None``.

    Nothing registered is the common case and answers ``None`` without instantiating or calling any
    provider. A provider whose ``serves()`` raises is skipped with one warning: a broken plugin must
    not take down a profile it does not serve, and must not take down core's own screen for one it
    does.
    """
    served = str(get_hermes_home()) if profile_key is None else str(profile_key)
    for provider in _registry.list_providers(scope=profile_key):
        try:
            if provider.serves(served):
                return provider
        except Exception as exc:  # noqa: BLE001 - one bad provider never takes the screen down
            logger.warning("Bot Screen provider '%s' failed its serves() check: %s",
                           getattr(provider, "name", "?"), exc)
    return None
