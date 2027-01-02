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


class OwnerFailed(RuntimeError):
    """The provider a profile is bound to raised from ``serves()``."""


def active(profile_key: Optional[str] = None, *, owner: Optional[str] = None) -> Optional[BotScreenProvider]:
    """The provider serving ``profile_key`` (default: the active profile home), or ``None``.

    Nothing registered is the common case and answers ``None`` without instantiating or calling any
    provider. ``owner`` names the provider the profile is already bound to: it is asked first, and when
    its ``serves()`` raises, :class:`OwnerFailed` is raised rather than handing the profile to another
    provider or to core's screen. Any other provider whose ``serves()`` raises is skipped with one
    warning: a broken plugin must not take down a profile it does not serve.
    """
    served = str(get_hermes_home()) if profile_key is None else str(profile_key)
    providers = sorted(_registry.list_providers(scope=profile_key), key=lambda p: p.name != owner)
    for provider in providers:
        try:
            if provider.serves(served):
                return provider
        except Exception as exc:
            if owner is not None and getattr(provider, "name", None) == owner:
                raise OwnerFailed(f"{_label(provider)} failed serves(): {exc}") from exc
            logger.warning("Bot Screen provider '%s' failed its serves() check: %s",
                           getattr(provider, "name", "?"), exc)
    return None


def _label(provider: BotScreenProvider) -> str:
    """The provider's display name for a message; a broken plugin must not break the message."""
    try:
        return str(provider.display_name)
    except Exception:  # health: allow BLE001 -- plugin property: any failure falls back to the class name, so a broken provider cannot break the message
        return type(provider).__name__
