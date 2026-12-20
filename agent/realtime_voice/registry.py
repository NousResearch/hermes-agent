"""Profile-local realtime engines. The plugin namespace cannot shadow built-ins or aliases."""

import logging
import re

from agent.provider_registry import ProviderRegistry
from agent.realtime_voice.provider import RealtimeVoiceProvider

PLUGIN_MODE = re.compile(r"plugin:([a-z0-9][a-z0-9._-]{0,63})")

_registry: ProviderRegistry[RealtimeVoiceProvider] = ProviderRegistry(
    label="Realtime voice", provider_cls=RealtimeVoiceProvider, logger=logging.getLogger(__name__),
)
_registry.export(globals())


def provider_for(mode: str) -> RealtimeVoiceProvider | None:
    match = PLUGIN_MODE.fullmatch(mode)
    return _registry.get_provider(match[1]) if match else None


def engines() -> dict[str, RealtimeVoiceProvider]:
    return {f"plugin:{name}": provider for name, provider in _registry.merged().items()}
