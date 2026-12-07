"""Base classes for the provider kinds a plugin can add. Subclass one and pass an instance to ``Plugin.provide``.

Each base's methods, defaults and the config key that selects it are in the matching developer-guide
page (memory-provider-plugin, web-search-provider-plugin, ...). Model providers are profiles, not
instances: build a ``ProviderProfile`` and pass it to ``register_model_provider`` at import.
"""

from __future__ import annotations

from agent.browser_provider import BrowserProvider
from agent.context_engine import ContextEngine
from agent.context_references import ContextCompletionItem, ContextReferenceProvider
from agent.delegation_provider import DelegationProvider
from agent.image_gen_provider import ImageGenProvider
from agent.memory_provider import MemoryProvider, RecallStatus
from agent.secret_sources.base import SecretSource
from agent.terminal_env_provider import TerminalEnvironmentProvider
from agent.transcription_provider import TranscriptionProvider
from agent.tts_provider import TTSProvider
from agent.video_gen_provider import VideoGenProvider
from agent.web_search_provider import WebSearchProvider
from providers import register_provider as register_model_provider
from providers.base import ProviderProfile

__all__ = [
    "BrowserProvider",
    "ContextCompletionItem",
    "ContextEngine",
    "ContextReferenceProvider",
    "DelegationProvider",
    "ImageGenProvider",
    "MemoryProvider",
    "ProviderProfile",
    "RecallStatus",
    "SecretSource",
    "TTSProvider",
    "TerminalEnvironmentProvider",
    "TranscriptionProvider",
    "VideoGenProvider",
    "WebSearchProvider",
    "register_model_provider",
]
