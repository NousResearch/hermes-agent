"""Provider contracts. Use the same base classes that the native registries and host proxies accept."""

from typing import get_args

from agent.browser_page_backend import BrowserPageBackend
from agent.browser_provider import BrowserProvider
from agent.context_engine import ContextEngine
from agent.context_references import ContextCompletionItem, ContextReferenceProvider
from agent.delegation_provider import DelegationProvider, DelegationRouteError
from agent.secret_sources.base import ErrorKind, FetchResult, SecretSource
from agent.web_search_provider import WebSearchProvider
from agent.image_gen_provider import ImageGenProvider, success_response as image_result
from agent.memory_provider import MemoryProvider
from agent.terminal_env_provider import TerminalEnvironmentProvider
from agent.transcription_provider import (
    TranscriptionProvider,
    TranscriptionStreamSession,
)
from agent.tts_provider import TTSProvider, resolve_output_format
from agent.video_gen_provider import VideoGenProvider, success_response as video_result
from providers.base import ProviderProfile

__all__ = [
    "BrowserPageBackend",
    "BrowserProvider",
    "ContextCompletionItem",
    "ContextEngine",
    "ContextReferenceProvider",
    "DelegationProvider",
    "DelegationRouteError",
    "ErrorKind",
    "FetchResult",
    "ImageGenProvider",
    "MemoryProvider",
    "ProviderProfile",
    "SecretSource",
    "TTSProvider",
    "TerminalEnvironmentProvider",
    "TranscriptionProvider",
    "TranscriptionStreamSession",
    "VideoGenProvider",
    "WebSearchProvider",
    "image_result",
    "resolve_output_format",
    "video_result",
]

Provider = (
    BrowserPageBackend
    | BrowserProvider
    | ImageGenProvider
    | TTSProvider
    | TerminalEnvironmentProvider
    | TranscriptionProvider
    | VideoGenProvider
    | ProviderProfile
    | ContextEngine
    | ContextReferenceProvider
    | DelegationProvider
    | WebSearchProvider
    | SecretSource
)


def identity(provider: Provider) -> tuple[type, str]:
    """Resolve each extension to exactly one registrar, including indirect subclasses."""
    matches = [family for family in get_args(Provider) if isinstance(provider, family)]
    if len(matches) != 1:
        raise TypeError(
            "Expected one provider instance. Use plugin.memory(factory) for memory."
        )
    name = (
        provider.prefix
        if isinstance(provider, ContextReferenceProvider)
        else provider.name
    )
    if not isinstance(name, str) or not name.strip():
        raise ValueError("A provider needs a nonempty name or reference prefix")
    return matches[0], name.strip()
