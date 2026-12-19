"""Provider contracts lazily re-exported from Hermes core via PEP 562.

These symbols are host-owned base classes and helpers from ``agent.*`` and
``providers.base``, matching what native registries and host proxies accept.
Importing the module itself stays lightweight, while resolving any exported
name requires the Hermes Agent host at runtime. Ownership inversion into pure
SDK-owned ABCs is planned as a follow-up.
"""

import importlib
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent.browser_provider import BrowserProvider
    from agent.context_engine.contract import ContextEngine
    from agent.context_references import ContextCompletionItem, ContextReferenceProvider
    from agent.delegation_provider import DelegationProvider, DelegationRouteError
    from agent.image_gen_provider import ImageGenProvider, success_response as image_result
    from agent.memory_provider import MemoryProvider
    from agent.secret_sources.base import ErrorKind, FetchResult, SecretSource
    from agent.terminal_env_provider import TerminalEnvironmentProvider
    from agent.transcription_provider import (
        TranscriptionProvider,
        TranscriptionStreamSession,
    )
    from agent.tts_provider import TTSProvider, resolve_output_format
    from agent.video_gen_provider import VideoGenProvider, success_response as video_result
    from agent.web_search_provider import WebSearchProvider
    from providers.base import ProviderProfile

    Provider = (
        BrowserProvider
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

__all__ = [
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


def _exports() -> dict[str, tuple[str, str]]:
    return {
        "BrowserProvider": ("agent.browser_provider", "BrowserProvider"),
        "ContextCompletionItem": ("agent.context_references", "ContextCompletionItem"),
        "ContextEngine": ("agent.context_engine.contract", "ContextEngine"),
        "ContextReferenceProvider": ("agent.context_references", "ContextReferenceProvider"),
        "DelegationProvider": ("agent.delegation_provider", "DelegationProvider"),
        "DelegationRouteError": ("agent.delegation_provider", "DelegationRouteError"),
        "ErrorKind": ("agent.secret_sources.base", "ErrorKind"),
        "FetchResult": ("agent.secret_sources.base", "FetchResult"),
        "ImageGenProvider": ("agent.image_gen_provider", "ImageGenProvider"),
        "MemoryProvider": ("agent.memory_provider", "MemoryProvider"),
        "ProviderProfile": ("providers.base", "ProviderProfile"),
        "SecretSource": ("agent.secret_sources.base", "SecretSource"),
        "TTSProvider": ("agent.tts_provider", "TTSProvider"),
        "TerminalEnvironmentProvider": ("agent.terminal_env_provider", "TerminalEnvironmentProvider"),
        "TranscriptionProvider": ("agent.transcription_provider", "TranscriptionProvider"),
        "TranscriptionStreamSession": ("agent.transcription_provider", "TranscriptionStreamSession"),
        "VideoGenProvider": ("agent.video_gen_provider", "VideoGenProvider"),
        "WebSearchProvider": ("agent.web_search_provider", "WebSearchProvider"),
        "image_result": ("agent.image_gen_provider", "success_response"),
        "resolve_output_format": ("agent.tts_provider", "resolve_output_format"),
        "video_result": ("agent.video_gen_provider", "success_response"),
    }


def _families() -> tuple[tuple[str, str], ...]:
    return (
        ("agent.browser_provider", "BrowserProvider"),
        ("agent.image_gen_provider", "ImageGenProvider"),
        ("agent.tts_provider", "TTSProvider"),
        ("agent.terminal_env_provider", "TerminalEnvironmentProvider"),
        ("agent.transcription_provider", "TranscriptionProvider"),
        ("agent.video_gen_provider", "VideoGenProvider"),
        ("providers.base", "ProviderProfile"),
        ("agent.context_engine.contract", "ContextEngine"),
        ("agent.context_references", "ContextReferenceProvider"),
        ("agent.delegation_provider", "DelegationProvider"),
        ("agent.web_search_provider", "WebSearchProvider"),
        ("agent.secret_sources.base", "SecretSource"),
    )


def __getattr__(name: str) -> object:
    target = _exports().get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})


def identity(provider: "Provider") -> tuple[type, str]:
    """Resolve each extension to exactly one registrar without importing unrelated provider families."""
    matches: list[type] = []
    for module_name, attr_name in _families():
        mod = sys.modules.get(module_name)
        if mod is None:
            continue
        family = getattr(mod, attr_name, None)
        if isinstance(family, type) and isinstance(provider, family):
            matches.append(family)
    if len(matches) != 1:
        raise TypeError(
            "Expected one provider instance. Use plugin.memory(factory) for memory."
        )
    ref_mod = sys.modules.get("agent.context_references")
    ref_cls = getattr(ref_mod, "ContextReferenceProvider", None) if ref_mod is not None else None
    attr = "prefix" if isinstance(ref_cls, type) and isinstance(provider, ref_cls) else "name"
    name = getattr(provider, attr, None)
    if not isinstance(name, str) or not name.strip():
        raise ValueError("A provider needs a nonempty name or reference prefix")
    return matches[0], name.strip()
