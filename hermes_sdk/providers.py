"""Provider contracts. Use the same base classes that the native registries and host proxies accept."""

import importlib
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent.browser_page_backend import (
        BrowserBackend,
        BrowserPageBackend,
        PageValue,
        is_page_value,
    )
    from agent.browser_provider import BrowserProvider
    from agent.context_engine import ContextEngine
    from agent.context_references import ContextCompletionItem, ContextReferenceProvider
    from agent.delegation_provider import DelegationProvider, DelegationRouteError, RouteContext
    from agent.image_gen_provider import (
        DEFAULT_ASPECT_RATIO,
        ImageGenProvider,
        error_response,
        normalize_reference_images,
        resolve_aspect_ratio,
        save_b64_image,
        save_url_image,
    )
    from agent.image_gen_provider import (
        success_response as image_result,
    )
    from agent.memory_provider import MemoryProvider
    from agent.placement_provider import (
        PlacementError,
        PlacementHandle,
        PlacementPlan,
        PlacementProvider,
        list_sanitized_ssh_machines,
    )
    from agent.secret_sources.base import ErrorKind, FetchResult, SecretSource
    from agent.terminal_env_provider import TerminalEnvironmentProvider
    from agent.transcription_provider import (
        TranscriptionProvider,
        TranscriptionStreamSession,
    )
    from agent.tts_provider import TTSProvider, resolve_output_format
    from agent.video_gen_provider import (
        VideoGenProvider,
        save_url_video,
    )
    from agent.video_gen_provider import error_response as video_error
    from agent.video_gen_provider import (
        success_response as video_result,
    )
    from agent.web_search_provider import WebSearchProvider
    from providers.base import ProviderProfile
    from providers.model import ModelProvider
    from tools.computer_use.backend import (
        ActionResult,
        CaptureResult,
        ComputerUseBackend,
        ComputerUseProvider,
        InputTarget,
        UIElement,
    )

    Provider = (
        BrowserProvider
        | BrowserPageBackend
        | ModelProvider
        | ImageGenProvider
        | TTSProvider
        | TerminalEnvironmentProvider
        | TranscriptionProvider
        | VideoGenProvider
        | ProviderProfile
        | ContextEngine
        | ContextReferenceProvider
        | DelegationProvider
        | PlacementProvider
        | WebSearchProvider
        | SecretSource
        | ComputerUseProvider
    )

__all__ = [
    "DEFAULT_ASPECT_RATIO",
    "ActionResult",
    "BrowserBackend",
    "BrowserPageBackend",
    "BrowserProvider",
    "CaptureResult",
    "ComputerUseBackend",
    "ComputerUseProvider",
    "ContextCompletionItem",
    "ContextEngine",
    "ContextReferenceProvider",
    "DelegationProvider",
    "DelegationRouteError",
    "ErrorKind",
    "FetchResult",
    "ImageGenProvider",
    "InputTarget",
    "MemoryProvider",
    "ModelProvider",
    "PageValue",
    "PlacementError",
    "PlacementHandle",
    "PlacementPlan",
    "PlacementProvider",
    "ProviderProfile",
    "RouteContext",
    "SecretSource",
    "TTSProvider",
    "TerminalEnvironmentProvider",
    "TranscriptionProvider",
    "TranscriptionStreamSession",
    "UIElement",
    "VideoGenProvider",
    "WebSearchProvider",
    "error_response",
    "image_result",
    "interrupted",
    "is_page_value",
    "list_sanitized_ssh_machines",
    "normalize_reference_images",
    "resolve_aspect_ratio",
    "resolve_output_format",
    "save_b64_image",
    "save_url_image",
    "save_url_video",
    "video_error",
    "video_result",
]


_remote_interrupt: Callable[[], bool] | None = None
"""Set only in the plugin host process, where the interrupted thread lives in Hermes."""


def interrupted() -> bool:
    """Whether the user asked the call running on this thread to stop. Poll it in long provider work.

    False outside a call from Hermes, and on a thread the provider started itself.
    """
    if _remote_interrupt is not None:
        return _remote_interrupt()
    module = sys.modules.get("tools.context")  # not loaded: nothing can have been interrupted
    return module is not None and module.is_interrupted()


def _exports() -> dict[str, tuple[str, str]]:
    return {
        **{name: (module, name) for module, name in _families()},
        "ActionResult": ("tools.computer_use.backend", "ActionResult"),
        "BrowserBackend": ("agent.browser_page_backend", "BrowserBackend"),
        "CaptureResult": ("tools.computer_use.backend", "CaptureResult"),
        "ComputerUseBackend": ("tools.computer_use.backend", "ComputerUseBackend"),
        "ContextCompletionItem": ("agent.context_references", "ContextCompletionItem"),
        "DEFAULT_ASPECT_RATIO": ("agent.image_gen_provider", "DEFAULT_ASPECT_RATIO"),
        "DelegationRouteError": ("agent.delegation_provider", "DelegationRouteError"),
        "RouteContext": ("agent.delegation_provider", "RouteContext"),
        "ErrorKind": ("agent.secret_sources.base", "ErrorKind"),
        "FetchResult": ("agent.secret_sources.base", "FetchResult"),
        "MemoryProvider": ("agent.memory_provider", "MemoryProvider"),
        "PageValue": ("agent.browser_page_backend", "PageValue"),
        "PlacementError": ("agent.placement_provider", "PlacementError"),
        "PlacementHandle": ("agent.placement_provider", "PlacementHandle"),
        "PlacementPlan": ("agent.placement_provider", "PlacementPlan"),
        "TranscriptionStreamSession": ("agent.transcription_provider", "TranscriptionStreamSession"),
        "InputTarget": ("tools.computer_use.backend", "InputTarget"),
        "UIElement": ("tools.computer_use.backend", "UIElement"),
        "error_response": ("agent.image_gen_provider", "error_response"),
        "image_result": ("agent.image_gen_provider", "success_response"),
        "is_page_value": ("agent.browser_page_backend", "is_page_value"),
        "list_sanitized_ssh_machines": ("agent.placement_provider", "list_sanitized_ssh_machines"),
        "normalize_reference_images": ("agent.image_gen_provider", "normalize_reference_images"),
        "resolve_aspect_ratio": ("agent.image_gen_provider", "resolve_aspect_ratio"),
        "resolve_output_format": ("agent.tts_provider", "resolve_output_format"),
        "save_b64_image": ("agent.image_gen_provider", "save_b64_image"),
        "save_url_image": ("agent.image_gen_provider", "save_url_image"),
        "save_url_video": ("agent.video_gen_provider", "save_url_video"),
        "video_error": ("agent.video_gen_provider", "error_response"),
        "video_result": ("agent.video_gen_provider", "success_response"),
    }


def _families() -> tuple[tuple[str, str], ...]:
    return (
        ("agent.browser_page_backend", "BrowserPageBackend"),
        ("providers.model", "ModelProvider"),
        ("agent.browser_provider", "BrowserProvider"),
        ("agent.image_gen_provider", "ImageGenProvider"),
        ("agent.tts_provider", "TTSProvider"),
        ("agent.terminal_env_provider", "TerminalEnvironmentProvider"),
        ("agent.transcription_provider", "TranscriptionProvider"),
        ("agent.video_gen_provider", "VideoGenProvider"),
        ("providers.base", "ProviderProfile"),
        ("agent.context_engine", "ContextEngine"),
        ("agent.context_references", "ContextReferenceProvider"),
        ("agent.delegation_provider", "DelegationProvider"),
        ("agent.placement_provider", "PlacementProvider"),
        ("agent.web_search_provider", "WebSearchProvider"),
        ("agent.secret_sources.base", "SecretSource"),
        ("tools.computer_use.backend", "ComputerUseProvider"),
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


def _matches(provider: object) -> list[type]:
    """Resolve provider families without importing unrelated registries."""
    matches: list[type] = []
    for module_name, attr_name in _families():
        mod = sys.modules.get(module_name)
        if mod is None:
            continue
        family = getattr(mod, attr_name, None)
        if isinstance(family, type) and isinstance(provider, family):
            matches.append(family)
    return matches


def is_provider(value: object) -> bool:
    return bool(_matches(value))


def identity(provider: object) -> tuple[type, str]:
    """Resolve each extension to exactly one registrar."""
    matches = _matches(provider)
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
    name = name.strip()
    # The placement registry keys on the lowercase name, so `Fleet` and `fleet` are one provider.
    placement = getattr(sys.modules.get("agent.placement_provider"), "PlacementProvider", None)
    return matches[0], name.lower() if matches[0] is placement else name
