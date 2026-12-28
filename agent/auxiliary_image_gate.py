"""Image-capability gate for image-bearing auxiliary calls.

Auto-routed calls that may carry image parts (task="mcp" server-initiated sampling; the same
rationale as task="vision", #108349) must not be handed to a KNOWN text-only model: a
capability 400 is a deterministic failure, not a transient one. Unknown capability passes
through (attempt the call) — a wrong-False catalog verdict must never block a working model.
Configured fallback_chain entries and explicit provider/model pins are user-declared intent
and stay unscreened, mirroring the task="vision" decision. The facade re-exports the names;
production readers stay in auxiliary_client so tests keep patching there.
"""
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:  # import-cycle guard: annotation-only, mirrors mcp_tool_sampling's pattern
    from agent.auxiliary_client import _PROVIDERS_WITHOUT_VISION, _main_model_supports_vision, _normalize_aux_provider


def _image_gate_probe_fns():
    """Late-bound gate dependencies from the facade (import-cycle guard)."""
    from agent.auxiliary_client import (
        _PROVIDERS_WITHOUT_VISION, _main_model_supports_vision, _normalize_aux_provider)
    return _PROVIDERS_WITHOUT_VISION, _main_model_supports_vision, _normalize_aux_provider


def _image_capable_task(task: Optional[str]) -> bool:
    """True when ``task`` may route requests that carry image parts (never the conversation loop)."""
    return task == "mcp"


def _request_carries_image_parts(messages: list | None) -> bool:
    """True when any message's content parts include an image part; plain-string text passes."""
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, list) and any(
                isinstance(part, dict) and part.get("type") in ("image_url", "input_image", "image")
                for part in content):
            return True
    return False


def _request_image_bearing(task: Optional[str], resolved_base_url: Optional[str], messages: list | None) -> bool:
    """True when a request of an image-capable task actually carries image parts. ``task="vision"``
    is screened unconditionally at the rung without consulting this (its requests always carry one)."""
    return bool(_image_capable_task(task) and not resolved_base_url
                and _request_carries_image_parts(messages))


def _auto_target_known_text_only(provider: Optional[str], model: Optional[str]) -> bool:
    """True when the auto-resolved (provider, model) target is KNOWN to reject image input.

    Deliberately fail-open: unknown capability (models outside the catalog, empty model) returns
    False so the call is attempted — the mirror of ``_main_model_supports_vision``.
    """
    providers_without_vision, main_supports_vision, normalize = _image_gate_probe_fns()
    if normalize(provider) in providers_without_vision:
        return True
    return not main_supports_vision(provider or "", model)
