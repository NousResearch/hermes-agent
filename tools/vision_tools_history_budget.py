"""History-reuse budgets for native vision embeds (config section ``vision``).

A native ``vision_analyze`` result bakes the image into conversation history, where it is
re-sent on every later API call. Two knobs bound that cost: ``vision.embed_target_bytes``
(how large one embed may be) and ``vision.max_calls_per_image`` (how often the same image
may be embedded per session). See #112095: a delegated subagent re-loaded five screenshots
158 times in 15 minutes because nothing refused the repeat.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
import hashlib
import json
import os
import threading
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Generator, Optional

from agent.context_compressor import _image_payload
from agent.image_replay import native_image_handles, shorten_attachment_notes
from tools.registry import tool_error

# 256 KB keeps a 1568px screenshot cheap enough to ride the session (#92699); the clamp keeps one
# setting from turning every later request into a multi-megabyte resend or a useless thumbnail.
_DEFAULT_EMBED_TARGET_BYTES = 256 * 1024
_MIN_EMBED_TARGET_BYTES = 64 * 1024
_MAX_EMBED_TARGET_BYTES = 4 * 1024 * 1024

# Opt-in lossless PNG passthrough defaults off so history-reuse cost stays unchanged unless chosen.
# Decoupled from _MAX_EMBED_TARGET_BYTES: lossless_max_bytes measures raw PNG bytes (prepared.size_bytes),
# while provider hard limits and _MAX_BASE64_BYTES enforce wire/payload safety separately before send.
_DEFAULT_LOSSLESS_PASSTHROUGH = False
_MIN_LOSSLESS_MAX_BYTES = _MIN_EMBED_TARGET_BYTES
_MAX_LOSSLESS_MAX_BYTES = 16 * 1024 * 1024
_DEFAULT_LOSSLESS_MAX_BYTES = _MAX_LOSSLESS_MAX_BYTES
_CONSERVATIVE_DATA_URL_BYTES = 4 * 1024 * 1024  # matches reactive 4 MiB shrink headroom under 5 MB APIs


@dataclass(frozen=True)
class ProviderImageLimits:
    """Provider-specific or conservative pre-send safety limits for lossless PNG passthrough."""

    label: str
    max_data_url_bytes: int
    max_dimension: int
    max_patches: Optional[int] = None


# Grounded strictly in limits documented in this repository:
# - Confirmed Anthropic aliases (`anthropic`, `claude`, `anthropic-direct`): 5 MB / 8000 px
#   (agent/error_classifier.py:256,269; tools/vision_tools.py:378,453,750). Checking data-URL bytes
#   <= 5_000_000 stays safe under both 5 MB & 5 MiB.
# - Generic Vertex / Bedrock routes (`vertex`, `google-vertex`, `anthropic-vertex`, `bedrock`) are
#   intentionally NOT grouped under Anthropic because they can serve different model families (e.g.
#   Gemini or non-Claude models); they use the conservative safety policy below.
# - Nebius Token Factory: 10 MiB single-image cap (agent/error_classifier.py:1518); no pixel cap documented.
# - OpenAI Codex Responses: 30,000 tile-patch cap (agent/turn_recovery.py:92-101); no byte cap documented ->
#   conservative 4 MiB safety policy.
# - Nous Portal: 10 MB HTTP request-body cap (agent/native_video.py:37), not a per-image raw cap, and can proxy
#   Claude -> conservative 4 MiB safety policy leaves headroom for history, tools, and upstream limits.
# - Conservative limits (4 MiB data-URL cap / 4096 px) are safety policies, not necessarily provider-documented
#   hard limits, and also apply to unknown, unverified, and aggregator routes (incl. OpenRouter, MiniMax).
_ANTHROPIC_IMAGE_LIMITS = ProviderImageLimits("anthropic", 5_000_000, 8000)
_CONSERVATIVE_IMAGE_LIMITS = ProviderImageLimits("conservative", _CONSERVATIVE_DATA_URL_BYTES, 4096)
_PROVIDER_IMAGE_LIMITS: dict[str, ProviderImageLimits] = {
    **dict.fromkeys(("anthropic", "claude", "anthropic-direct"), _ANTHROPIC_IMAGE_LIMITS),
    "nebius": ProviderImageLimits("nebius", 10 * 1024 * 1024, 4096),
    "openai-codex": ProviderImageLimits("openai-codex", _CONSERVATIVE_DATA_URL_BYTES, 8000, max_patches=30_000),
    "nous": ProviderImageLimits("nous", _CONSERVATIVE_DATA_URL_BYTES, 4096),
}


def resolve_provider_image_limits(provider: str) -> ProviderImageLimits:
    """Resolve pre-send image safety limits, using conservative caps for unverified providers."""
    key = provider.strip().lower() if isinstance(provider, str) else ""
    return _PROVIDER_IMAGE_LIMITS.get(key, _CONSERVATIVE_IMAGE_LIMITS)

# Delegated subagents run unattended and cannot be steered mid-loop from the CLI, so they get a
# cap by default; the main agent stays unlimited unless the user sets ``vision.max_calls_per_image``.
_SUBAGENT_REPEAT_CAP = 3
_REPEAT_COUNTS_MAX_KEYS = 4096

_repeat_counts: dict[tuple[str, str], int] = {}
_repeat_lock = threading.Lock()


def _cfg_vision(key: str, default=None):
    """``vision.<key>`` from config.yaml; ``default`` when config is unavailable."""
    try:
        from hermes_cli.config import cfg_get, load_config
        return cfg_get(load_config(), "vision", key, default=default)
    except Exception:
        return default


def _resolve_clamped_bytes(key: str, default: int, minimum: int, maximum: int) -> int:
    raw = _cfg_vision(key, default=default)
    if isinstance(raw, bool) or (isinstance(raw, float) and not raw.is_integer()):
        return default
    try:
        target = int(raw)
    except (TypeError, ValueError, OverflowError):
        return default
    return min(max(target, minimum), maximum)


def resolve_embed_target_bytes() -> int:
    """``vision.embed_target_bytes`` clamped to 64 KiB..4 MiB; the 256 KB default on a bad value."""
    return _resolve_clamped_bytes(
        "embed_target_bytes", _DEFAULT_EMBED_TARGET_BYTES, _MIN_EMBED_TARGET_BYTES, _MAX_EMBED_TARGET_BYTES)


def resolve_lossless_passthrough() -> bool:
    """``vision.lossless_passthrough`` as a strict boolean; ``False`` when unset or invalid."""
    raw = _cfg_vision("lossless_passthrough", default=_DEFAULT_LOSSLESS_PASSTHROUGH)
    return raw if isinstance(raw, bool) else _DEFAULT_LOSSLESS_PASSTHROUGH


def resolve_lossless_max_bytes() -> int:
    """``vision.lossless_max_bytes`` (raw PNG bytes) clamped to 64 KiB..16 MiB; 16 MiB on bad values."""
    return _resolve_clamped_bytes(
        "lossless_max_bytes", _DEFAULT_LOSSLESS_MAX_BYTES, _MIN_LOSSLESS_MAX_BYTES, _MAX_LOSSLESS_MAX_BYTES)


def resolve_repeat_cap() -> int:
    """Per-image embed cap for this session; 0 = unlimited.

    ``vision.max_calls_per_image`` unset (or unparseable) → ``_SUBAGENT_REPEAT_CAP`` inside a
    delegated subagent, unlimited for the main agent. An explicit value applies everywhere.
    """
    raw = _cfg_vision("max_calls_per_image")
    try:
        if raw is not None and raw != "" and not isinstance(raw, bool):
            return max(int(raw), 0)
    except (TypeError, ValueError):
        pass
    from agent.delegation_context import is_delegated_child_process_context
    return _SUBAGENT_REPEAT_CAP if is_delegated_child_process_context() else 0


def _image_key(image_url: str) -> str:
    """Stable identity for an image source: local paths resolve (symlinks, ``~``, ``file://``),
    URLs drop their fragment, data URLs hash. Region crops are NOT part of the key — the incident
    loop alternated full loads and crops of the same files, and both re-embed the image."""
    if image_url.startswith("data:"):
        return "data:" + hashlib.sha256(image_url.encode("utf-8", "ignore")).hexdigest()[:32]
    stripped = image_url.split("#", 1)[0].removeprefix("file://")
    if "://" in stripped:
        return "url:" + stripped
    return "file:" + str(Path(os.path.expanduser(stripped)).resolve())


def _count_key(image_url: str) -> tuple[str, str]:
    from gateway.session_context import get_session_env
    return get_session_env("HERMES_SESSION_ID", ""), _image_key(image_url)


def repeat_refusal(image_url: str) -> Optional[str]:
    """Reserve one native embed of ``image_url`` for the current session; tool-error JSON when the
    per-session cap is already spent, else ``None``. Check and count are ONE lock section: a
    parallel tool batch on the same image (the incident's 4 concurrent calls) must not all pass a
    check taken before any of them recorded. Callers ``release_embed`` when the embed then fails."""
    cap = resolve_repeat_cap()
    if cap <= 0:
        return None
    key = _count_key(image_url)
    with _repeat_lock:
        count = _repeat_counts.get(key, 0)
        if count < cap:
            _record_embed_locked(key)
            return None
    return tool_error(
        f"vision_analyze refused: this image has already been loaded into context {count} time(s) "
        "in this session (region crops of the same file count too), and every native load re-sends "
        "the full image on each later API call. Answer from what you can already see, or ask the "
        f"user. (vision.max_calls_per_image = {cap}; 0 = unlimited)",
        success=False,
    )


def _record_embed_locked(key: tuple[str, str]) -> None:
    _repeat_counts[key] = _repeat_counts.get(key, 0) + 1
    # Bound long-lived gateway memory: evict the oldest (session, image) entries.
    while len(_repeat_counts) > _REPEAT_COUNTS_MAX_KEYS:
        _repeat_counts.pop(next(iter(_repeat_counts)))


def record_embed(image_url: str) -> None:
    """Count one successful native embed of ``image_url`` for the current session (uncapped
    sessions only — capped ones are counted by the reservation in :func:`repeat_refusal`)."""
    with _repeat_lock:
        _record_embed_locked(_count_key(image_url))


def release_embed(image_url: str) -> None:
    """Give back a slot reserved by :func:`repeat_refusal` when the embed did not happen."""
    key = _count_key(image_url)
    with _repeat_lock:
        count = _repeat_counts.get(key, 0)
        if count > 1:
            _repeat_counts[key] = count - 1
        else:
            _repeat_counts.pop(key, None)


# Images already riding the ACTIVE user turn as native content parts (#76411). Every surface that
# attaches natively (gateway, CLI, TUI, delegated children) goes through
# ``image_routing.build_native_content_parts``, which writes one ``[Image attached at: <path>]`` /
# ``[Image attached: <url>]`` handle per image into the text part; ``conversation_loop.run_conversation``
# scopes those handles here for the turn and the tool inherits them through contextvars.
# Each handle maps to the pixels (data/remote URLs) that must still be in the conversation for "you can
# see it" to hold; ``forget_compacted_attachments`` drops the ones a mid-turn compaction removed.
_native_turn_images: ContextVar[Optional[dict[str, frozenset[str]]]] = ContextVar(
    "vision_native_turn_images", default=None)


def _native_turn_pixels(user_message: Any) -> dict[str, frozenset[str]]:
    if not isinstance(user_message, list) or not any(
        isinstance(p, dict) and p.get("type") == "image_url" for p in user_message
    ):
        return {}

    row = {"role": "user", "content": user_message}
    urls = _image_payload(row)

    def _pair(refs: list[str]) -> dict[str, frozenset[str]]:
        # Handles and images pair in order. When the counts differ (sampled video frames, authored
        # look-alike hints) every image must survive, so a doubtful pairing can only cause a reload.
        needs = [frozenset([url]) for url in urls] if len(refs) == len(urls) else [frozenset(urls)] * len(refs)
        pixels: dict[str, frozenset[str]] = {}
        for ref, need in zip(refs, needs):
            if ref:
                key = _image_key(ref)
                pixels[key] = need if key not in pixels or pixels[key] is need else pixels[key] | need
        return pixels

    handles = [ref.strip() for _, _, ref in native_image_handles(user_message)]
    pixels = _pair(handles)
    if any("native-inputs" in ref for ref in handles):
        # Register the exact same handles the model sees, without modifying the turn.
        shorten_attachment_notes([row])
        pixels.update(_pair([ref.strip() for _, _, ref in native_image_handles(row["content"])]))
    return pixels


@contextlib.contextmanager
def native_turn_images(user_message: Any) -> Generator[None, None, None]:
    """Scope the images natively attached to ``user_message`` to the running turn."""
    token = _native_turn_images.set(_native_turn_pixels(user_message))
    try:
        yield
    finally:
        _native_turn_images.reset(token)


def forget_compacted_attachments(messages: list) -> None:
    """After a mid-turn history rewrite, stop answering "already attached" for attachments of the running
    turn whose pixels ``messages`` no longer carries; survivors stay deduplicated. Mutates the turn's dict
    in place: compaction may run in a copied context, where a ``ContextVar.set`` would be lost."""
    attached = _native_turn_images.get()
    if not attached:
        return

    # Tool copies can still be evicted from the outbound request. Only retained user
    # attachments justify telling the model that an image is already attached.
    live = {url for m in messages if isinstance(m, dict) and m.get("role") == "user" for url in _image_payload(m) if url}
    missing = {need for need in set(attached.values()) if not need <= live}
    for key in [k for k, need in attached.items() if need in missing]:
        del attached[key]


def native_turn_duplicate(image_url: str, region: Optional[list]) -> Optional[str]:
    """Text tool result when ``image_url`` already rides the active user turn natively, else
    ``None``. A native re-embed would put the identical pixels into the same request twice
    (the Telegram case in #76411); a ``region`` crop still embeds because it returns new detail."""
    if region is not None or _image_key(image_url) not in (_native_turn_images.get() or ()):
        return None
    return json.dumps({
        "success": True,
        "already_in_context": True,
        "message": (
            "This image is already attached natively to the current user message — you can see it "
            "now. Answer with your built-in vision; pass a `region` to zoom into part of it."),
    })
