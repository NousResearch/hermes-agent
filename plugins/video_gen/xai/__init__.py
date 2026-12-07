"""xAI Grok-Imagine video generation backend.

Text-, image- and reference-to-video through the unified video provider; edit/extend are the
``xai_video_edit`` / ``xai_video_extend`` tools this plugin registers. Auth: xAI Grok OAuth tokens
(preferred — billed to the user's SuperGrok / X Premium+ subscription) or ``XAI_API_KEY``, both via
``hermes_cli.auth_xai.resolve_xai_http_credentials``. With xAI storage enabled the primary ``video`` / ``public_url``
fields are the stored files-cdn HTTPS link; pass it as ``video_url`` for edit/extend (sent as ``video.url``).
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import mimetypes
import threading
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

from agent.video_gen_provider import VideoGenProvider, error_response, success_response
from hermes_cli.config import load_config
from tools.registry import tool_error

logger = logging.getLogger(__name__)

DEFAULT_XAI_BASE_URL = "https://api.x.ai/v1"
DEFAULT_TEXT_TO_VIDEO_MODEL = DEFAULT_MODEL = "grok-imagine-video"
DEFAULT_IMAGE_TO_VIDEO_MODEL = "grok-imagine-video-1.5"
DEFAULT_DURATION, DEFAULT_EXTEND_DURATION = 8, 6
DEFAULT_ASPECT_RATIO, DEFAULT_RESOLUTION = "16:9", "720p"
DEFAULT_TIMEOUT_SECONDS, DEFAULT_POLL_INTERVAL_SECONDS = 240, 5

VALID_ASPECT_RATIOS = {"1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3", "21:9", "5:2"}
VALID_RESOLUTIONS = {"480p", "720p", "1080p"}
MAX_REFERENCE_IMAGES = 14  # hard ceiling (grok-imagine-video-1.5); per-model limits live in _REFERENCE_CAPABLE_MODELS
MAX_VOICE_REFERENCES = 3   # grok-imagine-video-1.5 only (docs)
MAX_KEYFRAMES = 4          # grok-imagine-video-1.5 only (docs)

_REMOTE_PREFIXES = ("http://", "https://")
_TERMINAL_POLL_STATUSES = {"done", "failed", "error", "expired", "cancelled"}
_IMAGE_TO_VIDEO_COMPAT_MODEL_IDS = {"grok-imagine-video-1.5-preview", "grok-imagine-video-1.5-2026-05-30"}
_AUTH_REQUIRED_MSG = ("No xAI credentials found. Sign in via `hermes auth add xai-oauth` "
                      "(SuperGrok / Premium+) or set XAI_API_KEY from https://console.x.ai/.")
_PUBLIC_URL_HINT = "(e.g. the `image`/`public_url` from a prior Imagine result)"
_MODELS: dict[str, dict[str, Any]] = {
    "grok-imagine-video": {
        "display": "Grok Imagine Video", "speed": "~60-240s",
        "strengths": "Legacy model: video editing + extension, reference-to-video (7 refs), text/image to video up to 720p.",
        "price": "$0.05/s 480p, $0.07/s 720p — https://docs.x.ai/developers/models/grok-imagine-video",
        "modalities": ["text", "image"],
    },
    "grok-imagine-video-1.5": {
        "display": "Grok Imagine Video 1.5", "speed": "~60-240s",
        "strengths": "Highest quality: native 1080p text- and image-to-video, references (14), voices, pinned frames.",
        "price": "$0.08/s 480p, $0.14/s 720p, $0.25/s 1080p — https://docs.x.ai/developers/pricing",
        "modalities": ["text", "image"],
    },
    "grok-imagine-video-1.5-lite": {
        "display": "Grok Imagine Video 1.5 Lite", "speed": "~30-120s",
        "strengths": "Cheapest per second: text- and image-to-video with lip-synced audio up to 15s (1080p is upscaled from 720p).",
        "price": "$0.02/s 480p, $0.03/s 720p, $0.14/s 1080p — https://docs.x.ai/developers/pricing",
        "modalities": ["text", "image"],
    },
}

# Reference-to-video support per model: id -> max reference images. Docs: 1.5 takes 14, the base model 7;
# 1.5-lite rejects ``reference_images`` outright (live: 400 invalid-argument "... not supported for this model").
_REFERENCE_CAPABLE_MODELS: dict[str, int] = {
    DEFAULT_TEXT_TO_VIDEO_MODEL: 7,
    DEFAULT_IMAGE_TO_VIDEO_MODEL: 14,
}


def _configured_model_id() -> str:
    """``video_gen.model`` from config, or '' when it cannot be read."""
    try:
        return str((load_config().get("video_gen") or {}).get("model") or "").strip()
    except Exception:  # health: a config read failure must not break the capabilities probe
        return ""


# Output tiers per model (docs): base tops out at 720p, 1.5 renders native 1080p, lite upscales 720p→1080p.
_MODEL_RESOLUTIONS: dict[str, set[str]] = {
    DEFAULT_TEXT_TO_VIDEO_MODEL: {"480p", "720p"},
    DEFAULT_IMAGE_TO_VIDEO_MODEL: {"480p", "720p", "1080p"},
    "grok-imagine-video-1.5-lite": {"480p", "720p", "1080p"},
}

# Preset voices, pinned first/last frames and mid-clip keyframes exist on grok-imagine-video-1.5 only (docs).
_PINNED_FRAME_MODELS = {DEFAULT_IMAGE_TO_VIDEO_MODEL}
_EXTRA_TOOL_PROPERTIES: dict[str, dict[str, Any]] = {
    "voice_ids": {
        "type": "array", "items": {"type": "string"}, "maxItems": MAX_VOICE_REFERENCES,
        "description": "Preset voice references for lip-synced speech (grok-imagine-video-1.5 only), e.g. ['eve'].",
    },
    "last_frame": {
        "type": "string",
        "description": "Image URL pinned as the FINAL frame (grok-imagine-video-1.5 only). Same image as image_url = seamless loop.",
    },
    "keyframes": {
        "type": "array", "maxItems": MAX_KEYFRAMES,
        "items": {"type": "object", "properties": {"url": {"type": "string"}, "timestamp_s": {"type": "number"}},
                  "required": ["url", "timestamp_s"]},
        "description": "Frames pinned inside the clip (grok-imagine-video-1.5 only): {url, timestamp_s}, 0 < t < duration.",
    },
}


def _reference_limit_for_capabilities() -> int:
    """Reference-image limit to advertise for the *configured* model, so the tool schema never promises more
    than the selected model (or its refs fallback) can take: 1.5 → 14, base → 7, lite/unknown → 7 (falls back to base)."""
    limit = _REFERENCE_CAPABLE_MODELS.get(_configured_model_id())
    return limit if limit is not None else _REFERENCE_CAPABLE_MODELS[DEFAULT_TEXT_TO_VIDEO_MODEL]

# Model ids that accept an image input, so a configured model is kept for image-to-video instead of
# being replaced by the default tier.
_IMAGE_CAPABLE_MODELS = {DEFAULT_TEXT_TO_VIDEO_MODEL, DEFAULT_IMAGE_TO_VIDEO_MODEL, "grok-imagine-video-1.5-lite",
                         *_IMAGE_TO_VIDEO_COMPAT_MODEL_IDS}


_CHAINING_NOTE = ("chaining: for edit/extend pass the public HTTPS MP4 in `video` or `public_url` from the prior Imagine "
                  "result (files-cdn). For image-to-video / reference-to-video pass public image URLs the same way")


def _storage_notice() -> str:
    """The Imagine storage notice for ``video_gen``, or '' when storage is off or the notice fails (never breaks video gen)."""
    try:
        from plugins.image_gen.xai.storage import xai_storage_notice_text
        return xai_storage_notice_text("video_gen")
    except Exception:  # health: allow BLE001 -- a storage-notice failure must not stop video generation
        return ""


def _resolve_xai_credentials() -> tuple[str, str]:
    """``(api_key, base_url)``: runtime xai-oauth pool entry → ``auth.json`` OAuth tokens → ``XAI_API_KEY``
    (empty key = none; callers check). ``resolve_xai_http_credentials`` already applies the profile
    secret scope to both fields, so a miss stays a miss: a raw ``os.getenv`` fallback here would hand a
    multiplexed secondary the default profile's key after the scoped resolver correctly returned none."""
    try:
        from hermes_cli.auth_xai import resolve_xai_http_credentials
        creds = resolve_xai_http_credentials() or {}
    except Exception as exc:  # health: allow BLE001 -- a resolver failure reads as no credentials
        logger.debug("xAI credential resolver failed: %s", exc)
        creds = {}
    base_url = str(creds.get("base_url") or DEFAULT_XAI_BASE_URL)
    return str(creds.get("api_key") or "").strip(), base_url.strip().rstrip("/")


def _xai_headers(api_key: str) -> dict[str, str]:
    from hermes_cli.version_info import hermes_user_agent
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
            "User-Agent": hermes_user_agent("Hermes-Agent")}


def _xai_error(error: str, error_type: str, prompt: str, model: str = "", aspect_ratio: str = "") -> dict[str, Any]:
    return error_response(error=error, error_type=error_type, provider="xai", model=model, prompt=prompt, aspect_ratio=aspect_ratio)


def _media_ref_to_xai_url(value: str, *, kind: str, fallback_mime: str) -> str:
    """URL/data URI accepted by xAI for ``kind`` (``image``/``video``) inputs: remote URLs and matching data URIs pass
    through; a readable local file of the right MIME class is inlined as base64 (after Hermes' read deny-list /
    credential-store guard, which fails open if unavailable); anything else is returned as-is so the caller rejects it."""
    ref = (value or "").strip()
    path = Path(ref).expanduser()
    if not ref or ref.lower().startswith(_REMOTE_PREFIXES + (f"data:{kind}/",)) or not path.is_file():
        return ref
    try:
        from agent.file_safety import raise_if_read_blocked
    except Exception as exc:
        logger.debug("xAI media input read guard unavailable: %s", exc)
    else:
        raise_if_read_blocked(ref)
    mime = mimetypes.guess_type(path.name)[0] or fallback_mime
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}" if mime.startswith(f"{kind}/") else ref


def _image_ref_to_xai_input(value: str) -> Optional[dict[str, str]]:
    ref = _media_ref_to_xai_url(value, kind="image", fallback_mime="application/octet-stream")
    return {"url": ref} if ref and ref.lower().startswith(_REMOTE_PREFIXES + ("data:image/",)) else None


async def _video_input_from_public_url(value: str, *, api_key: str, base_url: str) -> Optional[dict[str, str]]:
    """Build xAI ``video`` input using a public HTTPS URL (``url`` field only)."""
    ref = (value or "").strip()
    if ref and Path(ref).expanduser().is_file():
        return {"url": _media_ref_to_xai_url(ref, kind="video", fallback_mime="video/mp4")}
    return {"url": ref} if ref.lower().startswith(_REMOTE_PREFIXES) else None


def _clamp_duration(duration: Optional[int], *, has_reference_images: bool = False, max_seconds: int = 15,
                    default: int = DEFAULT_DURATION, min_seconds: int = 1) -> int:
    """Clamp to ``[min_seconds, max_seconds]``; reference-to-video additionally caps at 10s."""
    floor = max(1, min_seconds)
    ceiling = min(max_seconds, 10) if has_reference_images else max_seconds
    return max(floor, min(ceiling, duration if duration is not None else default))


def _resolve_model_for_modality(model: Optional[str], *, modality: str, explicit_model: bool) -> str:
    """Select xAI's model for the request's modality. A configured model that accepts the modality is kept
    as-is (verified live: 1.5 and 1.5-lite both take text-only generation); image-to-video falls back to
    ``grok-imagine-video-1.5`` and text/reference-to-video to the base model only when the config names nothing usable."""
    requested = (model or "").strip()
    if explicit_model and requested:
        return requested
    if modality == "image":
        return requested if requested in _IMAGE_CAPABLE_MODELS else DEFAULT_IMAGE_TO_VIDEO_MODEL
    if modality == "reference":
        # Reference-to-video follows the configured model; the caller downgrades to the base tier when the
        # model cannot take references (1.5-lite), so no model pinning happens here.
        return requested or DEFAULT_TEXT_TO_VIDEO_MODEL
    return requested or DEFAULT_TEXT_TO_VIDEO_MODEL


class XAIVideoGenProvider(VideoGenProvider):
    """xAI Grok Imagine video backend."""

    name = "xai"
    display_name = "xAI"

    def is_available(self) -> bool:
        return has_xai_video_credentials()

    def list_models(self) -> list[dict[str, Any]]:
        return [{"id": mid, **meta} for mid, meta in _MODELS.items()]

    def default_model(self) -> Optional[str]:
        return DEFAULT_MODEL

    def get_setup_schema(self) -> dict[str, Any]:
        # Auth resolution lives in the shared ``xai_grok`` post_setup hook (hermes_cli/tools_config.py): no API-key
        # prompt when already signed in via xAI Grok OAuth; OAuth-vs-API-key choice when neither is configured.
        storage_notice = _storage_notice()
        tag = ("grok-imagine-video for text/reference; grok-imagine-video-1.5 for image-to-video; edit/extend: pass the stored public "
               "HTTPS MP4 (`video` / `public_url` from a prior Imagine result); uses xAI Grok OAuth or XAI_API_KEY"
               ) + (f". {storage_notice}" if storage_notice else "")
        return {"name": "xAI Grok Imagine", "badge": "paid", "tag": tag, "env_vars": [], "post_setup": "xai_grok"}

    def capabilities(self) -> dict[str, Any]:
        model = _configured_model_id()
        return {"modalities": ["text", "image"], "aspect_ratios": sorted(VALID_ASPECT_RATIOS),
                "resolutions": sorted(_MODEL_RESOLUTIONS.get(model, VALID_RESOLUTIONS)),
                "max_duration": 15, "min_duration": 1, "supports_audio": False, "supports_negative_prompt": False,
                # xAI's video payload has no documented seed field, so a seed is never sent — do not advertise one.
                "supports_seed": False,
                "supports_upscale": False, "max_reference_images": _reference_limit_for_capabilities(),
                # voice_ids / last_frame / keyframes render on 1.5 only, but they are always declared so the tool
                # surface exposes them on any configured model: the plugin then falls back to 1.5 and says so in
                # ``model_note``. Hiding them here made those features unreachable from ``video_generate``.
                "extra_properties": dict(_EXTRA_TOOL_PROPERTIES),
                "description_notes": [_CHAINING_NOTE, *([f"storage: {notice}"] if (notice := _storage_notice()) else [])]}

    def generate(
        self, prompt: str, *, model: Optional[str] = None, image_url: Optional[str] = None,
        reference_image_urls: Optional[list[str]] = None, duration: Optional[int] = None, aspect_ratio: str = DEFAULT_ASPECT_RATIO,
        resolution: str = DEFAULT_RESOLUTION, voice_ids: Optional[list[str]] = None, last_frame: Optional[str] = None,
        keyframes: Optional[list[dict[str, Any]]] = None, **kwargs: Any,
    ) -> dict[str, Any]:
        # negative_prompt / audio / seed are absent on purpose: xAI's video payload has no such fields, so they
        # fall into **kwargs and are ignored rather than accepted-and-dropped under named parameters.
        return _run_xai_video(
            # ``model`` is the configured video_gen.model; the agent has no per-request override (#83080).
            "generation", _generate_xai_video_async, prompt=prompt, model=model, explicit_model=False, image_url=image_url,
            reference_image_urls=reference_image_urls, duration=duration, aspect_ratio=aspect_ratio, resolution=resolution,
            voice_ids=voice_ids, last_frame=last_frame, keyframes=keyframes,
        )


def has_xai_video_credentials() -> bool:
    return bool(_resolve_xai_credentials()[0])


def run_xai_video_edit(*, prompt: str, video_url: str) -> dict[str, Any]:
    return _run_xai_video("edit", _mutate_xai_video_async, prompt=prompt, video_url=video_url,
                          endpoint="edits", operation="edit", duration=DEFAULT_DURATION)


def run_xai_video_extend(*, prompt: str, video_url: str, duration: Optional[int] = None) -> dict[str, Any]:
    return _run_xai_video("extend", _mutate_xai_video_async, prompt=prompt, video_url=video_url,
                          endpoint="extensions", operation="extend",
                          duration=_clamp_duration(duration, max_seconds=10, default=DEFAULT_EXTEND_DURATION, min_seconds=2))


def _run_xai_video(label: str, flow, /, **kwargs: Any) -> dict[str, Any]:
    """Resolve credentials, then drive ``flow(api_key=, base_url=, **kwargs)`` on a fresh event loop; escaped exception → api_error."""
    prompt = kwargs["prompt"]
    api_key, base_url = _resolve_xai_credentials()
    if not api_key:
        return _xai_error(_AUTH_REQUIRED_MSG, "auth_required", prompt)
    try:
        return _drive_coroutine(flow, api_key=api_key, base_url=base_url, **kwargs)
    except Exception as exc:
        logger.warning("xAI video %s unexpected failure: %s", label, exc, exc_info=True)
        return _xai_error(f"xAI video {label} failed: {exc}", "api_error", prompt,
                          model=kwargs.get("model") or DEFAULT_MODEL, aspect_ratio=kwargs.get("aspect_ratio", DEFAULT_ASPECT_RATIO))


def _drive_coroutine(flow, /, **kwargs: Any) -> dict[str, Any]:
    """Run ``flow(**kwargs)`` to completion from a synchronous caller.

    A second event loop cannot run in a thread that already has one running, which raises
    ``RuntimeError: Cannot run the event loop while another loop is running`` when this backend is
    called from an async host (desktop / gateway tool dispatch). In that case the coroutine is
    driven on a short-lived worker thread with its own loop instead.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        with closing(asyncio.new_event_loop()) as loop:
            return loop.run_until_complete(flow(**kwargs))
    box: Dict[str, Any] = {}

    def _worker() -> None:
        try:
            with closing(asyncio.new_event_loop()) as loop:
                box["value"] = loop.run_until_complete(flow(**kwargs))
        except BaseException as exc:  # noqa: BLE001 - re-raised on the caller's thread
            box["error"] = exc

    thread = threading.Thread(target=_worker, name="xai-video-call", daemon=True)
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]
    return box.get("value") or {}


async def _generate_xai_video_async(
    *, api_key: str, base_url: str, prompt: str, model: Optional[str], explicit_model: bool, image_url: Optional[str],
    reference_image_urls: Optional[list[str]], duration: Optional[int], aspect_ratio: str, resolution: str,
    voice_ids: Optional[list[str]] = None, last_frame: Optional[str] = None,
    keyframes: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
    prompt, image_url = (prompt or "").strip(), (image_url or "").strip()
    image_input = _image_ref_to_xai_input(image_url) if image_url else None
    refs = [_image_ref_to_xai_input(url.strip()) for url in reference_image_urls or [] if (url or "").strip()]
    last_frame_url = (last_frame or "").strip()
    last_frame_input = _image_ref_to_xai_input(last_frame_url) if last_frame_url else None
    voices = [str(v).strip() for v in (voice_ids or []) if str(v).strip()]
    keyframe_inputs: list[dict[str, Any]] = []
    for entry in keyframes or []:
        if not isinstance(entry, dict):
            keyframe_inputs.append({"image": None, "timestamp_s": None})
            continue
        url = str(entry.get("url") or entry.get("image_url") or "").strip()
        stamp = entry.get("timestamp_s", entry.get("timestamp"))
        keyframe_inputs.append({"image": _image_ref_to_xai_input(url) if url else None,
                                "timestamp_s": float(stamp) if isinstance(stamp, (int, float)) else None})
    pinned = bool(last_frame_input or keyframe_inputs)
    for bad, message, error_type in (  # validation order is part of the contract
        (image_url and not image_input, f"image_url must be a public HTTPS URL or data URI {_PUBLIC_URL_HINT}", "invalid_image_url"),
        (not all(refs), f"reference_image_urls must be public HTTPS URLs or data URIs {_PUBLIC_URL_HINT}", "invalid_reference_image_urls"),
        (last_frame and not last_frame_input, f"last_frame must be a public HTTPS URL or data URI {_PUBLIC_URL_HINT}", "invalid_image_url"),
        (any(not k["image"] or k["timestamp_s"] is None for k in keyframe_inputs),
         "each keyframe needs {url, timestamp_s}; url must be a public HTTPS URL or data URI", "invalid_keyframes"),
        (not prompt and not pinned and not voices, "prompt is required for xAI video generation", "missing_prompt"),
        (len(refs) > MAX_REFERENCE_IMAGES, f"reference_image_urls supports at most {MAX_REFERENCE_IMAGES} images on xAI", "too_many_references"),
        (len(keyframe_inputs) > MAX_KEYFRAMES, f"keyframes supports at most {MAX_KEYFRAMES} frames on xAI", "too_many_keyframes"),
        (len(voices) > MAX_VOICE_REFERENCES, f"voice_ids supports at most {MAX_VOICE_REFERENCES} voices on xAI", "too_many_voice_references"),
    ):
        if bad:
            return _xai_error(message, error_type, prompt)
    # Unsupported values silently fall back to defaults rather than erroring.
    aspect_ratio = (aspect_ratio or DEFAULT_ASPECT_RATIO).strip()
    aspect_ratio = aspect_ratio if aspect_ratio in VALID_ASPECT_RATIOS else DEFAULT_ASPECT_RATIO
    resolution = (resolution or DEFAULT_RESOLUTION).strip().lower()
    resolution = resolution if resolution in VALID_RESOLUTIONS else DEFAULT_RESOLUTION
    requested_resolution = resolution
    modality_used = "reference" if (refs or voices or pinned) else ("image" if image_input else "text")
    resolved_model = _resolve_model_for_modality(model, modality=modality_used, explicit_model=explicit_model)
    # Preset voices and pinned frames render on 1.5 only (docs). A configured model that cannot render them falls
    # back to 1.5 with a ``model_note`` — the same shape as the refs fallback below — because the tool surface has
    # no per-request model override, so erroring here would make voices unreachable from ``video_generate``.
    # An explicit model request still errors: that caller named the tier on purpose.
    notes: list[str] = []
    if (pinned or voices) and resolved_model not in _PINNED_FRAME_MODELS:
        if explicit_model:
            return _xai_error(
                f"voice_ids, last_frame and keyframes require {DEFAULT_IMAGE_TO_VIDEO_MODEL}; got {resolved_model}",
                "unsupported_model", prompt, model=resolved_model)
        notes.append(f"{resolved_model} has no preset voices / pinned frames; rendered with "
                     f"{DEFAULT_IMAGE_TO_VIDEO_MODEL} instead (720p max, higher per-second rate)")
        resolved_model = DEFAULT_IMAGE_TO_VIDEO_MODEL
    # Combining a still with references is the 1.5 first-frame pin (docs: ``image`` combined with
    # ``reference_images`` / ``reference_audios`` / ``last_frame`` is the matching first-frame pin). Any other
    # configured model falls back to 1.5 here — before the refs limit is applied, so the 14-ref budget is used —
    # and an explicit model request keeps the old conflict error.
    if image_input and refs and resolved_model not in _PINNED_FRAME_MODELS:
        if explicit_model:
            return _xai_error("image_url and reference_image_urls cannot be combined on xAI",
                              "conflicting_inputs", prompt, model=resolved_model)
        notes.append(f"{resolved_model} cannot pin a first frame together with references; rendered with "
                     f"{DEFAULT_IMAGE_TO_VIDEO_MODEL} instead (first-frame pin)")
        resolved_model = DEFAULT_IMAGE_TO_VIDEO_MODEL
    # Reference-to-video exists on 1.5 (14 refs) and the base model (7). 1.5-lite has no refs support at all,
    # so a refs request on it falls back to the base model (cheapest refs tier) and the swap is reported back.
    if refs:
        max_refs = _REFERENCE_CAPABLE_MODELS.get(resolved_model)
        if max_refs is None:
            notes.append(f"{resolved_model} has no reference-image support; rendered with "
                         f"{DEFAULT_TEXT_TO_VIDEO_MODEL} instead (7 refs, max 10s)")
            resolved_model = DEFAULT_TEXT_TO_VIDEO_MODEL
            max_refs = _REFERENCE_CAPABLE_MODELS[resolved_model]
        if len(refs) > max_refs:
            return _xai_error(f"reference_image_urls supports at most {max_refs} images on {resolved_model}",
                              "too_many_references", prompt, model=resolved_model)
    # Output tiers are per model: base stops at 720p, 1.5/lite reach 1080p. Reference-to-video (references,
    # voices or pinned frames) additionally caps at 720p — live API answers 400 "1080p ... not supported for
    # reference-to-video requests", matching the docs table.
    allowed_resolutions = _MODEL_RESOLUTIONS.get(resolved_model, VALID_RESOLUTIONS)
    if modality_used == "reference":
        allowed_resolutions = allowed_resolutions & {"480p", "720p"}
    resolution_note = None
    if resolution not in allowed_resolutions:
        fallback = DEFAULT_RESOLUTION if DEFAULT_RESOLUTION in allowed_resolutions else sorted(allowed_resolutions)[0]
        resolution_note = f"resolution {requested_resolution} is not available for {modality_used} on {resolved_model}; rendered at {fallback}"
        resolution = fallback
    # Reference-to-video caps at 10s on the base model; 1.5 goes to the full 15s.
    clamped_duration = _clamp_duration(duration, has_reference_images=bool(refs) and resolved_model == DEFAULT_TEXT_TO_VIDEO_MODEL)
    # Keyframes must sit strictly inside the clip (docs: 0 < timestamp_s < duration, 1/3s grid).
    off_grid = [k["timestamp_s"] for k in keyframe_inputs if not 0 < float(k["timestamp_s"]) < clamped_duration]
    if off_grid:
        return _xai_error(f"keyframe timestamp_s must be > 0 and < duration ({clamped_duration}s); got {off_grid}",
                          "invalid_keyframes", prompt, model=resolved_model)
    payload: dict[str, Any] = {"model": resolved_model, "duration": clamped_duration, "resolution": resolution}
    if prompt:
        payload["prompt"] = prompt
    # Image-to-video output follows the still, so aspect_ratio is only sent when no still pins the first frame.
    if image_input:
        payload["image"] = image_input
    else:
        payload["aspect_ratio"] = aspect_ratio
    if refs:
        payload["reference_images"] = refs
    if voices:
        payload["reference_audios"] = [{"voice_id": v} for v in voices]
    if last_frame_input:
        payload["last_frame"] = last_frame_input
    if keyframe_inputs:
        payload["keyframes"] = [{"image": k["image"], "timestamp_s": k["timestamp_s"]} for k in keyframe_inputs]
    result = await _submit_xai_video_payload(api_key, base_url, "generations", payload, modality=modality_used, operation="generate",
                                             aspect_ratio=aspect_ratio, duration=clamped_duration, resolution=resolution)
    if notes and isinstance(result, dict) and result.get("success"):
        result["model_note"] = "; ".join(notes)
    if resolution_note and isinstance(result, dict) and result.get("success"):
        result["resolution_note"] = resolution_note
    return result


async def _mutate_xai_video_async(*, api_key: str, base_url: str, prompt: str, video_url: str, endpoint: str,
                                  operation: str, duration: int) -> dict[str, Any]:
    """Edit or extend using a public HTTPS ``video_url`` input (``url`` on the wire)."""
    prompt = (prompt or "").strip()
    video_input = await _video_input_from_public_url(video_url or "", api_key=api_key, base_url=base_url)
    if not prompt:
        return _xai_error("prompt is required for xAI video edit/extend", "missing_prompt", prompt)
    if not video_input:
        return _xai_error("video_url must be a public HTTPS MP4 URL (the `video`/`public_url` from a prior Imagine result)", "missing_video", prompt)
    # Editing and extension exist only on the base ``grok-imagine-video`` model (xAI docs), so the
    # configured ``video_gen.model`` is deliberately NOT forwarded to these endpoints.
    payload: dict[str, Any] = {"model": DEFAULT_TEXT_TO_VIDEO_MODEL, "prompt": prompt,
                               "video": video_input, **({"duration": duration} if endpoint == "extensions" else {})}
    result = await _submit_xai_video_payload(api_key, base_url, endpoint, payload, modality=operation, operation=operation,
                                             aspect_ratio=DEFAULT_ASPECT_RATIO, duration=duration)
    # Say so when the configured model is not the one doing the work, instead of pinning silently.
    configured = _configured_model_id()
    if configured and configured != DEFAULT_TEXT_TO_VIDEO_MODEL and isinstance(result, dict) and result.get("success"):
        result.setdefault("model_note", f"{operation} runs on {DEFAULT_TEXT_TO_VIDEO_MODEL} (the only xAI tier with "
                                        f"editing/extension); the configured {configured} is not used for this call")
    return result


async def _submit_xai_video_payload(api_key: str, base_url: str, endpoint: str, payload: dict[str, Any], *, modality: str, operation: str,
                                    aspect_ratio: str, duration: int, resolution: Optional[str] = None) -> dict[str, Any]:
    """POST ``payload`` to ``/videos/{endpoint}``, poll ``/videos/{request_id}`` to a terminal status, shape the response."""
    # A pinned-frame request may legally omit ``prompt`` (docs: optional whenever a frame is pinned).
    prompt, resolved_model = payload.get("prompt") or "", payload["model"]
    try:
        from plugins.image_gen.xai.storage import build_xai_storage_options, maybe_mark_xai_storage_notice_seen, read_xai_imagine_storage_config
        storage_options = build_xai_storage_options("video_gen", filename_prefix="hermes-xai-video", extension="mp4")
        storage_notice = maybe_mark_xai_storage_notice_seen("video_gen")
        storage_cfg = read_xai_imagine_storage_config("video_gen")
    except Exception:
        storage_options, storage_notice, storage_cfg = None, None, {"enabled": False}
    if storage_options is not None:
        payload["storage_options"] = storage_options
    headers = _xai_headers(api_key)
    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(f"{base_url}/videos/{endpoint}", headers={**headers, "x-idempotency-key": str(uuid.uuid4())},
                                         json=payload, timeout=60)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            try:
                detail = exc.response.text[:500]
            except Exception:
                detail = ""
            return _xai_error(f"xAI submit failed ({exc.response.status_code}): {detail or exc}", "api_error", prompt, model=resolved_model)
        request_id = response.json().get("request_id")
        if not request_id:
            raise RuntimeError("xAI video response did not include request_id")
        elapsed, status, body = 0.0, "queued", {}
        while elapsed < DEFAULT_TIMEOUT_SECONDS:
            response = await client.get(f"{base_url}/videos/{request_id}", headers=headers, timeout=30)
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                # A rejected render (e.g. ``imagine:content-moderated``) surfaces as a 4xx on the poll
                # endpoint, so relay the provider's own message instead of a bare status line.
                try:
                    detail = (exc.response.json() or {})
                except Exception:
                    detail = {}
                code = detail.get("code") or ""
                message = (detail.get("error", {}) or {}).get("message") if isinstance(detail.get("error"), dict) else ""
                message = message or (detail.get("error") if isinstance(detail.get("error"), str) else "") or exc.response.text[:300]
                return _xai_error(f"xAI video request failed ({exc.response.status_code}{f' {code}' if code else ''}): {message}",
                                  f"xai_{code or 'http_error'}", prompt, model=resolved_model,
                                  aspect_ratio=aspect_ratio)
            body = response.json()
            status = (body.get("status") or "").lower()
            if status in _TERMINAL_POLL_STATUSES:
                break
            await asyncio.sleep(DEFAULT_POLL_INTERVAL_SECONDS)
            elapsed += DEFAULT_POLL_INTERVAL_SECONDS
        else:
            return _xai_error(f"Timed out waiting for xAI video request after {DEFAULT_TIMEOUT_SECONDS}s", "timeout", prompt,
                              model=resolved_model)
    if status != "done":
        message = (body.get("error", {}) or {}).get("message") or body.get("message")
        return _xai_error(message or f"xAI video request ended with status '{status}'", f"xai_{status}", prompt, model=resolved_model)
    video = body.get("video") if isinstance(body.get("video"), dict) else {}
    # Primary URL is the stored files-cdn HTTPS MP4 (``public_url``) when storage is enabled, else xAI's temporary
    # ``video.url``; pass it as ``video_url`` for edit/extend chaining. The temporary URL is only reported when it differs.
    file_output = video.get("file_output") if isinstance(video.get("file_output"), dict) else {}
    stored_public, temporary = (v.strip() if isinstance(v, str) else None for v in (file_output.get("public_url"), video.get("url")))
    public_video_url = stored_public or temporary or ""
    if not public_video_url:
        return _xai_error("xAI video request completed without a video URL", "empty_response", prompt, model=body.get("model") or resolved_model)
    extra: dict[str, Any] = {"request_id": request_id, "operation": operation, "storage_enabled": bool(storage_cfg.get("enabled"))}
    extra.update({k: v for k, v in (("resolution", resolution), ("storage_notice", storage_notice), ("public_url", stored_public),
                                    ("temporary_url", stored_public and temporary != stored_public and temporary)) if v})
    extra.update({k: file_output[k] for k in ("filename", "expires_at", "public_url_expires_at", "public_url_error", "storage_error")
                  if k in file_output}, **({"usage": body["usage"]} if body.get("usage") else {}))
    return success_response(video=public_video_url, model=body.get("model") or resolved_model, prompt=prompt, modality=modality,
                            aspect_ratio=aspect_ratio, duration=video.get("duration") or duration, provider="xai", extra=extra)


def _configured_for_xai_video() -> bool:
    try:
        section = load_config().get("video_gen")
    except Exception:
        return False
    return isinstance(section, dict) and section.get("provider") == "xai"


def _check_xai_video_requirements() -> bool:
    return _configured_for_xai_video() and has_xai_video_credentials()


def _clean_string(value: Any) -> Optional[str]:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _coerce_int(value: Any) -> Optional[int]:
    # bool is rejected (unlike video_generation_tool._coerce_int) so duration=true never becomes 1.
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


_VIDEO_URL_PARAM = {
    "type": "string",
    "description": (
        "Public HTTPS MP4 URL of the source video — the `video` or "
        "`public_url` from a prior xAI Imagine result."
    ),
}


def _xai_video_schema(name: str, verb: str, noun: str, prompt_verb: str, extra: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "description": (
            f"{verb} an existing video with xAI Imagine. This is separate from "
            f"`video_generate` because video {noun} is provider-specific. "
            "`video_url` must be the public HTTPS MP4 URL from a prior Imagine "
            "result (`video` or `public_url` on files-cdn)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": f"Instruction for how xAI should {prompt_verb} the source video.",
                },
                "video_url": _VIDEO_URL_PARAM,
                **extra,
            },
            "required": ["prompt", "video_url"],
        },
    }


XAI_VIDEO_EDIT_SCHEMA: dict[str, Any] = _xai_video_schema("xai_video_edit", "Edit", "editing", "modify", {})

XAI_VIDEO_EXTEND_SCHEMA: dict[str, Any] = _xai_video_schema(
    "xai_video_extend", "Extend", "extension", "continue", {
        "duration": {
            "type": "integer",
            "description": (
                "Desired extension duration in seconds. xAI clamps this "
                "to its supported range."
            ),
        },
    },
)


def _run_xai_video_tool(args: dict[str, Any], op: str, run, **extra: Any) -> str:
    prompt, video_url = _clean_string(args.get("prompt")), _clean_string(args.get("video_url"))
    if not prompt:
        return tool_error(f"prompt is required for xAI video {op}")
    if not (video_url and video_url.lower().startswith(("http://", "https://"))):  # public URL only
        return tool_error(
            "video_url must be a public HTTPS MP4 URL (the `video`/`public_url` "
            "from a prior Imagine result)"
        )
    if not _configured_for_xai_video():
        return json.dumps({
            "success": False,
            "error": (
                "xAI video edit/extend tools require `video_gen.provider` to be "
                "configured as `xai` via `hermes tools` -> Video Generation."
            ),
            "error_type": "provider_not_configured",
            "provider": "xai",
        })
    return json.dumps(run(prompt=prompt, video_url=video_url, **extra))


def _handle_xai_video_edit(args: dict[str, Any], **_kw: Any) -> str:
    return _run_xai_video_tool(args, "edit", run_xai_video_edit)


def _handle_xai_video_extend(args: dict[str, Any], **_kw: Any) -> str:
    return _run_xai_video_tool(args, "extend", run_xai_video_extend, duration=_coerce_int(args.get("duration")))


def register(ctx) -> None:
    """Plugin entry point — wire ``XAIVideoGenProvider`` and the edit/extend tools into the registry."""
    ctx.register_video_gen_provider(XAIVideoGenProvider())
    for name, schema, handler in (
        ("xai_video_edit", XAI_VIDEO_EDIT_SCHEMA, _handle_xai_video_edit),
        ("xai_video_extend", XAI_VIDEO_EXTEND_SCHEMA, _handle_xai_video_extend),
    ):
        ctx.register_tool(
            name=name, toolset="video_gen", schema=schema, handler=handler,
            check_fn=_check_xai_video_requirements, requires_env=[], is_async=False, emoji="video",
        )
