"""Image and audio content parts on the OpenAI-compatible endpoints (late-imported by ``api_server``).

Validators raise ``ValueError("<code>:<message>")``; the routes turn that into a 400. Audio is accepted
only on user messages and only when the model that will run the request takes audio natively
(``agent.media_input.decide_media_input_mode``); otherwise the request keeps today's refusal.
"""

from __future__ import annotations

import base64
import binascii
import logging
from typing import Any, Optional

from gateway.platforms.api_server_attachments import validate_base64_size

logger = logging.getLogger(__name__)
AUDIO_PART_TYPE = "input_audio"
# Formats the core ``input_audio`` part carries (Chat ``format`` / Responses data-URL MIME).
_AUDIO_FORMATS = {"wav": "wav", "mp3": "mp3"}
_AUDIO_MIMES = {"audio/wav": "wav", "audio/x-wav": "wav", "audio/wave": "wav", "audio/mpeg": "mp3", "audio/mp3": "mp3"}


def normalize_image_part(part: dict[str, Any]) -> dict[str, Any]:
    """Validate one image part (Responses top-level ``image_url`` string or Chat Completions
    ``{"url", "detail"}`` dict) into the canonical vision shape; raises ValueError."""
    detail = part.get("detail")
    image_ref = part.get("image_url")
    if isinstance(image_ref, dict):
        url_value = image_ref.get("url")
        detail = image_ref.get("detail", detail)
    else:
        url_value = image_ref
    if not isinstance(url_value, str) or not url_value.strip():
        raise ValueError("invalid_image_url:Image parts must include a non-empty image URL.")
    url_value = url_value.strip()
    lowered = url_value.lower()
    if lowered.startswith("data:"):
        if not lowered.startswith("data:image/") or "," not in url_value:
            raise ValueError(
                "unsupported_content_type:Only image data URLs are supported. "
                "Non-image data payloads are not supported.")
        header, _, data = url_value.partition(",")
        if "base64" not in header.lower().split(";")[1:]:
            raise ValueError("unsupported_content_type:Image data URLs must be base64-encoded.")
        validate_base64_size(data, "image")
    elif not (lowered.startswith("http://") or lowered.startswith("https://")):
        raise ValueError(
            "invalid_image_url:Image inputs must use http(s) URLs or data:image/... URLs.")
    image_part: dict[str, Any] = {"type": "image_url", "image_url": {"url": url_value}}
    if detail is not None:
        if not isinstance(detail, str) or not detail.strip():
            raise ValueError("invalid_content_part:Image detail must be a non-empty string when provided.")
        image_part["image_url"]["detail"] = detail.strip()
    return image_part


def normalize_audio_part(part: dict[str, Any]) -> dict[str, Any]:
    """Chat ``{"input_audio": {"data", "format"}}`` or Responses ``{"audio_url": "data:audio/...;base64,..."}``
    -> the core ``{"type": "input_audio", "input_audio": {"data", "format"}}``; raises ValueError."""
    if part.get("file_id"):
        raise ValueError("unsupported_content_type:Audio file_id references are not supported; send the clip inline.")
    payload, url = part.get("input_audio"), part.get("audio_url")
    if isinstance(payload, dict):
        data, fmt = payload.get("data"), _AUDIO_FORMATS.get(str(payload.get("format") or "").strip().lower())
    elif isinstance(url, str) and url.strip().lower().startswith("data:"):
        header, _, data = url.strip().partition(",")
        fmt = _AUDIO_MIMES.get(header[5:].split(";", 1)[0].strip().lower()) if ";base64" in header.lower() else None
    else:
        raise ValueError("invalid_content_part:Audio parts must carry input_audio {data, format} or a base64 audio_url data URL.")
    if fmt is None:
        raise ValueError("unsupported_content_type:Audio must be wav or mp3.")
    if not isinstance(data, str) or not data.strip():
        raise ValueError("invalid_content_part:Audio parts must include non-empty base64 data.")
    validate_base64_size(data.strip(), "audio")
    try:
        base64.b64decode(data.strip(), validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("invalid_content_part:Audio data must be valid base64.") from None
    return {"type": AUDIO_PART_TYPE, "input_audio": {"data": data.strip(), "format": fmt}}


def messages_carry_audio(messages: list[dict[str, Any]]) -> bool:
    return any(isinstance(m, dict) and isinstance(m.get("content"), list) and any(
        isinstance(p, dict) and p.get("type") == AUDIO_PART_TYPE for p in m["content"]) for m in messages)


async def audio_refusal(adapter: Any, messages: list[dict[str, Any]], refusal: Any, *, route, overrides,
                        session_key: Optional[str], to_thread: Any = None,
                        session_model: Optional[str] = None, confirmed_runtime_lock: bool = False) -> Any:
    """``refusal()`` (today's 400) when *messages* carry audio the request's model cannot take, else None."""
    import asyncio

    if not messages_carry_audio(messages):
        return None
    native = await (to_thread or asyncio.to_thread)(
        audio_input_native, adapter, route=route, overrides=overrides, session_key=session_key,
        session_model=session_model, confirmed_runtime_lock=confirmed_runtime_lock)
    return None if native else refusal()


def audio_input_native(adapter: Any, *, route: Optional[dict[str, Any]], overrides: dict[str, Any],
                       session_key: Optional[str], session_model: Optional[str] = None,
                       confirmed_runtime_lock: bool = False) -> bool:
    """Whether the model this request runs on takes audio natively, judged on the runtime the agent
    will be built with (``api_server_request_options.resolve_agent_runtime``: provider, model AND api_mode). Blocking
    (credential resolution, catalog lookup): call it off the event loop."""
    from agent.media_input import decide_media_input_mode
    from gateway.platforms.api_server_request_options import resolve_agent_runtime
    from hermes_cli.config import load_config

    try:
        model, rk, *_ = resolve_agent_runtime(
            adapter, session_id=session_key, gateway_session_key=session_key, route=route,
            session_model=session_model, confirmed_runtime_lock=confirmed_runtime_lock,
            requested_model=overrides.get("requested_model"), requested_provider=overrides.get("requested_provider"))
    except Exception:  # provider auth failure: admit, so the run reports the real error, not an audio refusal
        logger.debug("audio admission: runtime resolution failed; deferring to the run", exc_info=True)
        return True
    return decide_media_input_mode(
        "audio", str(rk.get("provider") or ""), str(model or ""), load_config(),
        requested_provider=str(overrides.get("requested_provider") or ""),
        api_mode=str(rk.get("api_mode") or ""),
        base_url=str(rk.get("base_url") or "").strip() or None) == "native"
