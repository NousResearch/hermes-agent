"""Local GIF uploads for Telegram animation sends.

A ``file://`` GIF or a local ``.gif`` path is uploaded as a file so Telegram plays it
inline. Remote GIF URLs stay on ``sendAnimation`` and still fall back to a photo.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional
from urllib.parse import unquote, urlsplit
from urllib.request import url2pathname

from gateway.platforms.base import SendResult

from plugins.platforms.telegram.telegram_chat_migration import sent_message_id
from plugins.platforms.telegram.telegram_media_retry import unconfirmed_media_result
from plugins.platforms.telegram.telegram_send_errors import _redact_telegram_error_text

logger = logging.getLogger("plugins.platforms.telegram.adapter")


def _file_url_to_path(file_url: str) -> str:
    """Decode a file URI once, including drive-letter and UNC forms on the host OS.

    ``"file://" + quote(path)`` encodes ``:`` and ``\\``, so ``urlsplit`` would treat a
    Windows drive or UNC path as the host and prefix ``//``. A literal
    ``file://C:\\dir\\a.png`` is not a URI either. One percent-decode of that remainder
    is the caller's path. ``Path.as_uri()`` and ``file://host/share`` still use ``urlsplit``.
    """
    rest = file_url[7:] if file_url.lower().startswith("file://") else file_url
    if "\\" in rest:
        return unquote(rest)
    decoded = unquote(rest)
    drive = len(decoded) >= 2 and decoded[0].isalpha() and decoded[1] == ":"
    if drive or decoded.startswith("\\\\"):
        return decoded
    parsed = urlsplit(file_url if "://" in file_url else f"file://{file_url}")
    netloc = parsed.netloc
    if netloc and netloc.lower() != "localhost":
        return url2pathname(f"//{netloc}{parsed.path}")
    return url2pathname(parsed.path)


def _animation_local_path(animation_url: str) -> Optional[str]:
    """Filesystem path when ``animation_url`` is a local GIF, else ``None`` (remote URL)."""
    if animation_url.lower().startswith("file://"):
        return _file_url_to_path(animation_url)
    # Flood re-upload hands back a copied filesystem path, not a URI.
    if "://" in animation_url:
        return None
    if os.path.splitext(animation_url)[1].lower() == ".gif":
        return animation_url
    return None


async def send_animation(
    adapter: Any, chat_id: str, animation_url: str, caption: Optional[str] = None,
    reply_to: Optional[str] = None, metadata: Optional[dict[str, Any]] = None,
) -> SendResult:
    """Send a remote or local GIF as a Telegram animation (auto-plays inline)."""
    local_path = _animation_local_path(animation_url)
    if local_path is not None:
        return await _send_local_animation(
            adapter, chat_id, local_path, animation_url, caption, reply_to, metadata)
    return await _send_remote_animation(adapter, chat_id, animation_url, caption, reply_to, metadata)


async def _send_local_animation(
    adapter: Any, chat_id: str, local_path: str, animation_url: str, caption: Optional[str],
    reply_to: Optional[str], metadata: Optional[dict[str, Any]],
) -> SendResult:
    async def _animation_failed(exc: Exception) -> SendResult:
        logger.warning(
            "[%s] Failed to send Telegram local animation, trying document fallback: %s",
            adapter.name, _redact_telegram_error_text(exc), exc_info=exc)
        return await adapter.send_document(
            chat_id=chat_id, file_path=local_path, caption=caption,
            file_name=os.path.basename(local_path), reply_to=reply_to, metadata=metadata)

    def _redo(path: Optional[str]) -> Any:
        # A deferred flood re-upload passes a private copy; None repeats the original URL.
        return adapter.send_animation(chat_id, path or animation_url, caption, reply_to, metadata)

    return await adapter._send_local_file(
        "Animation", local_path, chat_id, reply_to, metadata, "animation",
        lambda handle: {"animation": handle, "caption": adapter._caption_1024(caption)},
        _animation_failed, _redo, local_path)


async def _send_remote_animation(
    adapter: Any, chat_id: str, animation_url: str, caption: Optional[str],
    reply_to: Optional[str], metadata: Optional[dict[str, Any]],
) -> SendResult:
    if not adapter._bot:
        return SendResult(success=False, error="Not connected")
    try:
        msg = await adapter._send_media(
            adapter._bot.send_animation, chat_id, reply_to, metadata, "animation",
            animation=animation_url, caption=adapter._caption_1024(caption))
        return SendResult(success=True, message_id=sent_message_id(msg))
    except Exception as exc:
        recovered = await adapter._media_flood_recover(
            exc, chat_id,
            lambda _path: adapter.send_animation(chat_id, animation_url, caption, reply_to, metadata),
            "animation", metadata=metadata)
        if recovered is not None:
            return recovered
        if (uncertain := unconfirmed_media_result(exc, "animation", as_failure=True)) is not None:
            return uncertain
        logger.error(
            "[%s] Failed to send Telegram animation, falling back to photo: %s", adapter.name,
            _redact_telegram_error_text(exc), exc_info=True)
        return await adapter.send_image(chat_id, animation_url, caption, reply_to, metadata=metadata)
