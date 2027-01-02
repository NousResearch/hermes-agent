"""Tell the conversation and its next model turn about an attachment that never arrived.

The model wrote its reply before the upload ran, so without a note it goes on as if the user has the file."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional
from urllib.parse import unquote, urlsplit

from agent.redact import redact_sensitive_text

if TYPE_CHECKING:
    from gateway.platforms.base import BasePlatformAdapter, SendResult
    from gateway.platforms.event import MessageEvent

_REASON_CHARS = 160
logger = logging.getLogger(__name__)


def _note_undelivered(adapter: BasePlatformAdapter, event: MessageEvent, paths: list[str], reason: Optional[str]) -> None:
    """One note per file, by name only, for the model's next turn in this chat."""
    if adapter.gateway_runner is None:
        return
    why = " ".join(redact_sensitive_text(reason or "", force=True, redact_url_credentials=True).split())[:_REASON_CHARS]
    adapter.gateway_runner._append_pending_turn_sidecar_notes(adapter._event_session_key(event), [
        f"[Attachment not delivered: {Path(path).name!r}{f' ({why})' if why else ''}. The user does not have it. "
        "Retry if the user still needs it.]" for path in dict.fromkeys(paths)])


def _maybe_arrived(result: SendResult) -> bool:
    """Some adapters schedule their own upload retry or cannot yet tell if the upload landed."""
    raw = result.raw_response if isinstance(result.raw_response, dict) else {}
    return any(raw.get(key) for key in ("delivery_uncertain", "ambiguous", "deferred_upload", "deferred"))


def media_send_lost(result: Optional[SendResult]) -> bool:
    """The platform refused the file and nobody has told the user yet."""
    if result is None or result.success or _maybe_arrived(result):
        return False
    return not (isinstance(result.raw_response, dict) and result.raw_response.get("failure_notice_sent"))


async def report_media_delivery_failure(
    adapter: BasePlatformAdapter, event: MessageEvent, result: Optional[SendResult], media_path: str,
    *, is_voice: bool = False, metadata: Optional[dict[str, Any]] = None,
) -> None:
    """A file that did not go out: note it for the model, and tell the user unless the adapter did."""
    if result is None or (result.success and not result.link_fallback) or _maybe_arrived(result):
        return
    logger.warning("[%s] Failed to send %s file: %s", adapter.name, Path(media_path).suffix.lower(), result.error)
    _note_undelivered(adapter, event, [media_path], result.error)
    if media_send_lost(result):
        await adapter._notify_media_delivery_failure(
            event.source.chat_id, media_path, is_voice=is_voice, metadata=metadata,
        )


async def report_image_batch_failure(
    adapter: BasePlatformAdapter, event: MessageEvent, result: Optional[SendResult], images: list[tuple[str, str]],
    *, metadata: Optional[dict[str, Any]] = None,
) -> None:
    """A batch none of whose pictures arrived. A link that went out in a picture's place is not a loss."""
    if result is None or result.success:
        return
    logger.warning("[%s] %d image(s) not delivered: %s", adapter.name, len(images), result.error)
    raw = result.raw_response if isinstance(result.raw_response, dict) else {}
    # ``link_fallback`` also covers an adapter's own notice; a local file never had a link to fall back to.
    lost = [url for url, _ in images if url.startswith("file://") or not (result.link_fallback or raw.get("linked"))]
    if lost and not _maybe_arrived(result):
        _note_undelivered(adapter, event, [unquote(urlsplit(url).path) or "image" for url in lost], result.error)
    if not (result.link_fallback or any(raw.get(key) for key in ("failure_notice_sent", "linked", "deferred"))):
        await adapter._notify_media_delivery_failure(event.source.chat_id, "", kind="image", metadata=metadata)


async def report_rejected_media(
    adapter: BasePlatformAdapter, event: MessageEvent, rejected: list[dict], *, metadata: Optional[dict[str, Any]] = None,
) -> None:
    """``MEDIA:`` files dropped before any upload (``filter_media_delivery_paths``): the model learns
    which and why; the user gets one notice without a name, since the path may be one they must not see."""
    if not rejected:
        return
    for item in rejected:
        _note_undelivered(adapter, event, [item["path"]], item["reason"])
    await adapter._notify_media_delivery_failure(event.source.chat_id, "", metadata=metadata)
