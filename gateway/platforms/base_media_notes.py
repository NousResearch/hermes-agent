"""Report a confirmed upload failure to the conversation and its next model turn."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from gateway.platforms.base import BasePlatformAdapter, SendResult
    from gateway.platforms.event import MessageEvent


async def report_media_delivery_failure(
    adapter: BasePlatformAdapter, event: MessageEvent, result: SendResult, media_path: str,
    *, is_voice: bool = False, metadata: Optional[dict[str, Any]] = None,
) -> None:
    # Some adapters schedule their own upload retry or cannot yet tell if the upload landed.
    raw = result.raw_response if isinstance(result.raw_response, dict) else {}
    if raw.get("delivery_uncertain") or raw.get("deferred_upload"):
        return
    if adapter.gateway_runner is not None:
        adapter.gateway_runner._append_pending_turn_sidecar_notes(adapter._event_session_key(event), [
            f"[Attachment not delivered: {Path(media_path).name!r}. Retry if the user still needs it.]",
        ])
    if not raw.get("failure_notice_sent"):
        await adapter._notify_media_delivery_failure(
            event.source.chat_id, media_path, is_voice=is_voice, metadata=metadata,
        )
