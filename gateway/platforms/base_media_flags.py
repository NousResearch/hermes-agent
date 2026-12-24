"""Per-attachment flags: inlining on inbound media, and the outcome of an outbound image batch."""
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Optional

from gateway.platforms.event import MessageEvent

if TYPE_CHECKING:
    from gateway.platforms.base import SendResult


def pad_inline_flags(event: MessageEvent) -> list[Optional[bool]]:
    """Represent unspecified legacy flags as None before appending or filtering media."""
    flags = list(getattr(event, "media_text_inlined", []) or [])
    return flags + [None] * (len(event.media_urls) - len(flags))


def image_batch_outcome(results: "Sequence[SendResult]") -> dict[str, Any]:
    """``SendResult`` fields for images sent one by one. ``link_fallback``: no image landed, but a
    link or failure notice reached the chat. A lost receipt (``raw_response["ambiguous"]``, relay)
    marks the whole batch, so callers treat it as unverified rather than confirmed."""
    raws = [r.raw_response if isinstance(r.raw_response, dict) else {} for r in results]
    delivered = any(r.success and not r.link_fallback for r in results)
    shown = any(r.success for r in results) or any(raw.get("failure_notice_sent") for raw in raws)
    return {
        "success": delivered,
        "error": None if delivered else "all images failed to send",
        "link_fallback": shown and not delivered,
        "raw_response": {"ambiguous": True} if any(raw.get("ambiguous") for raw in raws) else None,
    }
