"""Per-image batch delivery and outcome aggregation for ``BasePlatformAdapter.send_multiple_images``.

Split out of ``gateway/platforms/base.py`` so ``send_multiple_images`` and platform overrides can
report whether a failed batch (``success=False``, #160210) already fell back to text links
(``raw_response["linked"]`` / ``link_fallback``), already emitted an adapter failure notice
(``raw_response["failure_notice_sent"]``), or has uncertain delivery
(``raw_response["delivery_uncertain"]``). Callers such as post-stream media delivery read those
fields to avoid duplicate or contradictory failure notices.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional
from urllib.request import url2pathname

from gateway.platforms.base_log_safety import safe_url_for_log

# Log-record parity with gateway/platforms/base.py.
logger = logging.getLogger("gateway.platforms.base")


class ImageBatchOutcome:
    """Tracks delivery outcomes across one ``send_multiple_images`` call."""

    def __init__(self, total: int) -> None:
        self.total = total
        self.delivered = False
        self.linked: list[str] = []
        self.notice_sent = False
        self.uncertain = False
        self.unhandled = False

    def record_item(self, image_url: str, result: Any) -> None:
        """Record a single ``send_image`` / ``send_image_file`` / ``send_animation`` result."""
        if getattr(result, "success", False):
            if getattr(result, "link_fallback", False):
                self.linked.append(image_url)
            else:
                self.delivered = True
            return
        raw = getattr(result, "raw_response", None)
        handled = False
        if isinstance(raw, dict):
            if raw.get("failure_notice_sent"):
                self.notice_sent = handled = True
            if raw.get("delivery_uncertain") or raw.get("ambiguous"):
                self.uncertain = handled = True
        if not handled:
            self.unhandled = True

    def record_link_send(self, image_url: str, result: Any) -> None:
        """Record an explicit text-link fallback sent via ``adapter.send``."""
        if getattr(result, "success", True):
            self.linked.append(image_url)
        else:
            self.unhandled = True

    def record_missing(self, count: int) -> None:
        """Mark *count* skipped items that neither uploaded nor fell back to a link."""
        if count > 0:
            self.unhandled = True

    def record_notice_chunk(self, *, sent_notice: bool, notices: int, chunk_size: int) -> None:
        """Record an all-skipped chunk (e.g. Discord oversized-image preflight)."""
        if sent_notice and notices >= chunk_size > 0:
            self.notice_sent = True
        else:
            self.unhandled = True

    def merge_fallback(self, fallback: Any, chunk_size: int) -> None:
        """Merge a per-image fallback ``SendResult`` for *chunk_size* items."""
        if getattr(fallback, "success", False):
            self.delivered = True
            return
        if chunk_size <= 0:
            return
        raw = getattr(fallback, "raw_response", None)
        raw = raw if isinstance(raw, dict) else {}
        fb_linked = list(raw.get("linked") or ())
        self.linked.extend(fb_linked)
        fb_notice = bool(raw.get("failure_notice_sent"))
        fb_uncertain = bool(raw.get("delivery_uncertain") or raw.get("ambiguous"))
        if fb_notice:
            self.notice_sent = True
        if fb_uncertain:
            self.uncertain = True
        if not (getattr(fallback, "link_fallback", False) or fb_notice or fb_uncertain or len(fb_linked) >= chunk_size):
            self.unhandled = True

    def to_result(self) -> Any:
        """Build the final ``SendResult`` preserving #160210's ``success``/``error`` contract."""
        from gateway.platforms.base import SendResult

        if self.delivered:
            return SendResult(success=True, error=None)
        raw: dict[str, Any] = {}
        if self.linked:
            raw["linked"] = self.linked
        if not self.unhandled:
            if self.notice_sent:
                raw["failure_notice_sent"] = True
            if self.uncertain:
                raw["delivery_uncertain"] = True
        all_linked = not self.unhandled and self.total > 0 and len(self.linked) >= self.total
        return SendResult(
            success=False,
            error="all images failed to send",
            raw_response=raw or None,
            link_fallback=all_linked,
        )


async def send_images_individually(
    adapter: Any, chat_id: str, images: list[tuple[str, str]],
    metadata: Optional[dict[str, Any]] = None, human_delay: float = 0.0,
) -> Any:
    """Default ``BasePlatformAdapter.send_multiple_images`` loop (one image at a time)."""
    from gateway.platforms.base import SendResult

    if not images:
        return SendResult(success=False, error="no images to send")
    outcome = ImageBatchOutcome(len(images))
    for image_url, alt_text in images:
        if human_delay > 0:
            await asyncio.sleep(human_delay)
        try:
            logger.info("[%s] Sending image: %s (alt=%d chars)", adapter.name,
                        safe_url_for_log(image_url), len(alt_text or ""))
            if image_url.startswith("file://"):
                sender, url_kw = adapter.send_image_file, {"image_path": url2pathname(image_url[7:])}
            elif adapter._is_animation_url(image_url):
                sender, url_kw = adapter.send_animation, {"animation_url": image_url}
            else:
                sender, url_kw = adapter.send_image, {"image_url": image_url}
            img_result = await sender(
                chat_id=chat_id, **url_kw, caption=alt_text or None, metadata=metadata)
            if not img_result.success:
                logger.error("[%s] Failed to send image: %s", adapter.name, img_result.error)
            outcome.record_item(image_url, img_result)
        except Exception as img_err:
            logger.error("[%s] Error sending image: %s", adapter.name, img_err, exc_info=True)
            outcome.unhandled = True
    return outcome.to_result()
