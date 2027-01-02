"""Opt-in bundled reply delivery: one transport message carrying text plus local attachments.

Adapters set ``combines_reply_attachments = True`` and override ``send_with_attachments`` when
their transport can put the reply body and every attachment in one message (email: one
multipart/mixed email instead of N+1 emails, #74321). The gateway final-text ledger path and
cron delivery use ``_combined_reply_attachments`` to collect local files for that single send.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from agent.i18n import t

_MEDIA_KIND_KEYS = frozenset({"audio", "video", "file", "image"})


def _media_failure_text(kind: str, file_name: str | None = None) -> str:
    """User-facing "couldn't deliver" notice; ``file_name`` is the only name ever shown."""
    kind_label = t(f"gateway.notify.media_kind.{kind}") if kind in _MEDIA_KIND_KEYS else kind
    if file_name:
        return t("gateway.notify.media_delivery_failed_with_name", kind=kind_label, file_name=file_name)
    return t("gateway.notify.media_delivery_failed", kind=kind_label)


@dataclass
class _ExtractedResponse:
    """Deliverable parts of a handler response (see ``_extract_response_content``)."""
    text_content: str
    images: list
    media_files: list
    local_files: list
    force_document_attachments: bool
    pre_extract: str
    staging_failed: bool = False


class _ReplyBundleMixin:
    """Mixin for adapters that can send reply text and all local attachments as ONE message."""
    combines_reply_attachments: bool = False

    async def send_with_attachments(self, chat_id: str, content: str, attachments: list[str], *,
                                    reply_to: Optional[str] = None,
                                    metadata: Optional[dict[str, Any]] = None) -> Any:
        """Send ``content`` and local attachment paths as one transport message when supported.
        Default: the normal text send followed by each file."""
        adapter: Any = self
        result = await adapter.send(chat_id=chat_id, content=content, reply_to=reply_to, metadata=metadata)
        for path in attachments or []:
            result = await adapter.send_document(chat_id=chat_id, file_path=path, reply_to=reply_to, metadata=metadata)
        return result

    def _combined_reply_attachments(self, extracted: _ExtractedResponse) -> Optional[list[str]]:
        """Local attachment paths for one combined reply, or None when this adapter cannot bundle
        or the reply carries a remote image URL (no local bytes to attach)."""
        if not self.combines_reply_attachments:
            return None
        from urllib.request import url2pathname
        paths: list[str] = []
        for image_url, _alt in extracted.images:
            if not image_url.startswith("file://"):
                return None
            paths.append(url2pathname(image_url[7:]))
        paths.extend(path for path, _is_voice in extracted.media_files)
        paths.extend(extracted.local_files)
        return paths or None
