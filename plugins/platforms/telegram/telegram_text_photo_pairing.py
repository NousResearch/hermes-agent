"""Telegram text-then-photo pairing: one turn for a question and the image sent right after it.

A user often types a short question and sends the photo it is about a moment later. Telegram
delivers two updates. The text batch flushes after its quiet period (0.18 s for short text), while
the photo is still downloading and then waits in its own 0.8 s burst batch, so the agent answered
the question without the image and then got the image as a second turn (#33270).

The same holds for any attachment (video, voice, audio, document): a forward-with-comment sends
the comment first. Updates of one chat run one after another, so when the media handler starts, the text it belongs
with is still pending. Once the image passed the group gate, the handler *claims* that text batch before it awaits anything. Once its normal
quiet period is up, a claimed text flush waits for the image handler (bounded by
``CLAIM_MAX_WAIT_SECONDS``), and the image *absorbs* the text when it reaches the photo batcher.
A lone text, or an image that arrives after the text already flushed, is unchanged.
"""

import asyncio
import contextlib
import copy
import functools
import os
from typing import Any, Optional

from gateway.platforms.event import MessageEvent, MessageType, TextBatchKey
from gateway.platforms.helpers import caption_is_command
from plugins.platforms.telegram.telegram_batching import adopt_routing
from plugins.platforms.telegram.telegram_held_inbound import _ARRIVAL_ATTR
from plugins.platforms.telegram.telegram_media_group import CAPTION_TEXT_ATTR, is_forwarded, tracking_album_items
from plugins.platforms.telegram.telegram_media_fetch import sender_text

# Upper bound on how long a due text flush waits for a claiming image's download.
CLAIM_MAX_WAIT_SECONDS = 8.0


def _claims(adapter: Any) -> dict[int, tuple[TextBatchKey, MessageEvent, asyncio.Event]]:
    return adapter.__dict__.setdefault("_photo_text_claims", {})


# Shared with ``TelegramAdapter._cache_inbound_document`` so pairing and the image download path agree.
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".heic", ".heif", ".avif"})


def is_image_document(doc: Any) -> bool:
    """A document the download path caches as an image: an image filename or an ``image/*`` MIME type."""
    ext = os.path.splitext(getattr(doc, "file_name", None) or "")[1].lower()
    return ext in IMAGE_EXTENSIONS or (getattr(doc, "mime_type", None) or "").lower().startswith("image/")


def _carries_media(msg: Any) -> bool:
    """Any attachment the media handler downloads into the turn: images, and also video, voice,
    audio and documents (a forwarded clip with a comment arrives as TEXT, then the media; #105050)."""
    from plugins.platforms.telegram.telegram_rich_media import rich_media_items
    return (any(getattr(msg, attr, None) for attr in ("photo", "document", "video", "video_note", "voice", "audio"))
            or bool(rich_media_items(msg)))  # a photo/file inside rich_message blocks (#155902)


def claim_pending_text(adapter: Any, msg: Any, event: MessageEvent) -> None:
    """Pin the text-only batch waiting to flush in the lane the media's own ``event`` would batch under.

    Called once the image passed the group gate (an observe-only photo never joins a turn, so it must
    not hold one) and before the handler's first await. The lane is the event's text-batch key (topic
    recovery and observed-group sender included): a photo in topic B never holds topic A's question.
    """
    sender = getattr(getattr(msg, "from_user", None), "id", None)
    if not _carries_media(msg) or sender is None:
        return
    key = adapter._text_batch_slot(copy.copy(event))  # topic recovery rewrites in place
    pending = adapter._pending_text_batches.get(key)
    if (pending is None or str(pending.sender_id()) != str(sender)  # observed groups keep the sender off the source
            or pending.message_type != MessageType.TEXT or pending.media_urls
            or pending.reply_context_conflicts(event)
            or getattr(pending, "_photo_claim", None) is not None):
        return
    done = pending._photo_claim = asyncio.Event()  # type: ignore[attr-defined]
    _claims(adapter)[id(msg)] = (key, pending, done)


def with_comment(adapter: Any, comment: str, caption: Optional[str]) -> str:
    """The absorbed comment joined to the media's caption: comment first, unless the caption is a slash
    command, which must lead to parse (``/goal ...`` then the comment as its context)."""
    if not caption:
        return comment
    return adapter._merge_caption(caption, comment) if caption_is_command(caption) else adapter._merge_caption(comment, caption)


def absorb_claimed_text(adapter: Any, msg: Any, event: MessageEvent) -> None:
    """Move the claimed text into the image ``event`` (text first, then the caption) and cancel its flush.

    Only when the image lands in the same session/topic lane as the text: the key is recomputed on a
    copy because ``_text_batch_key`` applies topic recovery in place. The image then takes that
    lane's routing (the topic the question was already recovered into), so the merged turn cannot
    move to a topic bound later while the photo debounces. Every downloaded attachment passes here,
    so this is also where a forwarded one is marked.
    """
    if is_forwarded(msg):
        event.media_origin = {**dict.fromkeys(event.media_urls, "forwarded"), **event.media_origin}
    claim = _claims(adapter).get(id(msg))
    if claim is None:
        return
    key, pending, _done = claim
    routed = copy.copy(event)
    lane = key[0] if isinstance(key, tuple) else key
    if (adapter._pending_text_batches.get(key) is not pending or adapter._text_batch_key(routed) != lane
            or pending.reply_context_conflicts(event)):
        return  # flushed, rerouted, or no longer compatible
    adopt_routing(event, routed)
    adapter._pending_text_batches.pop(key, None)
    # The paired turn keeps the question's place, even if the photo debounces
    # faster than an earlier reply or slower than the next one.
    event.__dict__["_telegram_text_lane"] = lane
    if _ARRIVAL_ATTR in pending.__dict__:
        event.__dict__[_ARRIVAL_ATTR] = pending.__dict__[_ARRIVAL_ATTR]
    task = adapter._pending_text_batch_tasks.pop(key, None)
    if task is not None and not task.done():
        task.cancel()
    if event.typed_text is not None or pending.typed_text is not None:
        event.typed_text = with_comment(adapter, sender_text(pending), sender_text(event))
    event.text = with_comment(adapter, pending.text, event.text)
    if CAPTION_TEXT_ATTR in event.__dict__:  # a document inlined its text: an album merge rebuilds from the caption
        event.__dict__[CAPTION_TEXT_ATTR] = with_comment(adapter, pending.text, event.__dict__[CAPTION_TEXT_ATTR])
    event.absorb_reply_expected(pending)
    event.absorb_reply_context(pending)


def tracking_media_items(handler):
    """Decorate the media handler: album tracking, and the release of its text claim when it returns."""
    @functools.wraps(handler)
    async def wrapper(adapter, update, context):
        msg = adapter._effective_update_message(update)
        try:
            return await handler(adapter, update, context)
        finally:
            release_text_claim(adapter, msg)
    return tracking_album_items(wrapper)


def release_text_claim(adapter: Any, msg: Any) -> None:
    """Let a text flush the media handler for ``msg`` claimed proceed (no-op without a claim)."""
    claim = _claims(adapter).pop(id(msg), None) if msg is not None else None
    if claim is not None:
        claim[2].set()


async def wait_text_flush(adapter: Any, key: TextBatchKey, delay: float) -> None:
    """The text batch's quiet period, then (if an image claimed it) that image's handler, bounded."""
    await asyncio.sleep(delay)  # _flush_buffered orders all three families after the quiet period
    pending: Optional[MessageEvent] = adapter._pending_text_batches.get(key)
    done = getattr(pending, "_photo_claim", None)
    if done is not None:
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(done.wait(), CLAIM_MAX_WAIT_SECONDS)
