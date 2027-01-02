"""Telegram album (``media_group_id``) debounce: one album, one turn.

Telegram sends each album item as its own update, and the adapter downloads each item before
merging it. Updates of one chat run one after another (``PerChatUpdateProcessor``), so a sibling
whose download is still running has not been merged when the first item's debounce fires.
Without tracking, a slow download split the album across turns (#74965, #150720). Each album
item now counts as *in flight* from the moment its handler starts. The flush waits for in-flight
siblings, bounded by ``MEDIA_GROUP_MAX_WAIT_SECONDS`` so one stuck download cannot hold the album.
"""

import asyncio
import contextlib
import functools
from collections import OrderedDict
from typing import Any, Iterator, Optional

from agent.context_references import inert_references
from gateway.platforms.event import MessageEvent

# Private event attribute: an item's own notes (too large, …), which an album merge never dedupes away
# (#151871). Not ``event.metadata``: native admission refuses any metadata key outside its allowlist.
ITEM_NOTES_ATTR = "_telegram_item_notes"


def is_forwarded(message: Any) -> bool:
    """Whether somebody else may have written this message's text or file: Telegram marks every forward."""
    return getattr(message, "forward_origin", None) is not None


def append_note(existing: Optional[str], note: str) -> str:
    """``existing`` followed by an adapter note. The note can name a file, and its uploader picks that
    name, so an ``@`` reference in it stays literal."""
    if not note:
        return existing or ""
    note = inert_references(note)
    return f"{existing}\n\n{note}" if existing else note


def add_item_note(event: Any, note: str) -> None:
    """Append ``note`` to the event text (the caption survives) and record it as this item's own note."""
    note = inert_references(note)
    event.text = append_note(event.text, note)
    event.__dict__.setdefault(ITEM_NOTES_ATTR, []).append(note)
    if CAPTION_TEXT_ATTR in event.__dict__:
        caption = event.__dict__[CAPTION_TEXT_ATTR]
        event.__dict__[CAPTION_TEXT_ATTR] = f"{caption}\n\n{note}" if caption else note


def item_notes(event: Any) -> list[str]:
    return list(getattr(event, ITEM_NOTES_ATTR, None) or [])


# Private event attribute: the item's text WITHOUT any inlined file content (caption + notes). An album
# merge builds it alongside the full text, so the album's one caption is judged on its own.
CAPTION_TEXT_ATTR = "_telegram_caption_text"


def inline_item_text(event: Any, injection: str) -> None:
    """Prepend a document's text to the item's caption and flag it inlined (``media_text_inlined``).
    A forwarded document is not the sender's text: its ``@`` references stay literal."""
    if is_forwarded(getattr(event, "raw_message", None)):
        injection = inert_references(injection)
    event.__dict__[CAPTION_TEXT_ATTR] = event.text or ""
    if event.typed_text is None:
        event.typed_text = event.text or ""
    event.text = f"{injection}\n\n{event.text}" if event.text else injection
    event.media_text_inlined = [True]


def caption_text(event: Any) -> str:
    """The event's text without inlined file content (its full text when nothing was inlined)."""
    return event.__dict__.get(CAPTION_TEXT_ATTR, event.text or "")

# Upper bound on how long a due flush waits for in-flight siblings before sending what it has.
MEDIA_GROUP_MAX_WAIT_SECONDS = 8.0
_IN_FLIGHT_POLL_SECONDS = 0.05
_MAX_WAIT_SECONDS_CEILING = 10.0


def _in_flight(adapter: Any) -> dict[str, int]:
    return adapter.__dict__.setdefault("_media_group_in_flight", {})


# Albums kept for a later reply: Telegram hands the bot only the one item the user replied to.
MAX_REMEMBERED_ALBUMS = 256


def remember_album_item(adapter: Any, msg: Any) -> None:
    """Keep an album item's message (its file ids, not its bytes), received or sent by the bot."""
    group = getattr(msg, "media_group_id", None)
    if group is None:
        return
    albums = adapter.__dict__.setdefault("_remembered_albums", OrderedDict())
    key = (msg.chat.id, str(group))
    albums.setdefault(key, {})[msg.message_id] = msg
    albums.move_to_end(key)
    while len(albums) > MAX_REMEMBERED_ALBUMS:
        albums.popitem(last=False)


def album_of(adapter: Any, msg: Any) -> list[Any]:
    """Every remembered item of ``msg``'s album in the order sent, ``msg`` included; just ``msg`` otherwise."""
    group = getattr(msg, "media_group_id", None)
    if group is None:
        return [msg]
    items = adapter.__dict__.get("_remembered_albums", {}).get((msg.chat.id, str(group)), {})
    return [item for _, item in sorted({**items, msg.message_id: msg}.items())]


@contextlib.contextmanager
def tracking_album_item(adapter: Any, msg: Any) -> Iterator[None]:
    """Count ``msg`` as an in-flight album item while its handler runs (download, cache, merge)."""
    group = getattr(msg, "media_group_id", None) if msg is not None else None
    if group is None:
        yield
        return
    remember_album_item(adapter, msg)
    key, counts = str(group), _in_flight(adapter)
    counts[key] = counts.get(key, 0) + 1
    try:
        yield
    finally:
        left = counts.get(key, 1) - 1
        if left > 0:
            counts[key] = left
        else:
            counts.pop(key, None)


def tracking_album_items(handler):
    """Decorate the media handler: its album item is in flight from arrival until the handler returns."""
    @functools.wraps(handler)
    async def wrapper(adapter, update, context):
        with tracking_album_item(adapter, adapter._effective_update_message(update)):
            return await handler(adapter, update, context)
    return wrapper


def media_group_wait_seconds(adapter: Any) -> float:
    """Debounce after the last merged item: ``platforms.telegram.extra.media_group_wait_seconds``."""
    return adapter._coerce_float_extra(
        "media_group_wait_seconds", adapter.MEDIA_GROUP_WAIT_SECONDS, max_value=_MAX_WAIT_SECONDS_CEILING)


async def queue_media_group_event(adapter: Any, media_group_id: str, event: MessageEvent) -> None:
    """Merge an album item into its pending event and (re)arm the album's flush."""
    adapter._note_arrival(event)
    if adapter._should_drop_delayed_delivery():
        adapter._hold_inbound_event(event, where="media-group-enqueue")
        return
    media_group_id = adapter._merge_into_pending(adapter._media_group_events, media_group_id, event)
    adapter._accept_update()
    prior_task = adapter._media_group_tasks.get(media_group_id)
    if prior_task:
        prior_task.cancel()
    adapter._media_group_tasks[media_group_id] = asyncio.create_task(adapter._flush_media_group_event(media_group_id))


async def flush_media_group_event(adapter: Any, media_group_id: str) -> None:
    """Debounce, then wait (bounded) for in-flight siblings, then dispatch the merged album.

    Waiting happens before ``_flush_buffered`` pops the event, so a sibling that lands meanwhile
    cancels this task (via ``queue_media_group_event``) and nothing is lost."""
    await asyncio.sleep(media_group_wait_seconds(adapter))
    loop = asyncio.get_running_loop()
    deadline = loop.time() + MEDIA_GROUP_MAX_WAIT_SECONDS
    group = media_group_id.split("|", 1)[0]  # a lane split off by resolved routing still waits for its album's siblings
    while _in_flight(adapter).get(group, 0) > 0 and loop.time() < deadline:
        await asyncio.sleep(_IN_FLIGHT_POLL_SECONDS)
    await adapter._flush_buffered(
        adapter._media_group_events, adapter._media_group_tasks, media_group_id, 0, "media-group")
