"""Telegram inbound album and photo-burst event merging, and one turn per inbound burst."""

import asyncio
import math
import time
from typing import Any, Optional

from gateway.platforms.event import MessageEvent
from gateway.platforms.helpers import caption_is_command
from plugins.platforms.telegram.telegram_media_group import CAPTION_TEXT_ATTR, caption_text, item_notes
from plugins.platforms.telegram.telegram_media_fetch import sender_text


def pad_inline_flags(event: MessageEvent) -> list[Optional[bool]]:
    """Represent unspecified legacy flags as None before appending media.

    Local twin of core's private ``gateway.platforms.base_media_flags`` helper: plugins may only
    import the published plugin API.
    """
    flags = list(getattr(event, "media_text_inlined", []) or [])
    return flags + [None] * (len(event.media_urls) - len(flags))


def adopt_routing(event: MessageEvent, routed: MessageEvent) -> None:
    """Give ``event`` the session routing already resolved on ``routed``: its source (identity kept)
    and the topic's prompt inputs, marked so a later merge keeps it. Every site that folds a
    question's turn into another event goes through here, so the merged turn never re-derives its
    topic from the newest binding at dispatch (a question recovered into topic 10 must not move)."""
    event._routing_unbound = routed.source.thread_id == event.source.thread_id  # type: ignore[attr-defined]
    event.source = routed.source
    event.auto_skill, event.channel_prompt = routed.auto_skill, routed.channel_prompt
    event._routing_pinned = True  # type: ignore[attr-defined]


def resolve_routing(adapter: Any, event: MessageEvent, *, unbound_again: bool = False) -> None:
    """Route ``event`` against the topic bindings as they are when it arrives, and pin that route.

    The recovery dispatch applies (``handle_message``), run before the event may join a batch, as the
    text batcher already does: a batch flushes up to seconds later, after another topic may have become
    the newest binding. An internally routed event names its session and is never recovered.

    ``unbound_again`` re-runs recovery on a pinned event that recovery left where it was (a lobby
    item sent before the user had any topic binding): dispatch recovers such an item into the newest
    binding anyway, so it holds no topic of its own to keep. A recovered or adopted route stays put.
    """
    if event.source is None:
        return
    if getattr(event, "_routing_pinned", False) and not (unbound_again and getattr(event, "_routing_unbound", False)):
        return
    before = event.source.thread_id
    if not str((event.metadata or {}).get("gateway_session_key") or "").strip():
        adapter._apply_topic_recovery(event)
        event._routing_unbound = event.source.thread_id == before  # type: ignore[attr-defined]
    event._routing_pinned = True  # type: ignore[attr-defined]


def merge_batched_event(pending: dict, key: str, event: MessageEvent, *, merge_caption, route_key, reroute) -> str:
    """Retain each attachment's inlining semantics when combining album items; return the lane used.

    Invariant: every event in one batch has the same resolved session key (``route_key``; callers
    route each event with ``resolve_routing`` first, so the key is fixed). An event whose base lane
    holds another route joins (or opens) the ``<key>|<route>`` lane, never the base one: a second
    question+photo pair, and the plain photos after it, stay in topic 20 when topic 10 opened the burst.
    A base-lane batch whose routing found no topic is routed again first (``reroute``): a burst or album
    straddling the user's first topic binding is one turn in that topic, as dispatch would route it.
    """
    route = route_key(event)
    lane = f"{key}|{route}"
    if key in pending and route_key(pending[key]) != route:
        reroute(pending[key])
    if lane not in pending and (key not in pending or route_key(pending[key]) == route):
        lane = key
    key, existing = lane, pending.get(lane)
    if existing is None:
        pending[key] = event
        return key
    existing.absorb_reply_expected(event)
    existing.media_text_inlined = pad_inline_flags(existing) + pad_inline_flags(event)
    typed = None if existing.typed_text is None and event.typed_text is None else merged_text(
        sender_text(existing), event, sender_text(event), merge_caption)
    existing.extend_media(event)
    existing.typed_text = typed
    captions = command_first(caption_text(existing), caption_text(event), merge_caption) \
        or merged_text(caption_text(existing), event, caption_text(event), merge_caption) or ""
    existing.text = merged_text(existing.text, event, event.text, merge_caption)
    if CAPTION_TEXT_ATTR in existing.__dict__ or CAPTION_TEXT_ATTR in event.__dict__:  # an item inlined file text
        existing.__dict__[CAPTION_TEXT_ATTR] = captions  # refreshed on every merge, so it never lags the text
        if caption_is_command(captions):
            # An album is judged by its ONE caption, which only one item carries. The uncaptioned siblings
            # inlined their text, which would become the command's arguments or hide the command; the files
            # stay attached and the agent is told to read them.
            existing.text = captions
            existing.media_text_inlined = [False if flag else flag for flag in pad_inline_flags(existing)]
    return key


def command_first(captions: str, incoming: str, merge_caption) -> Optional[str]:
    """The album's captions when a later item carries its command caption and an earlier one holds text
    (the comment absorbed by the first file): the command leads so it still parses. Else ``None``."""
    if captions and caption_is_command(incoming) and not caption_is_command(captions):
        return merge_caption(incoming, captions)
    return None


def merged_text(text: Optional[str], event: MessageEvent, incoming: Optional[str], merge_caption) -> Optional[str]:
    """``text`` with ``incoming`` (one album item's text) merged in: its caption deduped, its own notes kept."""
    caption, notes = incoming or "", []
    for note in reversed(item_notes(event)):
        if caption.endswith(note):  # two same-name or unnamed same-size items both keep their note
            caption, notes = caption[:-len(note)].rstrip("\n"), [note, *notes]
    if caption:
        text = merge_caption(text, caption)
    for note in notes:
        text = f"{text}\n\n{note}" if text else note
    return text


# An inbound burst (a comment plus several forwarded posts) lands in separate text, photo and album
# batches with their own timers, so a later forwarded text used to flush first and start a turn while
# the photo batch before it was still debouncing (or its download still running). The first batch to
# flush leads the burst: it waits while its sender still has batches pending in its topic, or a DM
# still has updates in flight, and the sender's batches that flush meanwhile join it.
BURST_MAX_HOLD_SECONDS = 10.0
_BURST_POLL_SECONDS = 0.05


def _bursts(adapter: Any) -> dict[str, list[MessageEvent]]:
    return adapter.__dict__.setdefault("_inbound_bursts", {})


def _burst_arriving(adapter: Any, event: MessageEvent) -> bool:
    """The sender still has a batch pending in this chat and topic, or this DM has updates in flight.
    Groups skip the in-flight check: other members' updates would hold every burst until the cap."""
    chat_id, thread_id, sender = event.source.chat_id, event.source.thread_id, str(event.sender_id())
    for batches in (adapter._pending_text_batches, adapter._pending_photo_batches, adapter._media_group_events):
        if any((ev.source.chat_id, ev.source.thread_id, str(ev.sender_id())) == (chat_id, thread_id, sender)
               for ev in batches.values()):
            return True
    chat_busy = getattr(getattr(getattr(adapter, "_app", None), "update_processor", None), "chat_busy", None)
    return event.source.chat_type == "dm" and chat_busy is not None and chat_busy(chat_id) is True


def join_burst(adapter: Any, event: MessageEvent) -> bool:
    """Hand a flushed batch to the burst its session and sender are leading; True when it joined."""
    parts = _bursts(adapter).get(adapter._event_session_key(event))
    if parts is None or str(parts[0].sender_id()) != str(event.sender_id()) or caption_is_command(event.text):
        return False
    parts.append(event)
    return True


def _arrival(event: MessageEvent) -> float:
    """Telegram message ids grow within a chat; a batch carries the id of its first message."""
    message_id = str(event.message_id or "")
    return float(message_id) if message_id.isdigit() else math.inf


async def lead_burst(adapter: Any, event: MessageEvent, committed: dict, slot: tuple) -> MessageEvent:
    """Wait for the slot's earlier batch to settle (dispatch in order), then hold ``event`` while its
    burst is still arriving. Returns the burst as one event, its batches merged in arrival order."""
    prior = committed.get(slot)
    committed[slot] = asyncio.current_task()
    if prior is not None and not prior.done():
        await asyncio.wait({prior})
    key, bursts = adapter._event_session_key(event), _bursts(adapter)
    if key in bursts or caption_is_command(event.text):  # never merged across senders; commands run as sent
        return event
    parts = bursts[key] = [event]
    try:
        deadline = time.monotonic() + BURST_MAX_HOLD_SECONDS
        while _burst_arriving(adapter, event) and time.monotonic() < deadline:
            await asyncio.sleep(_BURST_POLL_SECONDS)
    except asyncio.CancelledError:
        for part in parts[1:]:  # the caller re-holds ``event``; the batches that joined it are ours
            adapter._hold_inbound_event(part, where="burst-flush-cancelled")
        raise
    finally:
        del bursts[key]
    first, *rest = sorted(parts, key=_arrival)
    merged = {key: first}
    for part in rest:  # every part has this session key: one lane
        merge_batched_event(merged, key, part, merge_caption=adapter._merge_caption,
                            route_key=lambda _ev: key, reroute=lambda _ev: None)
    return first
