"""Telegram inbound album and photo-burst event merging, and one turn per inbound burst."""

import asyncio
import math
import time
from dataclasses import dataclass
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
# flush leads the burst: it waits while its sender still has batches pending in its thread, or its
# thread's FIFO lane still has updates in flight, and the sender's batches that flush meanwhile join it.
BURST_MAX_HOLD_SECONDS = 10.0
_BURST_POLL_SECONDS = 0.05


@dataclass
class _Burst:
    parts: list[MessageEvent]  # emptied by a reset: the held input is discarded, never replayed
    leader: asyncio.Task


def _bursts(adapter: Any) -> dict[tuple, _Burst]:
    return adapter.__dict__.setdefault("_inbound_bursts", {})


def _burst_key(adapter: Any, event: MessageEvent) -> tuple:
    """Session, delivery thread and sender: ``dm_threads: shared`` gives two threads one session, yet
    each keeps its own batches and answer, and two senders never share a turn."""
    return adapter._event_session_key(event), event.source.thread_id, str(event.sender_id())


def _burst_arriving(adapter: Any, event: MessageEvent, key: tuple) -> bool:
    """The sender still has a batch pending in this thread, or this DM thread's lane has updates in flight.
    Groups skip the in-flight check: other members' updates would hold every burst until the cap."""
    for batches in (adapter._pending_text_batches, adapter._pending_photo_batches, adapter._media_group_events):
        if any(_burst_key(adapter, ev) == key for ev in batches.values()):
            return True
    lane_busy = getattr(getattr(getattr(adapter, "_app", None), "update_processor", None), "lane_busy", None)
    return (event.source.chat_type == "dm" and lane_busy is not None
            and lane_busy(event.source.chat_id, event.source.thread_id) is True)


def _join_burst(adapter: Any, event: MessageEvent) -> bool:
    """Hand a flushed batch to the burst its session, thread and sender are leading; True when it joined.
    A batch that quotes a different message than the burst stays out: one turn carries one reply context."""
    burst = _bursts(adapter).get(_burst_key(adapter, event))
    if (burst is None or caption_is_command(event.text)
            or any(part.reply_context_conflicts(event) for part in burst.parts)):
        return False
    burst.parts.append(event)
    return True


def drop_session_bursts(adapter: Any, session_key: str) -> int:
    """A ``/new``, ``/stop`` or ``/reset`` discards the bursts held for ``session_key``: their leaders
    dispatch nothing. Unlike a cancel (teardown), which re-holds the input for replay. Returns the count."""
    bursts = _bursts(adapter)
    dropped = [key for key in bursts if key[0] == session_key]
    for key in dropped:
        bursts.pop(key).parts.clear()
    return len(dropped)


def _arrival(event: MessageEvent) -> float:
    """Telegram message ids grow within a chat; a batch carries the id of its first message."""
    message_id = str(event.message_id or "")
    return float(message_id) if message_id.isdigit() else math.inf


def split_burst_at_album(adapter: Any, batch_key: str, event: MessageEvent) -> None:
    """A standalone photo arriving after an album its pending photo burst predates starts a new burst
    batch: photos 1 and 4 around album 2-3 stay 1, 2-3, 4 once the burst leader orders the batches."""
    pending = adapter._pending_photo_batches.get(batch_key)
    if pending is None or not any(
            _burst_key(adapter, album) == _burst_key(adapter, pending) and _arrival(pending) < _arrival(album) < _arrival(event)
            for album in adapter._media_group_events.values()):
        return
    split_key = f"{batch_key}#{pending.message_id}"
    adapter._pending_photo_batches[split_key] = adapter._pending_photo_batches.pop(batch_key)
    task = adapter._pending_photo_batch_tasks.pop(batch_key, None)
    if task is not None:
        task.cancel()
    adapter._pending_photo_batch_tasks[split_key] = asyncio.create_task(adapter._flush_photo_batch(split_key))


async def lead_burst(adapter: Any, event: MessageEvent, committed: dict, slot: tuple) -> Optional[MessageEvent]:
    """Fold ``event`` into the burst its sender is leading, or wait for the slot's earlier batch to settle
    (dispatch in order), then hold ``event`` while its burst is still arriving. Returns the burst as one
    event, its batches merged in arrival order; ``None`` when ``event`` joined a burst or a reset
    discarded the held one."""
    if _join_burst(adapter, event):
        return None
    prior = committed.get(slot)
    committed[slot] = asyncio.current_task()
    if prior is not None and not prior.done():
        await asyncio.wait({prior})
    key, bursts = _burst_key(adapter, event), _bursts(adapter)
    if caption_is_command(event.text):  # commands run as sent
        return event
    if (running := bursts.get(key)) is not None:  # a burst it could not join (another quote): own turn, after it
        await asyncio.wait({running.leader})
        return event
    burst = bursts[key] = _Burst([event], committed[slot])
    try:
        deadline = time.monotonic() + BURST_MAX_HOLD_SECONDS
        while burst.parts and _burst_arriving(adapter, event, key) and time.monotonic() < deadline:
            await asyncio.sleep(_BURST_POLL_SECONDS)
    except asyncio.CancelledError:
        for part in burst.parts[1:]:  # the caller re-holds ``event``; the batches that joined it are ours
            adapter._hold_inbound_event(part, where="burst-flush-cancelled")
        raise
    finally:
        if bursts.get(key) is burst:
            del bursts[key]
    if not burst.parts:
        return None
    first, *rest = sorted(burst.parts, key=_arrival)
    session_key = key[0]
    merged = {session_key: first}
    for part in rest:  # every part has this burst key: one lane
        first.absorb_reply_context(part)  # a quoted question after an unquoted photo keeps its quote
        merge_batched_event(merged, session_key, part, merge_caption=adapter._merge_caption,
                            route_key=lambda _ev: session_key, reroute=lambda _ev: None)
    return first
