"""Telegram inbound album and photo-burst event merging."""

import asyncio
from typing import Any, Optional

from gateway.platforms.event import MessageEvent
from gateway.platforms.helpers import caption_is_command
from plugins.platforms.telegram.telegram_held_inbound import _ARRIVAL_ATTR
from plugins.platforms.telegram.telegram_media_group import CAPTION_TEXT_ATTR, caption_text, item_notes
from plugins.platforms.telegram.telegram_media_fetch import sender_text


def dispatch_lanes(where: str, key, event) -> set[tuple[str, str]]:
    """Overflow slots share the dispatch queue of the batch they split from.
    A question absorbed into a burst or album still occupies its text lane too."""
    if where == "text":
        return {("text", key[0] if isinstance(key, tuple) else key)}
    lanes = {(where, key.partition("|")[0])}  # before the route and reply suffixes
    if lane := getattr(event, "_telegram_text_lane", None):
        lanes.add(("text", lane))
    return lanes


async def wait_earlier_batches(adapter: Any, event, lanes) -> None:
    """Wait for older timers in these lanes, including a question whose timer
    was replaced by its photo's. Recheck after a timer is cancelled or rearmed."""
    arrival = getattr(event, _ARRIVAL_ATTR, None)
    if arrival is None:
        return
    buffers = (
        ("text", getattr(adapter, "_pending_text_batches", {}), getattr(adapter, "_pending_text_batch_tasks", {})),
        ("photo", getattr(adapter, "_pending_photo_batches", {}), getattr(adapter, "_pending_photo_batch_tasks", {})),
        ("media-group", getattr(adapter, "_media_group_events", {}), getattr(adapter, "_media_group_tasks", {})),
    )
    while earlier := {
        tasks[slot] for kind, pending, tasks in buffers for slot, other in pending.items()
        if getattr(other, _ARRIVAL_ATTR, arrival) < arrival and slot in tasks
        and not tasks[slot].done() and lanes.intersection(dispatch_lanes(kind, slot, other))
    }:
        await asyncio.wait(earlier)


async def wait_committed_batches(committed, lanes, *, flush_task=None) -> None:
    """Register a popped timer before yielding. Direct handlers only wait on the timers."""
    prior = {task for task, active in committed.items() if lanes & active}
    if flush_task is not None:
        committed[flush_task] = lanes
    if prior:
        await asyncio.wait(prior)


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
    A conflicting reply opens a new lane under that route, and later attachments continue its latest lane.
    """
    route = route_key(event)
    lane = f"{key}|{route}"
    if (base := pending.get(key)) is not None and route_key(base) != route:
        reroute(base)
    primary = key if lane not in pending and (base is None or route_key(base) == route) else lane
    reply_prefix = f"{lane}|reply:"
    slot = next((slot for slot in reversed(pending) if slot == primary or slot.startswith(reply_prefix)), primary)
    existing = pending.get(slot)
    if existing is not None and existing.reply_context_conflicts(event):
        index = int(slot.removeprefix(reply_prefix)) + 1 if slot.startswith(reply_prefix) else 1
        slot, existing = f"{reply_prefix}{index}", None
    if existing is None:
        pending[slot] = event
        return slot
    # Both live dispatch and held replay use this stamp. An unquoted burst adopting
    # a later reply must not jump ahead of an intervening question, while an already-
    # paired reply keeps its original position when later attachments join it.
    if not existing._replies_to_message() and event._replies_to_message():
        arrival = getattr(event, _ARRIVAL_ATTR, None)
        if arrival is not None and arrival > getattr(existing, _ARRIVAL_ATTR, -1):
            setattr(existing, _ARRIVAL_ATTR, arrival)
    if lane := getattr(event, "_telegram_text_lane", None):
        existing.__dict__["_telegram_text_lane"] = lane
    existing.absorb_reply_expected(event)
    existing.absorb_reply_context(event)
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
    return slot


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
