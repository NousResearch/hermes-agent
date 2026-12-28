"""Telegram bidirectional text-and-photo pairing: one turn for a question and image sent together.

A user often sends a question and its image(s) as two separate Telegram updates within moments:

- **Text → media (#33270, #105050):** the text batch flushes after its quiet period (0.18 s for
  short text), while the photo/media is still downloading and then waits in its own 0.8 s burst or
  1.5 s album batch. Once the media passed the group gate, the handler *claims* that text batch
  before its first await; the text flush waits (bounded by ``CLAIM_MAX_WAIT_SECONDS``), and the
  media *absorbs* the text when it reaches the batcher or dispatch.
- **Media → text:** the user sends a screenshot/album first and types their question right after.
  The photo/album sits in its 0.8 s / 1.5 s buffer (or is still downloading on another lane), while
  the follow-up text's 0.18 s timer would fire first and start a turn without the image. At text
  flush time, eligible follow-up text waits for any in-flight media on the same lane and folds into
  the matching buffered photo burst or album; symmetrically, a due photo/album flush waits (bounded,
  without cancelling the text task) for any pending follow-up text on its lane so long or late text
  merges cleanly too.

Commands, clarify replies, muted messages, edited messages, cross-topic/cross-sender updates, and
unrelated replied-to media are never merged.
"""

import asyncio
import contextlib
import copy
from datetime import datetime
import functools
import itertools
import logging
import os
from typing import Any, Optional
import weakref

from gateway.chat_mute import any_mutes, event_muted
from gateway.platforms.base import coerce_plaintext_gateway_command
from gateway.platforms.event import MessageEvent, MessageType, TextBatchKey
from gateway.platforms.helpers import caption_is_command
from gateway.session_identity import replace_source
from plugins.platforms.telegram.telegram_batching import (
    MEDIA_RANK_ATTR as _MEDIA_RANK_ATTR, RESET_BARRIER_ATTR as _RESET_BARRIER_ATTR,
    RESET_GEN_ATTR as _RESET_GEN_ATTR, adopt_routing, resolve_routing)
from plugins.platforms.telegram.telegram_held_inbound import _ARRIVAL_ATTR
from plugins.platforms.telegram.telegram_media_group import CAPTION_TEXT_ATTR, caption_text, tracking_album_items

logger = logging.getLogger(__name__)

# Upper bound on how long a due flush waits for a paired download or pending follow-up text.
CLAIM_MAX_WAIT_SECONDS = 8.0

_MIN_MEDIA_RANK_ATTR = "_telegram_pairing_min_media_rank"
_RESET_BARRIER_TOKEN_ATTR = "_telegram_pairing_reset_barrier_token"
# Soft cap on retained per-session reset epochs: entries newer than the oldest active media stay
# until those downloads/batches finish so eviction never resurrects stale media.
_MAX_RESET_GENERATION_KEYS = 256
_RESET_GEN_COUNTER = itertools.count(1)


class _DMBarrier:
    """Immutable weakref-able reset-barrier token for one DM lobby scope.

    Active unbound lobby media events keep a strong reference to their token; the adapter's
    ``WeakValueDictionary`` retains the scope only while at least one event in that scope is live.
    """

    __slots__ = ("__weakref__", "epoch")

    def __init__(self, epoch: int) -> None:
        self.epoch = epoch


def _claims(adapter: Any) -> dict[int, tuple[str, MessageEvent, asyncio.Event]]:
    return adapter.__dict__.setdefault("_photo_text_claims", {})


def _inflight_media(adapter: Any) -> dict[int, tuple[MessageEvent, MessageEvent, asyncio.Event]]:
    return adapter.__dict__.setdefault("_pairing_inflight_media", {})


def _reset_generations(adapter: Any) -> dict[str, int]:
    return adapter.__dict__.setdefault("_pairing_reset_generations", {})


def _dm_barriers(adapter: Any) -> weakref.WeakValueDictionary[str, _DMBarrier]:
    return adapter.__dict__.setdefault("_pairing_dm_barriers", weakref.WeakValueDictionary())


def _dm_lobby_root_key(adapter: Any, event: MessageEvent) -> str:
    """Canonical DM root session key (without ``thread_id``) so ``None`` and General ``"1"``
    lobby items share one chat-scoped reset barrier that matches ``root`` and ``root:<tid>``."""
    source = event.source
    if source is not None and source.thread_id is not None:
        probe = copy.copy(event)
        probe.source = replace_source(source, thread_id=None)
        return adapter._event_session_key(probe)
    return adapter._event_session_key(event)


def _media_rank(event: MessageEvent) -> int:
    seq = getattr(event, _MEDIA_RANK_ATTR, None)
    if isinstance(seq, int):
        return seq
    arrival = getattr(event, _ARRIVAL_ATTR, None)
    return arrival if isinstance(arrival, int) else 0


# Shared with ``TelegramAdapter._cache_inbound_document`` so pairing and the image download path agree.
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".heic", ".heif", ".avif"})


def is_image_document(doc: Any) -> bool:
    """A document the download path caches as an image: an image filename or an ``image/*`` MIME type."""
    ext = os.path.splitext(getattr(doc, "file_name", None) or "")[1].lower()
    return ext in IMAGE_EXTENSIONS or (getattr(doc, "mime_type", None) or "").lower().startswith("image/")


def _carries_media(msg: Any) -> bool:
    """Any attachment the media handler downloads into the turn: images, and also video, voice,
    audio and documents (a forwarded clip with a comment arrives as TEXT, then the media; #105050)."""
    return any(getattr(msg, attr, None) for attr in ("photo", "document", "video", "video_note", "voice", "audio"))


def _event_lane(adapter: Any, event: MessageEvent) -> Optional[tuple[str, str, str]]:
    """Canonical pairing lane ``(session_key, thread_id, sender_id)``, or ``None`` without a known sender.

    Including ``source.thread_id`` preserves thread isolation under ``dm_threads: shared``, and
    requiring a non-empty ``event.sender_id()`` isolates users in groups (including observed groups,
    where the sender rides on ``event.user_id`` rather than ``source.user_id``) and avoids matching
    anonymous channel/admin posts or synthetic sender-less test stubs.
    """
    source = getattr(event, "source", None)
    sender = event.sender_id()
    if source is None or not sender:
        return None
    return (
        adapter._event_session_key(event),
        str(getattr(source, "thread_id", None) or ""),
        str(sender),
    )


def _has_pending_clarify(session_key: str) -> bool:
    from approval.clarify_gateway import get_pending_for_session

    return get_pending_for_session(session_key, include_choice_prompts=True) is not None


def _is_muted_pair_event(adapter: Any, event: MessageEvent) -> bool:
    if not any_mutes():
        return False
    source = getattr(event, "source", None)
    chat_id = getattr(source, "chat_id", None) if source is not None else None
    if not chat_id:
        return False
    profile = getattr(adapter, "_profile_name", None) or getattr(source, "profile_name", None)
    base = f"telegram:{chat_id}"
    key = base if not profile or profile == "default" else f"{profile}:{base}"
    return event_muted(event, key)


def _is_plaintext_gateway_command(event: MessageEvent) -> bool:
    if not getattr(event, "allow_gateway_control", True):
        return False
    probe = copy.copy(event)
    coerce_plaintext_gateway_command(probe)
    return probe.is_command()


def _is_edited_event(event: MessageEvent) -> bool:
    if getattr(event, "edit_revision", None) is None:
        return False
    raw = getattr(event, "raw_message", None)
    if raw is None:
        return True
    edit_date = getattr(raw, "edit_date", None)
    # Real PTB edited messages carry a datetime edit_date; MagicMock test stubs expose a mock attribute.
    return isinstance(edit_date, (datetime, int, float))


def _is_pairable_text(adapter: Any, event: MessageEvent) -> bool:
    """True when ``event`` is ordinary user text eligible to fold into buffered/in-flight media."""
    if (event.message_type != MessageType.TEXT or event.media_urls or not event.sender_id()
            or getattr(event, "internal", False) or _is_edited_event(event)):
        return False
    if event.is_command() or caption_is_command(event.text or "") or _is_plaintext_gateway_command(event):
        return False
    claim = getattr(event, "_photo_claim", None)
    if claim is not None and not claim.is_set():
        return False
    lane = _event_lane(adapter, event)
    if lane is None or _has_pending_clarify(lane[0]) or _is_muted_pair_event(adapter, event):
        return False
    return True


def is_media_reset_stale(adapter: Any, event: MessageEvent) -> bool:
    """True when ``event`` was admitted before a reset boundary on its resolved session."""
    admitted_epoch = getattr(event, _RESET_GEN_ATTR, None)
    if admitted_epoch is None:
        return False
    if admitted_epoch < 0:
        return True
    if getattr(event, "source", None) is not None:
        last_reset = _reset_generations(adapter).get(adapter._event_session_key(event), 0)
        if admitted_epoch < last_reset:
            return True
    return False


def _is_pairable_media(adapter: Any, event: MessageEvent) -> bool:
    """True when ``event`` is a buffered/in-flight media event eligible to receive follow-up text."""
    if ((event.message_type == MessageType.TEXT and not event.media_urls)
            or getattr(event, "internal", False) or not event.sender_id() or _is_edited_event(event)
            or is_media_reset_stale(adapter, event)):
        return False
    existing_caption = caption_text(event)
    if caption_is_command(existing_caption) or event.is_command():
        return False
    if existing_caption and getattr(event, "allow_gateway_control", True):
        probe = copy.copy(event)
        probe.message_type = MessageType.TEXT
        probe.text = existing_caption
        coerce_plaintext_gateway_command(probe)
        if probe.is_command():
            return False
    return not _is_muted_pair_event(adapter, event)


def _append_follow_up_text(existing: Optional[str], incoming: Optional[str], sender_id: Optional[str]) -> str:
    """Append follow-up text chronologically after a media caption without duplicating observed-group tags."""
    if not incoming:
        return existing or ""
    if not existing:
        return incoming
    body = incoming
    if sender_id and "\n" in existing:
        first_line = existing.split("\n", 1)[0]
        prefix = f"{first_line}\n"
        if first_line.startswith("[") and first_line.endswith(f"|{sender_id}]") and body.startswith(prefix):
            body = body[len(prefix):]
            if existing == prefix:
                return f"{existing}{body}"
    return f"{existing}\n\n{body}" if body else existing


def _merge_text_into_media(adapter: Any, media_ev: MessageEvent, text_ev: MessageEvent) -> None:
    """Merge ``text_ev`` into ``media_ev`` preserving chronological order, caption/command and reply semantics."""
    media_seq = getattr(media_ev, _ARRIVAL_ATTR, None)
    text_seq = getattr(text_ev, _ARRIVAL_ATTR, None)
    text_first = text_seq is not None and media_seq is not None and text_seq < media_seq
    if text_first:
        setattr(media_ev, _ARRIVAL_ATTR, text_seq)
        media_ev.text = with_comment(adapter, text_ev.text, media_ev.text)
        if CAPTION_TEXT_ATTR in media_ev.__dict__:
            media_ev.__dict__[CAPTION_TEXT_ATTR] = with_comment(
                adapter, text_ev.text, media_ev.__dict__[CAPTION_TEXT_ATTR])
    else:
        sender = media_ev.sender_id()
        media_ev.text = _append_follow_up_text(media_ev.text, text_ev.text, sender)
        if CAPTION_TEXT_ATTR in media_ev.__dict__:
            media_ev.__dict__[CAPTION_TEXT_ATTR] = _append_follow_up_text(
                media_ev.__dict__[CAPTION_TEXT_ATTR], text_ev.text, sender)
    media_ev.absorb_turn_input(text_ev)
    if text_ev.reply_to_message_id and not media_ev.reply_to_message_id:
        for attr in ("reply_to_message_id", "reply_to_text", "reply_to_author_id",
                     "reply_to_author_name", "reply_to_is_own_message"):
            setattr(media_ev, attr, getattr(text_ev, attr))
    else:
        media_ev.absorb_reply_context(text_ev)
    if text_ev.channel_context and not media_ev.channel_context:
        media_ev.channel_context = text_ev.channel_context


def _best_media_candidate(
    adapter: Any,
    text_ev: MessageEvent,
    *,
    exclude_msg_id: Optional[int] = None,
    materialize_routing: bool = False,
) -> tuple[Optional[str], Any, int]:
    """Arbitrate across BOTH buffered media (photo bursts + albums) and in-flight downloads on
    ``text_ev``'s resolved lane, returning ``(kind, target, rank)`` for the newest eligible arrival:

    - ``("buffered", media_event, rank)`` when a buffered burst/album is newest;
    - ``("inflight", done_event, rank)`` when an in-flight download is newest;
    - ``(None, None, -1)`` when no eligible media exists on that lane.
    """
    text_lane = _event_lane(adapter, text_ev)
    if text_lane is None:
        return (None, None, -1)
    min_rank = getattr(text_ev, _MIN_MEDIA_RANK_ATTR, 0)
    best_kind: Optional[str] = None
    best_target: Any = None
    best_rank = -1
    for pending_map in (getattr(adapter, "_pending_photo_batches", None), getattr(adapter, "_media_group_events", None)):
        if not pending_map:
            continue
        for candidate in list(pending_map.values()):
            probe = candidate
            if getattr(candidate, "_routing_unbound", False):
                probe = copy.copy(candidate)
                resolve_routing(adapter, probe, unbound_again=True)
            if _event_lane(adapter, probe) != text_lane:
                continue
            if not _is_pairable_media(adapter, probe) or probe.reply_context_conflicts(text_ev):
                continue
            rank = _media_rank(candidate)
            if rank < min_rank:
                continue
            if best_target is None or rank >= best_rank:
                best_kind, best_target, best_rank = "buffered", candidate, rank
    for msg_id, (_orig_ev, media_ev, done) in list(_inflight_media(adapter).items()):
        if msg_id == exclude_msg_id or done.is_set():
            continue
        probe = media_ev
        if getattr(media_ev, "_routing_unbound", False):
            probe = copy.copy(media_ev)
            resolve_routing(adapter, probe, unbound_again=True)
        if _event_lane(adapter, probe) != text_lane:
            continue
        if not _is_pairable_media(adapter, probe) or probe.reply_context_conflicts(text_ev):
            continue
        rank = _media_rank(media_ev)
        if rank < min_rank:
            continue
        # Prefer in-flight strictly on higher rank, or on equal rank when no buffered winner exists yet.
        if best_target is None or rank > best_rank:
            best_kind, best_target, best_rank = "inflight", done, rank
    if (materialize_routing and best_kind == "buffered"
            and isinstance(best_target, MessageEvent) and getattr(best_target, "_routing_unbound", False)):
        resolve_routing(adapter, best_target, unbound_again=True)
    return (best_kind, best_target, best_rank)


def _oldest_active_media_epoch(adapter: Any) -> Optional[int]:
    """Minimum positive admission epoch across ALL outstanding buffered/in-flight media, or None if idle."""
    oldest: Optional[int] = None
    for pending_map in (getattr(adapter, "_pending_photo_batches", None), getattr(adapter, "_media_group_events", None)):
        if pending_map:
            for ev in list(pending_map.values()):
                epoch = getattr(ev, _RESET_GEN_ATTR, None)
                if isinstance(epoch, int) and epoch > 0 and (oldest is None or epoch < oldest):
                    oldest = epoch
    for orig_ev, _media_ev, done in list((adapter.__dict__.get("_pairing_inflight_media") or {}).values()):
        if not done.is_set():
            epoch = getattr(orig_ev, _RESET_GEN_ATTR, None)
            if isinstance(epoch, int) and epoch > 0 and (oldest is None or epoch < oldest):
                oldest = epoch
    return oldest


def release_session_inflight_media(adapter: Any, session_key: str) -> None:
    """Record ``session_key``'s reset epoch, permanently invalidate in-flight pre-reset media
    (``-1`` never matches any valid epoch), and wake text waiters.

    Map eviction is watermark-safe: a recorded reset epoch is eligible for eviction ONLY when no
    outstanding media (bound or unbound) predates it (``reset_epoch <= oldest_active_epoch``),
    so eviction can never resurrect stale media.
    """
    gens = _reset_generations(adapter)
    gens.pop(session_key, None)  # move to newest reset-order position
    gens[session_key] = next(_RESET_GEN_COUNTER)
    barriers = adapter.__dict__.get("_pairing_dm_barriers")
    if barriers:
        for root in list(barriers):
            if session_key == root or session_key.startswith(f"{root}:"):
                barriers.pop(root, None)
    flights = adapter.__dict__.get("_pairing_inflight_media")
    if flights:
        for msg_id, (orig_ev, media_ev, done) in list(flights.items()):
            probe = media_ev
            if getattr(media_ev, "_routing_unbound", False):
                probe = copy.copy(media_ev)
                resolve_routing(adapter, probe, unbound_again=True)
            if adapter._event_session_key(probe) == session_key:
                setattr(orig_ev, _RESET_GEN_ATTR, -1)
                setattr(media_ev, _RESET_GEN_ATTR, -1)
                flights.pop(msg_id, None)
                done.set()
    if len(gens) > _MAX_RESET_GENERATION_KEYS:
        oldest_active = _oldest_active_media_epoch(adapter)
        for stale_key, reset_epoch in list(gens.items()):
            if len(gens) <= _MAX_RESET_GENERATION_KEYS:
                break
            if stale_key == session_key:
                continue
            if oldest_active is None or reset_epoch <= oldest_active:
                gens.pop(stale_key, None)


def claim_pending_text(adapter: Any, msg: Any, event: MessageEvent) -> None:
    """Pin the text-only batch waiting to flush in the lane the media's own ``event`` would batch under,
    and register this admitted media as in-flight so concurrent follow-up text waits for it.

    Called once the image passed the group gate (an observe-only photo never joins a turn, so it must
    not hold one) and before the handler's first await. The lane is the event's text-batch key (topic
    recovery and observed-group sender included): a photo in topic B never holds topic A's question.
    """
    sender = getattr(getattr(msg, "from_user", None), "id", None)
    if not _carries_media(msg) or sender is None:
        return
    if (note_arrival := getattr(adapter, "_note_arrival", None)) is not None:
        note_arrival(event)  # stamp arrival BEFORE download await so photo-then-text order is exact
    if getattr(event, _MEDIA_RANK_ATTR, None) is None:
        setattr(event, _MEDIA_RANK_ATTR, getattr(event, _ARRIVAL_ATTR, 0))
    admitted_epoch = next(_RESET_GEN_COUNTER)
    setattr(event, _RESET_GEN_ATTR, admitted_epoch)
    routed = copy.copy(event)
    resolve_routing(adapter, routed)
    if getattr(routed, "_routing_unbound", False):
        root = _dm_lobby_root_key(adapter, routed)
        barriers = _dm_barriers(adapter)
        token = barriers.get(root)
        if token is None:
            token = _DMBarrier(next(_RESET_GEN_COUNTER))
            barriers[root] = token
        setattr(event, _RESET_BARRIER_TOKEN_ATTR, token)
        setattr(event, _RESET_BARRIER_ATTR, token.epoch)
        setattr(routed, _RESET_BARRIER_TOKEN_ATTR, token)
        setattr(routed, _RESET_BARRIER_ATTR, token.epoch)
    _inflight_media(adapter)[id(msg)] = (event, routed, asyncio.Event())
    key = adapter._text_batch_key(copy.copy(event))  # topic recovery rewrites in place
    pending = adapter._pending_text_batches.get(key)
    if (pending is None or str(pending.sender_id()) != str(sender)  # observed groups keep the sender off the source
            or pending.message_type != MessageType.TEXT or pending.media_urls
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
    move to a topic bound later while the photo debounces.
    """
    claim = _claims(adapter).get(id(msg))
    if claim is None:
        return
    key, pending, _done = claim
    routed = copy.copy(event)
    if adapter._pending_text_batches.get(key) is not pending or adapter._text_batch_key(routed) != key:
        return  # flushed already (claim wait expired), or another lane
    adopt_routing(event, routed, adapter=adapter)
    adapter._pending_text_batches.pop(key, None)
    task = adapter._pending_text_batch_tasks.pop(key, None)
    if task is not None and not task.done():
        task.cancel()
    event.text = with_comment(adapter, pending.text, event.text)
    if CAPTION_TEXT_ATTR in event.__dict__:  # a document inlined its text: an album merge rebuilds from the caption
        event.__dict__[CAPTION_TEXT_ATTR] = with_comment(adapter, pending.text, event.__dict__[CAPTION_TEXT_ATTR])
    event.absorb_reply_expected(pending)
    if pending.reply_to_message_id and not event.reply_to_message_id:
        for attr in ("reply_to_message_id", "reply_to_text", "reply_to_author_id",
                     "reply_to_author_name", "reply_to_is_own_message"):
            setattr(event, attr, getattr(pending, attr))


def absorb_trailing_text_before_dispatch(adapter: Any, msg: Any, event: MessageEvent) -> None:
    """Fold short unclaimed follow-up text into a lone non-buffered media event right before dispatch."""
    pending_texts = getattr(adapter, "_pending_text_batches", None)
    if not pending_texts:
        return
    routed = copy.copy(event)
    resolve_routing(adapter, routed, unbound_again=True)
    if not _is_pairable_media(adapter, routed):
        return
    my_rank = _media_rank(event)
    media_seq = getattr(event, _ARRIVAL_ATTR, None)
    lane = _event_lane(adapter, routed)
    if lane is None:
        return
    split_threshold = getattr(adapter, "_SPLIT_THRESHOLD", 4000)
    for text_key, text_ev in list(pending_texts.items()):
        if _event_lane(adapter, text_ev) != lane or not _is_pairable_text(adapter, text_ev):
            continue
        if my_rank < getattr(text_ev, _MIN_MEDIA_RANK_ATTR, 0):
            continue
        text_seq = getattr(text_ev, _ARRIVAL_ATTR, None)
        if media_seq is not None and text_seq is not None and text_seq < media_seq:
            continue
        if routed.reply_context_conflicts(text_ev):
            continue
        _other_kind, other_target, other_rank = _best_media_candidate(adapter, text_ev, exclude_msg_id=id(msg))
        if other_target is not None and other_rank > my_rank:
            continue  # a newer buffered or in-flight media event owns this follow-up text
        if getattr(text_ev, "_last_chunk_len", 0) >= split_threshold:
            # This newer direct media owns the boundary, even though it cannot absorb incomplete
            # split text; prevent older buffered media from adopting the split text once we leave.
            prev_min = getattr(text_ev, _MIN_MEDIA_RANK_ATTR, 0)
            setattr(text_ev, _MIN_MEDIA_RANK_ATTR, max(prev_min, my_rank + 1))
            continue
        adopt_routing(event, routed, adapter=adapter)
        _merge_text_into_media(adapter, event, text_ev)
        pending_texts.pop(text_key, None)
        task = (getattr(adapter, "_pending_text_batch_tasks", None) or {}).pop(text_key, None)
        if task is not None and not task.done():
            task.cancel()
        logger.info("[Telegram] Paired follow-up text (%d chars) into direct media event", len(text_ev.text or ""))
        return


def tracking_media_items(handler):
    """Decorate the media handler: album tracking, and the release of its text claim/in-flight state on return."""
    @functools.wraps(handler)
    async def wrapper(adapter, update, context):
        msg = adapter._effective_update_message(update)
        try:
            return await handler(adapter, update, context)
        finally:
            if msg is not None:
                claim = _claims(adapter).pop(id(msg), None)
                if claim is not None:
                    claim[2].set()
                flight = _inflight_media(adapter).pop(id(msg), None)
                if flight is not None:
                    flight[2].set()
    return tracking_album_items(wrapper)


async def wait_text_flush(adapter: Any, key: TextBatchKey, delay: float) -> None:
    """The text batch's quiet period, then (if media claimed it or newer media is in flight) wait
    bounded, then fold follow-up text into the winning buffered photo burst or album on its lane."""
    await asyncio.sleep(delay)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + CLAIM_MAX_WAIT_SECONDS
    while True:
        pending: Optional[MessageEvent] = adapter._pending_text_batches.get(key)
        if pending is None:
            return
        remaining = deadline - loop.time()
        if remaining <= 0:
            break
        done = getattr(pending, "_photo_claim", None)
        if done is not None and not done.is_set():
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(done.wait(), remaining)
            continue
        if _is_pairable_text(adapter, pending):
            kind, target, _rank = _best_media_candidate(adapter, pending)
            if kind == "inflight" and target is not None:
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(target.wait(), remaining)
                continue
        break
    # Synchronous fold right before _flush_buffered's pop (no await between check, merge, and pop).
    owner = adapter._pending_text_batch_tasks.get(key)
    if owner is not None and owner is not asyncio.current_task():
        return
    pending = adapter._pending_text_batches.get(key)
    if pending is None or adapter._should_drop_delayed_delivery() or not _is_pairable_text(adapter, pending):
        return
    kind, target, _rank = _best_media_candidate(adapter, pending, materialize_routing=True)
    if kind != "buffered" or target is None:
        # Either no buffered media exists, or a newer in-flight download is still ahead of any
        # older buffered album after timeout: dispatch separately rather than attaching to stale media.
        return
    _merge_text_into_media(adapter, target, pending)
    adapter._pending_text_batches.pop(key, None)
    logger.info("[Telegram] Paired follow-up text (%d chars) into buffered media batch", len(pending.text or ""))


async def wait_pending_text_for_media(adapter: Any, pending_media: dict, media_tasks: dict, media_key: str) -> bool:
    """Before a due photo burst or album pops for dispatch, let any pending follow-up text on its
    lane finish accumulating (including >4096-char split chunks) and fold into it, bounded.

    Returns True when this call actually awaited a pending text task.
    """
    current_task = asyncio.current_task()
    loop = asyncio.get_running_loop()
    deadline = loop.time() + CLAIM_MAX_WAIT_SECONDS
    waited = False
    while True:
        owner = media_tasks.get(media_key)
        if owner is not None and owner is not current_task:
            return waited
        media_ev = pending_media.get(media_key)
        if media_ev is None or adapter._should_drop_delayed_delivery():
            return waited
        media_probe = media_ev
        if getattr(media_ev, "_routing_unbound", False):
            media_probe = copy.copy(media_ev)
            resolve_routing(adapter, media_probe, unbound_again=True)
        if not _is_pairable_media(adapter, media_probe):
            return waited
        pending_texts = getattr(adapter, "_pending_text_batches", None)
        if not pending_texts:
            return waited
        media_lane = _event_lane(adapter, media_probe)
        if media_lane is None:
            return waited
        matched: Optional[tuple[TextBatchKey, MessageEvent]] = None
        for text_key, text_ev in list(pending_texts.items()):
            if _event_lane(adapter, text_ev) != media_lane:
                continue
            if not _is_pairable_text(adapter, text_ev) or media_ev.reply_context_conflicts(text_ev):
                continue
            kind, best_target, _rank = _best_media_candidate(adapter, text_ev)
            if kind == "buffered" and best_target is media_ev:
                matched = (text_key, text_ev)
                break
        if matched is None:
            return waited
        text_key, text_ev = matched
        text_task = (getattr(adapter, "_pending_text_batch_tasks", None) or {}).get(text_key)
        remaining = deadline - loop.time()
        if text_task is not None and not text_task.done():
            if remaining <= 0:
                # Bounded wait elapsed while text is still accumulating (e.g. slow split chunks):
                # deliver separately and raise min media rank so older buffered media cannot hijack it.
                prev_min = getattr(text_ev, _MIN_MEDIA_RANK_ATTR, 0)
                setattr(text_ev, _MIN_MEDIA_RANK_ATTR, max(prev_min, _media_rank(media_ev) + 1))
                return waited
            # asyncio.wait (never wait_for): superseding this media task must not cancel the text task.
            waited = True
            await asyncio.wait({text_task}, timeout=remaining)
            continue
        # Text task already finished/missing (never live): fold synchronously if not awaiting split tail.
        split_threshold = getattr(adapter, "_SPLIT_THRESHOLD", 4000)
        if getattr(text_ev, "_last_chunk_len", 0) >= split_threshold:
            prev_min = getattr(text_ev, _MIN_MEDIA_RANK_ATTR, 0)
            setattr(text_ev, _MIN_MEDIA_RANK_ATTR, max(prev_min, _media_rank(media_ev) + 1))
            return waited
        owner = media_tasks.get(media_key)
        if owner is not None and owner is not current_task:
            return waited
        if pending_media.get(media_key) is not media_ev or pending_texts.get(text_key) is not text_ev:
            continue
        if getattr(media_ev, "_routing_unbound", False):
            resolve_routing(adapter, media_ev, unbound_again=True)
        _merge_text_into_media(adapter, media_ev, text_ev)
        pending_texts.pop(text_key, None)
        logger.info("[Telegram] Folded pending follow-up text (%d chars) at media flush", len(text_ev.text or ""))
        if deadline - loop.time() <= 0:
            return waited


async def wait_photo_flush(adapter: Any, batch_key: str, delay: float) -> None:
    """Photo burst quiet period, then wait (bounded) for any pending follow-up text on the same lane."""
    await asyncio.sleep(delay)
    await wait_pending_text_for_media(adapter, adapter._pending_photo_batches, adapter._pending_photo_batch_tasks, batch_key)
