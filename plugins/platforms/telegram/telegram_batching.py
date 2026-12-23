"""Telegram inbound album and photo-burst event merging."""

from typing import Any, Optional

from gateway.platforms.event import MessageEvent
from gateway.platforms.helpers import caption_is_command
from plugins.platforms.telegram.telegram_media_group import CAPTION_TEXT_ATTR, caption_text, item_notes


def pad_inline_flags(event: MessageEvent) -> list[Optional[bool]]:
    """Represent unspecified legacy flags as None before appending media.

    Local twin of core's private ``gateway.platforms.base_media_flags`` helper: plugins may only
    import the published plugin API.
    """
    flags = list(getattr(event, "media_text_inlined", []) or [])
    return flags + [None] * (len(event.media_urls) - len(flags))


_GENERAL_TOPIC_IDS = frozenset({"", "1"})


def _is_lobby_dm(source: Any) -> bool:
    """True when ``source`` is a DM message with no explicit non-General topic (a recovery candidate)."""
    return bool(
        source is not None
        and getattr(source, "chat_type", None) == "dm"
        and getattr(source, "chat_id", None)
        and getattr(source, "user_id", None)
        and str(getattr(source, "thread_id", None) or "") in _GENERAL_TOPIC_IDS
    )


def _is_unbound_lobby(adapter: Any, event: MessageEvent, before: Optional[str]) -> bool:
    """True only for a DM lobby event that topic recovery left untouched and could still recover
    once a topic binds later — never explicit topics, groups, or bare adapters without recovery."""
    return bool(
        getattr(adapter, "_topic_recovery_fn", None) is not None
        and _is_lobby_dm(event.source)
        and event.source.thread_id == before
        and not str((event.metadata or {}).get("gateway_session_key") or "").strip()
    )


def adopt_routing(event: MessageEvent, routed: MessageEvent, *, adapter: Any = None) -> None:
    """Give ``event`` the session routing already resolved on ``routed``: its source (identity kept)
    and the topic's prompt inputs, marked so a later merge keeps it. Every site that folds a
    question's turn into another event goes through here, so the merged turn never re-derives its
    topic from the newest binding at dispatch (a question recovered into topic 10 must not move)."""
    before = event.source.thread_id if event.source is not None else None
    has_explicit_key = bool(str((event.metadata or {}).get("gateway_session_key") or "").strip())
    if has_explicit_key:
        unbound = False
    elif adapter is not None:
        unbound = _is_unbound_lobby(adapter, routed, before)
    elif getattr(routed, "_routing_pinned", False):
        unbound = bool(getattr(routed, "_routing_unbound", False))
    else:
        unbound = bool(
            _is_lobby_dm(routed.source)
            and routed.source.thread_id == before
            and not str((routed.metadata or {}).get("gateway_session_key") or "").strip()
        )
    event._routing_unbound = unbound  # type: ignore[attr-defined]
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
        unbound = _is_unbound_lobby(adapter, event, before)
    else:
        unbound = False
    event._routing_unbound = unbound  # type: ignore[attr-defined]
    event._routing_pinned = True  # type: ignore[attr-defined]


MEDIA_RANK_ATTR = "_telegram_pairing_media_seq"
RESET_GEN_ATTR = "_telegram_pairing_reset_gen"
RESET_BARRIER_ATTR = "_telegram_pairing_reset_barrier"


def _lane_route(route_key, event: MessageEvent, is_stale=None) -> str:
    base = str(route_key(event) or "")
    stale = bool(is_stale(event)) if is_stale is not None else (getattr(event, RESET_GEN_ATTR, 0) == -1)
    # Any stale pre-reset media must never merge into a live post-reset batch (in either merge order).
    if stale:
        return f"{base}|stale"
    # While unbound, items admitted on opposite sides of any reset stay segregated so delayed
    # topic binding can never produce a mixed pre/post-reset aggregate.
    if getattr(event, "_routing_unbound", False):
        barrier = getattr(event, RESET_BARRIER_ATTR, 0)
        if barrier:
            return f"{base}|rb:{barrier}"
    return base


def merge_batched_event(
    pending: dict, key: str, event: MessageEvent, *, merge_caption, route_key, reroute, is_stale=None,
) -> str:
    """Retain each attachment's inlining semantics when combining album items; return the lane used.

    Invariant: every event in one batch has the same resolved session key (``route_key``; callers
    route each event with ``resolve_routing`` first, so the key is fixed). An event whose base lane
    holds another route joins (or opens) the ``<key>|<route>`` lane, never the base one: a second
    question+photo pair, and the plain photos after it, stay in topic 20 when topic 10 opened the burst.
    A base-lane batch whose routing found no topic is routed again first (``reroute``): a burst or album
    straddling the user's first topic binding is one turn in that topic, as dispatch would route it.
    """
    route = _lane_route(route_key, event, is_stale)
    lane = f"{key}|{route}"
    if key in pending and _lane_route(route_key, pending[key], is_stale) != route:
        reroute(pending[key])
    if lane not in pending and (key not in pending or _lane_route(route_key, pending[key], is_stale) == route):
        lane = key
    key, existing = lane, pending.get(lane)
    if existing is None:
        pending[key] = event
        return key
    existing.absorb_reply_expected(event)
    # Propagate the newest constituent's immutable media arrival rank onto the aggregate so follow-up
    # text pairing always arbitrates against the latest item in a growing burst/album.
    inc_rank = getattr(event, MEDIA_RANK_ATTR, None)
    cur_rank = getattr(existing, MEDIA_RANK_ATTR, None)
    if isinstance(inc_rank, int) and (not isinstance(cur_rank, int) or inc_rank > cur_rank):
        setattr(existing, MEDIA_RANK_ATTR, inc_rank)
    # Keep the earliest constituent admission epoch defensively so a stale item can never inherit fresh status.
    inc_epoch = getattr(event, RESET_GEN_ATTR, None)
    cur_epoch = getattr(existing, RESET_GEN_ATTR, None)
    if isinstance(inc_epoch, int) and (not isinstance(cur_epoch, int) or inc_epoch < cur_epoch):
        setattr(existing, RESET_GEN_ATTR, inc_epoch)
    existing.media_text_inlined = pad_inline_flags(existing) + pad_inline_flags(event)
    existing.extend_media(event)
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
