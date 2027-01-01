"""Matrix inbound photo-burst and text+photo batching.

Matrix clients such as Element X send each image in a multi-photo selection as a
separate ``m.image`` event, and any accompanying question as a separate ``m.text``
event. Buffering ``MessageType.TEXT`` and ``MessageType.PHOTO`` in one per-sender
batch lane lets photo bursts and text+photo pairs reach the agent as a single turn,
while tracking in-flight photos from arrival so slow room checks or encrypted
downloads preserve arrival order and never split a question from its photo.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from dataclasses import dataclass, field
import logging
from typing import Any, Awaitable, Iterator, Optional

from gateway.platforms.event import MessageEvent, MessageType, TextBatchKey, text_batch_slot

logger = logging.getLogger(__name__)

PHOTO_BATCH_DELAY_SECONDS = 1.0


def _pad_inline_flags(event: MessageEvent) -> list[Optional[bool]]:
    """Local twin of core's private ``gateway.platforms.base_media_flags`` helper:
    plugins may only import the published plugin API."""
    flags = list(getattr(event, "media_text_inlined", []) or [])
    return flags + [None] * (len(event.media_urls or ()) - len(flags))


class InFlightPhotos:
    """Track in-flight ``m.image`` handlers from arrival until enqueued or dropped."""

    def __init__(self) -> None:
        self._inflight: dict[tuple[str, str, str], list[asyncio.Event]] = {}
        self._next_seq = 0

    def next_seq(self) -> int:
        seq = self._next_seq
        self._next_seq += 1
        return seq

    def begin(self, room_id: str, sender: str, thread_bucket: str = "") -> asyncio.Event:
        token = asyncio.Event()
        self._inflight.setdefault((room_id, sender, thread_bucket), []).append(token)
        return token

    def release(self, room_id: str, sender: str, token: asyncio.Event, thread_bucket: str = "") -> None:
        token.set()
        key = (room_id, sender, thread_bucket)
        tokens = self._inflight.get(key)
        if tokens and token in tokens:
            tokens.remove(token)
            if not tokens:
                del self._inflight[key]

    async def wait_settled(self, room_id: str, sender: str, thread_bucket: str = "") -> None:
        key = (room_id, sender, thread_bucket)
        while True:
            tokens = list(self._inflight.get(key) or ())
            if not tokens:
                return
            waits = [asyncio.ensure_future(t.wait()) for t in tokens]
            try:
                await asyncio.wait(waits)
            finally:
                for w in waits:
                    if not w.done():
                        w.cancel()

    @contextmanager
    def track(
        self,
        room_id: str,
        sender: str,
        *,
        enabled: bool,
        thread_bucket: str = "",
        seq: Optional[int] = None,
    ) -> Iterator[int]:
        assigned = self.next_seq() if seq is None else seq
        token = self.begin(room_id, sender, thread_bucket) if enabled else None
        try:
            yield assigned
        finally:
            if token is not None:
                self.release(room_id, sender, token, thread_bucket)


def inbound_batch_thread_bucket(event: Any, *, process_notices: bool = False) -> Optional[str]:
    """Return the thread bucket for a batchable inbound event (``m.image``, ``m.text``,
    or allowed ``m.notice``; never ``m.replace`` edits), else ``None``."""
    content = getattr(event, "content", None)
    if content is None:
        return None
    if isinstance(content, dict):
        source_content, msgtype = content, content.get("msgtype", "")
    else:
        source_content = content.serialize() if hasattr(content, "serialize") else {}
        msgtype = str(content.msgtype) if hasattr(content, "msgtype") else ""
    if msgtype not in ("m.image", "m.text") and not (msgtype == "m.notice" and process_notices):
        return None
    relates = source_content.get("m.relates_to")
    if isinstance(relates, dict):
        if relates.get("rel_type") == "m.replace":
            return None
        if relates.get("rel_type") == "m.thread":
            return str(relates.get("event_id") or "")
    return ""


def _real_thread_bucket(event: MessageEvent) -> str:
    raw = event.raw_message
    if not isinstance(raw, dict):
        return ""
    relates = raw.get("m.relates_to")
    if isinstance(relates, dict) and relates.get("rel_type") == "m.thread":
        return str(relates.get("event_id") or "")
    return ""


def _is_synthetic_auto_thread(event: MessageEvent) -> bool:
    source = getattr(event, "source", None)
    thread_id = getattr(source, "thread_id", None)
    if not thread_id or thread_id != event.message_id:
        return False
    return not _real_thread_bucket(event)


def _batch_key(adapter: Any, event: MessageEvent) -> str:
    if _is_synthetic_auto_thread(event):
        source = event.source
        room_id = getattr(source, "chat_id", "") or ""
        sender = getattr(event, "user_id", "") or getattr(source, "user_id", "") or ""
        profile = getattr(source, "profile", None) or ""
        return f"matrix:auto-thread:{profile}:{room_id}:from:{sender}"
    return adapter._text_batch_key(event)


def _batch_items_store(adapter: Any) -> dict[TextBatchKey, list[tuple[int, MessageEvent]]]:
    store = adapter.__dict__.get("_matrix_batch_items")
    if store is None:
        store = adapter._matrix_batch_items = {}
    return store


@dataclass
class _DispatchGate:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    waiters: int = 0


def _dispatch_locks(adapter: Any) -> dict[TextBatchKey, _DispatchGate]:
    locks = adapter.__dict__.get("_matrix_batch_dispatch_locks")
    if locks is None:
        locks = adapter._matrix_batch_dispatch_locks = {}
    return locks


def _active_dispatch_tasks(adapter: Any) -> set[asyncio.Task]:
    tasks = adapter.__dict__.get("_matrix_active_dispatch_tasks")
    if tasks is None:
        tasks = adapter._matrix_active_dispatch_tasks = set()
    return tasks


def batch_delay_for(adapter: Any, key: TextBatchKey) -> float:
    items = _batch_items_store(adapter).get(key) or ()
    if not items:
        return adapter._text_batch_delay_for(adapter._pending_text_batches.get(key))
    if not any(ev.message_type == MessageType.PHOTO for _, ev in items):
        latest = max(items, key=lambda pair: pair[0])[1]
        return adapter._text_batch_delay_for(latest)
    photo_delay = getattr(adapter, "_photo_batch_delay_seconds", PHOTO_BATCH_DELAY_SECONDS)
    latest_text = max(
        (pair for pair in items if pair[1].message_type != MessageType.PHOTO),
        key=lambda pair: pair[0],
        default=None,
    )
    text_delay = (
        adapter._text_batch_delay_for(latest_text[1])
        if latest_text is not None
        else adapter._text_batch_delay_seconds
    )
    return max(text_delay, photo_delay)


def _merge_events(adapter: Any, existing: MessageEvent, incoming: MessageEvent) -> None:
    if incoming.text:
        if existing.message_type == MessageType.PHOTO or incoming.message_type == MessageType.PHOTO:
            existing.text = adapter._merge_caption(existing.text, incoming.text)
        else:
            existing.text = f"{existing.text}\n{incoming.text}" if existing.text else incoming.text
    if incoming.media_urls:
        existing.media_text_inlined = _pad_inline_flags(existing) + _pad_inline_flags(incoming)
        existing.extend_media(incoming)
    if incoming.message_type == MessageType.PHOTO:
        existing.message_type = MessageType.PHOTO
    existing.absorb_turn_input(incoming)
    existing.absorb_reply_context(incoming)


def _partition_and_assemble(adapter: Any, items: list[tuple[int, MessageEvent]]) -> list[MessageEvent]:
    ordered = sorted(items, key=lambda pair: pair[0])
    groups: list[list[MessageEvent]] = []
    for _, incoming in ordered:
        if not groups or any(ev.reply_context_conflicts(incoming) for ev in groups[-1]):
            groups.append([incoming])
        else:
            groups[-1].append(incoming)
    result: list[MessageEvent] = []
    for group in groups:
        if not any(ev.message_type == MessageType.PHOTO for ev in group) and all(
            _is_synthetic_auto_thread(ev) for ev in group
        ):
            result.extend(group)
            continue
        merged = group[0]
        for incoming in group[1:]:
            _merge_events(adapter, merged, incoming)
        result.append(merged)
    return result


def pop_matrix_batch_events(adapter: Any, key: TextBatchKey) -> list[MessageEvent]:
    items = _batch_items_store(adapter).pop(key, [])
    popped = adapter._pending_text_batches.pop(key, None)
    if items:
        return _partition_and_assemble(adapter, items)
    return [popped] if popped is not None else []


async def _dispatch_all(adapter: Any, key: TextBatchKey, events: list[MessageEvent]) -> None:
    current_task = asyncio.current_task()
    active = _active_dispatch_tasks(adapter)
    if current_task is not None:
        active.add(current_task)
    locks = _dispatch_locks(adapter)
    gate = locks.get(key)
    if gate is None:
        gate = _DispatchGate()
        locks[key] = gate
    gate.waiters += 1
    try:
        async with gate.lock:
            for event in events:
                logger.info(
                    "[Matrix] Flushing inbound batch (%d chars, %d media)",
                    len(event.text or ""),
                    len(event.media_urls or ()),
                )
                await asyncio.shield(adapter._dispatch_text_batch(event))
    finally:
        gate.waiters -= 1
        if gate.waiters == 0 and locks.get(key) is gate:
            locks.pop(key, None)
        if current_task is not None:
            active.discard(current_task)


def _schedule_flush(adapter: Any, key: TextBatchKey) -> None:
    prior_task = adapter._pending_text_batch_tasks.get(key)
    if prior_task and not prior_task.done():
        prior_task.cancel()
    adapter._pending_text_batch_tasks[key] = asyncio.create_task(flush_matrix_batch(adapter, key))


def flush_matrix_batch_now(adapter: Any, key: TextBatchKey) -> Awaitable[None]:
    prior_task = adapter._pending_text_batch_tasks.pop(key, None)
    if prior_task and not prior_task.done():
        prior_task.cancel()
    events = pop_matrix_batch_events(adapter, key)
    return _dispatch_all(adapter, key, events) if events else asyncio.sleep(0)


async def flush_matrix_batch(adapter: Any, key: TextBatchKey) -> None:
    current_task = asyncio.current_task()
    try:
        await asyncio.sleep(batch_delay_for(adapter, key))
        owner = adapter._pending_text_batch_tasks.get(key)
        if owner is not None and owner is not current_task:
            return
        pending = adapter._pending_text_batches.get(key)
        if pending is None:
            return
        room_id = getattr(getattr(pending, "source", None), "chat_id", "") or ""
        sender = getattr(pending, "user_id", "") or getattr(getattr(pending, "source", None), "user_id", "") or ""
        if room_id and sender:
            await adapter._in_flight_photos.wait_settled(room_id, sender, _real_thread_bucket(pending))
        owner = adapter._pending_text_batch_tasks.get(key)
        if owner is not None and owner is not current_task:
            return
        events = pop_matrix_batch_events(adapter, key)
        if not events:
            return
        if adapter._pending_text_batch_tasks.get(key) is current_task:
            adapter._pending_text_batch_tasks.pop(key, None)
        await _dispatch_all(adapter, key, events)
    except asyncio.CancelledError:
        pass
    finally:
        if adapter._pending_text_batch_tasks.get(key) is current_task:
            adapter._pending_text_batch_tasks.pop(key, None)


def enqueue_matrix_event(adapter: Any, event: MessageEvent, *, seq: Optional[int] = None) -> None:
    if adapter._drop_unresolved(event):
        return
    if seq is None:
        seq = adapter._in_flight_photos.next_seq()
    event._last_chunk_len = len(event.text or "")  # ty: ignore[unresolved-attribute]
    key = text_batch_slot(adapter._pending_text_batches, _batch_key(adapter, event), event)
    store = _batch_items_store(adapter)
    existing_items = store.get(key)
    if not existing_items:
        store[key] = [(seq, event)]
        adapter._pending_text_batches[key] = event
    else:
        existing_items.append((seq, event))
    _schedule_flush(adapter, key)


async def cancel_pending_batches(adapter: Any) -> None:
    active = _active_dispatch_tasks(adapter)
    pending = list(adapter._pending_text_batch_tasks.values()) + list(active)
    for task in pending:
        if not task.done():
            task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)
    adapter._pending_text_batch_tasks.clear()
    active.clear()
    adapter._pending_text_batches.clear()
    _batch_items_store(adapter).clear()
    _dispatch_locks(adapter).clear()
