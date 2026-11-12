"""Queue-mode busy-text debounce for ``BasePlatformAdapter``.

While a session is busy and ``busy_text_mode`` is ``queue``, text from the same sender within the
debounce window is buffered and merged, then flushed into the adapter's pending slot as one turn.
Names the facade owns (``merge_pending_message_event`` and friends) are imported from
``gateway.platforms.base`` at call time, so patches on the facade apply.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from dataclasses import dataclass

from gateway.platforms.event import MessageEvent, MessageType

logger = logging.getLogger(__name__)


@dataclass
class TextDebounceState:
    event: MessageEvent
    task: asyncio.Task | None
    first_ts: float
    last_ts: float
    # Turns neither this buffer nor the pending slot could join, in arrival order (each becomes the buffer when it flushes).
    queued: list[MessageEvent] = dataclasses.field(default_factory=list)

    def cancel_timer(self, *, unless: asyncio.Task | None = None) -> None:
        """Cancel the pending flush timer (if live and not ``unless``)."""
        if self.task is not None and self.task is not unless and not self.task.done():
            self.task.cancel()



class TextDebounceMixin:
    """The busy-text debounce buffer, keyed by session."""

    def _text_debounce_store(self) -> dict[str, TextDebounceState]:
        from gateway.platforms.base import _lazy_attr
        return _lazy_attr(self, "_text_debounce", dict)

    def _is_queue_text_debounce_candidate(self, event: MessageEvent) -> bool:
        """Return True for normal text eligible for queue-mode debounce."""
        result = (
            getattr(self, "_busy_text_mode", "interrupt") == "queue"
            and event.message_type == MessageType.TEXT and not getattr(event, "internal", False)
            and not event.is_command() and bool((event.text or "").strip()))
        if result:
            logger.debug("[%s] Queue-text debounce candidate accepted: session=%s text_len=%d",
                         self.name, getattr(event, "session_key", "?"), len(event.text or ""))
        return result

    def _can_merge_text_debounce_events(self, existing: MessageEvent, event: MessageEvent) -> bool:
        """Same sender, and not replies to different messages (a merged event keeps one reply)."""
        return existing.same_burst_sender(event) and not existing.reply_context_conflicts(event)

    def _pending_takes_text(self, pending: MessageEvent, event: MessageEvent) -> bool:
        """The slot can absorb debounced text: ``merge_pending_message_event`` joins it into a TEXT
        or media slot and would REPLACE any other (a queued location)."""
        return self._can_merge_text_debounce_events(pending, event) and (
            pending.message_type == MessageType.TEXT or bool(pending.media_urls))

    def _text_debounce_delay(self, session_key: str) -> float:
        """Return bounded busy-text debounce delay for ``session_key``."""
        state = self._text_debounce_store().get(session_key)
        if state is None:
            return 0.0
        deadline = min(state.last_ts + self._busy_text_debounce_seconds,
                       state.first_ts + self._busy_text_hard_cap_seconds)
        return max(0.0, deadline - time.monotonic())

    async def _queue_text_debounce(self, session_key: str, event: MessageEvent) -> None:
        """Buffer normal queue-mode busy text and schedule a bounded flush."""
        from gateway.platforms.base import merge_pending_message_event
        store = self._text_debounce_store()
        state = store.get(session_key)
        if state is not None and not self._can_merge_text_debounce_events(state.event, event):
            # Preserve sender attribution: flush the buffer as the next turn, new sender starts
            # fresh.
            await self._flush_text_debounce_now(session_key)
            state = store.get(session_key)
            if state is not None and not self._can_merge_text_debounce_events(state.event, event):
                existing_pending = self._pending_messages.get(session_key)
                if existing_pending is not None and self._pending_takes_text(existing_pending, event):
                    merge_pending_message_event(self._pending_messages, session_key, event, merge_text=True)
                    return
                # Neither slot nor buffer can take it without a wrong quote: it waits as its own turn.
                if state.queued and self._can_merge_text_debounce_events(state.queued[-1], event):
                    state.queued[-1].absorb_debounced_text(event)
                else:
                    state.queued.append(event)
                return
        now = time.monotonic()
        if state is None:
            state = TextDebounceState(event=event, task=None, first_ts=now, last_ts=now)
            store[session_key] = state
        else:
            state.event.absorb_debounced_text(event)
            state.last_ts = now
        state.cancel_timer()
        delay = self._text_debounce_delay(session_key)
        state.task = asyncio.create_task(self._flush_text_debounce(session_key, delay))

    async def _flush_text_debounce(self, session_key: str, delay: float) -> None:
        """Timer task that flushes the debounced text buffer."""
        try:
            await asyncio.sleep(delay)
            await self._flush_text_debounce_now(session_key)
        except asyncio.CancelledError:
            return
        finally:
            current = asyncio.current_task()
            state = self._text_debounce_store().get(session_key)
            if state is not None and state.task is current:
                state.task = None

    async def _flush_text_debounce_now(self, session_key: str) -> bool:
        """Force-flush one debounced busy-text burst into the pending slot."""
        from gateway.platforms.base import merge_pending_message_event
        store = self._text_debounce_store()
        state = store.get(session_key)
        if state is None:
            return False
        state.cancel_timer(unless=asyncio.current_task())
        state.task = None
        pending = self._pending_messages.get(session_key)
        if pending is not None and not self._pending_takes_text(pending, state.event):
            return False
        store.pop(session_key, None)
        merge_pending_message_event(self._pending_messages, session_key, state.event, merge_text=True)
        if state.queued:  # the next waiting turn becomes the buffer; the drain flushes it after this one
            now = time.monotonic()
            store[session_key] = TextDebounceState(
                event=state.queued[0], task=None, first_ts=now, last_ts=now, queued=state.queued[1:])
        return True

    def _discard_text_debounce(self, session_key: str) -> None:
        """Cancel and drop pending text debounce state for control commands."""
        state = self._text_debounce_store().pop(session_key, None)
        if state is not None:
            state.cancel_timer()
        from gateway.session_ingress_burst import discard_busy_burst
        discard_busy_burst(self, session_key)
