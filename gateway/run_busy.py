"""Busy-session queueing, slot claims, slash dispatch tables and destructive-slash confirmation
for GatewayRunner (mixin bound via the MRO).

``gateway.run`` internals are imported lazily inside method bodies (import cycle), so
``patch("gateway.run.X")`` keeps intercepting them at call time.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
import asyncio
import contextlib
import contextvars
import functools
import json
import os
import time
from agent.i18n import t
from agent.session_activity import format_iteration_progress
from approval.slash_confirm import approval_input_words  # catalog plugins import it from here (scripts/ci/catalog_core_imports)
from gateway.config import Platform
from gateway.run_compression_hold import CompressionLockRead, compression_active_for_decision
from gateway.platforms.base import EphemeralReply
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource
from gateway.session_identity import receiving_bridge_home
from gateway.session_ingress_burst import send_beside_reader
from gateway.turn_setup_io import ExecutorShutdownError, run_compression_probe_io
from gateway.whatsapp_identity import canonical_whatsapp_identifier
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

if TYPE_CHECKING:  # string annotations only; never imported at runtime (cycle)
    from gateway.run import GatewayRunner
    from gateway.run_turn_runner import TurnRunner


# Log-record parity with the origin module.
logger = logging.getLogger("gateway.run")

# A local session's ``pre_command`` (gateway/session_commands.py), awaited by the mid-run dispatch once it
# accepts a command and before it acts, so a refused one fires nothing. Unset on messaging.
BUSY_ACCEPTED: contextvars.ContextVar = contextvars.ContextVar("busy_accepted", default=None)


async def _busy_accepted() -> None:
    hook = BUSY_ACCEPTED.get()
    if hook is not None:
        await hook()


def _strip_slot(text: str, slot: str) -> Optional[str]:
    """Remainder after ``slot`` when ``text`` starts with it as a WHOLE slot, else None.

    The ``:``-delimited slot layout is ``build_session_key``'s: an id that merely starts with another
    must never match, so a whole-slot comparison is what every caller here uses. A text that IS the
    slot yields ``""``."""
    if text == slot:
        return ""
    if text.startswith(slot + ":"):
        return text[len(slot) + 1:]
    return None


def _tail_has_slot(tail: str, slot: str) -> bool:
    """True when ``tail``'s FIRST slot is ``slot`` (``tail`` is ``""`` when the key ends at the
    chat id)."""
    return _strip_slot(tail, slot) is not None


def _same_chat_key_slots(
    key: str, *, prefix: str, chat_id: str, scope_id: Optional[str],
) -> Optional[tuple[str, str]]:
    """``(chat_type, tail)`` when ``key`` names the SAME chat as ``prefix`` + ``chat_id``, else None.

    ``prefix`` is the key's fixed-shape head, ``agent:<profile>:<platform>:``. Everything after it is
    matched as TEXT, because ids may themselves contain ``:`` (Matrix ``!room:example.org``).
    ``scope_id`` is Slack's workspace slot — ``build_session_key`` emits it there alone — and a key
    without it still names the same chat; a key carrying a DIFFERENT known scope is another
    workspace's chat. ``tail`` is ``""`` when the key ends at the chat id.
    """
    if not key.startswith(prefix):
        return None
    chat_type, _, rem = key[len(prefix):].partition(":")
    candidates = (f"{scope_id}:{chat_id}", chat_id) if scope_id else (chat_id,)
    for candidate in candidates:
        tail = _strip_slot(rem, candidate)
        if tail is not None:
            return chat_type, tail
    return None


class GatewayBusySessionMixin:
    """Busy-session queueing, slot claims, slash dispatch tables, destructive-slash confirmation."""

    def _queue_during_drain_enabled(self, busy_input_mode: Optional[str] = None) -> bool:
        # "queue"/"steer" mean messages survive a restart (queued for the new process); "interrupt" drops.
        mode = busy_input_mode or self._busy_input_mode
        return self._restart_requested and mode in {"queue", "steer"}

    def _overflow_queue(self, session_key: str):
        """The session's FIFO overflow list, or None when no session state exists yet."""
        state = self._peek_session_state(session_key)
        return state.conversation.queued_events if state else None

    def _enqueue_fifo(self, session_key: str, queued_event: MessageEvent, adapter: Any) -> None:
        """Append a /queue event to the FIFO chain for a session."""
        pending_slot = getattr(adapter, "_pending_messages", None) if adapter is not None else None
        if pending_slot is None:
            return
        if session_key in pending_slot:
            self._session_state(session_key).conversation.queued_events.append(queued_event)
        else:
            pending_slot[session_key] = queued_event
        queued_event._gateway_accepted = True
        queued_event._mute_exempt = True  # accepted: a later /mute never drops it on replay

    def _promote_queued_event(
        self, session_key: str, adapter: Any, pending_event: Optional[MessageEvent]
    ) -> Optional[MessageEvent]:
        """Promote the next overflow item after the slot drained.

        ``pending_event`` None → the overflow head becomes the pending event; otherwise the head is
        staged into the slot for the NEXT recursion. Returns the (possibly updated) pending_event.
        """
        overflow = self._overflow_queue(session_key)
        if not overflow:
            return pending_event
        if pending_event is None:
            return overflow.pop(0)
        if adapter is not None and hasattr(adapter, "_pending_messages"):
            adapter._pending_messages[session_key] = overflow.pop(0)
        # else: no adapter — leave the head in place so we don't silently drop it.
        return pending_event

    def _requeue_at_depth_cap(
        self, session_key: Optional[str], source: SessionSource, pending_event: Optional[MessageEvent],
        pending: Optional[str],
    ) -> None:
        """Hand the follow-up the recursion cap refused back to the adapter FIFO, at its head."""
        adapter = self._delivery_adapter_for(source)
        if not (adapter and session_key and (pending_event or pending)):
            return
        if pending_event is None:
            # An eventless follow-up (leftover /steer, interrupt text) has no slot entry of its
            # own; give it one so it survives like any queued turn.
            pending_event = self._carry_over_event(session_key, source, pending or "")
        self._requeue_event_at_front(session_key, pending_event, adapter)

    def _followup_superseded(
        self, session_key: Optional[str], run_generation: Optional[int], source: SessionSource,
        pending_event: Optional[MessageEvent], pending: Optional[str],
    ) -> bool:
        """Has a /stop, /new or newer turn taken the session since this turn dequeued its follow-up?

        Every await between the drain and the follow-up's start (first-reply delivery, media
        preparation, pins, typing) lets the session move on. A superseded turn must not start or mark
        durable the follow-up it holds; it settles it as the queue's new owner would. /stop and /new
        discard queued human input but keep internal wakes, whose producer holds a receipt and never
        retries (``_interrupt_and_clear_session``, #114456): a wake goes back to the FIFO head for
        the current owner, anything else is dropped with the stopped conversation."""
        if self._run_still_current_fn(session_key, run_generation)():  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            return False
        if pending_event is not None and pending_event.internal:
            logger.info("Handing a dequeued wake back to %s: its turn was superseded before it started",
                        session_key or "?")
            self._requeue_at_depth_cap(session_key, source, pending_event, pending)
        else:
            logger.info("Discarding a follow-up dequeued by a superseded turn for %s", session_key or "?")
        return True

    def _carry_over_event(self, session_key: str, source: SessionSource, text: str) -> MessageEvent:
        """A stand-alone event for input the running turn leaves over (a late /steer, interrupt text).

        It continues the active channel context (the pinned prompt and source) and keeps the actor
        of the turn it came from: ``turn.running_event()``'s sender, ``""`` once another member's
        input folded into that turn. Built from the source alone it would run as the turn opener.
        It is the person's literal text (``allow_gateway_control=False``): a steer of ``/help`` or
        ``1`` is never run as a command or taken as a prompt reply when the drain replays it.
        """
        prompt, pinned_source = self._pinned_channel_inputs(session_key, None, source, internal=True)
        running = self._session_state(session_key).turn.running_event()
        actor = running if getattr(running, "user_id", None) is not None else getattr(running, "source", None)
        return MessageEvent(text=text, source=pinned_source, channel_prompt=prompt, allow_gateway_control=False,
                            user_id=getattr(actor, "user_id", None), user_name=getattr(actor, "user_name", None))

    def _requeue_event_at_front(self, session_key: str, event: MessageEvent, adapter: Any) -> None:
        """Restore *event* at the FIFO head without dropping a staged next turn.

        The recursion cap can fire after the drain consumed the current head and
        ``_promote_queued_event`` staged the next item in the adapter slot. Replacing that slot
        would lose it, so move it back to the front of overflow first.
        """
        pending_slot = getattr(adapter, "_pending_messages", None) if adapter is not None else None
        if pending_slot is None:
            return
        staged = pending_slot.get(session_key)
        if staged is not None:
            self._session_state(session_key).conversation.queued_events.insert(0, staged)
        pending_slot[session_key] = event
    def _take_wake_admitted_before_drain(self, session_key: str, adapter: Any) -> Optional[MessageEvent]:
        """Pop the first wake admitted before the drain began from the pending slot, else from the
        overflow FIFO, keeping the slot filled while overflow remains; every other event stays
        queued. Its producer holds a receipt and will not retry it, so a follow-up ahead of it that
        the drain rejects must not strand it."""
        slot = getattr(adapter, "_pending_messages", None)
        if slot and getattr(slot.get(session_key), "_admitted_before_drain", False) is True:
            return self._promote_queued_event(session_key, adapter, slot.pop(session_key))
        overflow = self._overflow_queue(session_key) or []
        for index, event in enumerate(overflow):
            if event._admitted_before_drain is True:
                return overflow.pop(index)
        return None

    def _defer_past_failed_settlement(
        self, result: Any, adapter: Any, source: SessionSource, session_key: str,
        pending_event: Optional[MessageEvent],
    ) -> bool:
        """Leave the post-turn drain until the failed turn is settled when settlement rewrites what the
        next turn sees: the compression-exhausted reset (a fresh session) and the content-policy
        rewind (the refused turn leaves the model context and the agent is evicted). A follow-up run
        recursively here would start before either, on the history that is about to be dropped."""
        if not (result.get("compression_exhausted") or result.get("failure_reason") == "content_policy_blocked"):
            return False
        return self._defer_past_exhaustion_reset(result, adapter, source, session_key, pending_event)

    def _defer_past_exhaustion_reset(
        self, result: Any, adapter: Any, source: SessionSource, session_key: str,
        pending_event: Optional[MessageEvent],
    ) -> bool:
        """Leave the post-turn drain to the fresh session after a compression-exhausted turn; True
        when there was a follow-up to defer.

        The outer handler owns the reset: the exact queued event goes back in the head slot so the
        adapter's post-handler drain starts it on the fresh session (never promoted or prepared on the
        exhausted one). An accepted leftover /steer was already taken out of the agent's buffer, so it
        keeps its usual place ahead of that event, or waits alone in the slot, instead of running on
        the exhausted session or vanishing.
        """
        self._collect_unread_steer(result, session_key)
        leftover_steer = (result.get("pending_steer") or "").strip()
        if pending_event is None and not leftover_steer:
            return False
        if pending_event is None and not self._adapter_drains_after_turn(session_key):
            # Nothing drains a slot after this authority-run row: the steer goes back on the turn's
            # receipt (``_return_steer_on_receipt``) instead of running ahead of settlement.
            self._return_steer_on_receipt(session_key, leftover_steer)
            return True
        if leftover_steer:
            if pending_event is not None:
                self._session_state(session_key).conversation.queued_events.insert(0, pending_event)
            pending_event = self._carry_over_event(session_key, source, leftover_steer)
        adapter._pending_messages[session_key] = pending_event
        logger.info("Deferring queued follow-up for session %s until after its compression-exhausted reset", session_key)
        return True

    def _adapter_drains_after_turn(self, session_key: str) -> bool:
        """Whether the adapter's post-handler drain runs after this turn: always outside an authority
        admission; inside one only when an adapter task awaits it (``_adapter_drains_after``)."""
        from gateway.session_ingress import executing_admission
        if not executing_admission.get():
            return True
        return getattr(self._session_state(session_key).turn.event, "_adapter_drains_after", False) is True  # ty: ignore[missing-attribute]  # GatewayRunner mixin

    def _take_steer_before_eviction(self, session_key: str, source: Any, event: Any = None) -> Optional[str]:
        """Take the ticketless steer still buffered on the session's cached agent before a failed
        turn's settlement evicts it (content-policy rewind, compression-exhausted reset), so it can
        run as the next turn instead of being dropped with the agent. Ticketed transfers stay on the
        agent for their owner's settlement (``_drain_leftover_steer``).

        An authority-run row no adapter drain follows (a relay or restart-recovered row, a local
        viewer's or API turn) has no slot to queue into: the steer is handed back visibly instead, as
        ``pending_steer`` on the admission's captured result, the receipt field its submitter already
        reads (a classic CLI runs it as its next turn), and None is returned. With neither a drain
        nor a captured result the buffer is left alone.
        """
        from gateway.session_ingress import executing_admission
        from gateway.session_results import execution_result
        adapter = self._delivery_adapter_for(source) if source is not None else None  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        drains = isinstance(getattr(adapter, "_pending_messages", None), dict) and (
            not executing_admission.get() or getattr(event, "_adapter_drains_after", False))
        captured = execution_result.get() if executing_admission.get() else None
        result = captured.get("result") if isinstance(captured, dict) else None
        if not drains and not isinstance(result, dict):
            return None
        from gateway.run_agent_cache import _first_agent
        lock = getattr(self, "_agent_cache_lock", None) or contextlib.nullcontext()
        with lock:
            agent = _first_agent((getattr(self, "_agent_cache", None) or {}).get(session_key))
        drain = getattr(agent, "_drain_leftover_steer", None) or getattr(agent, "_drain_pending_steer", None)
        text = drain() if callable(drain) else None
        text = (text.strip() or None) if isinstance(text, str) else None
        if text and not drains:
            self._return_steer_on_receipt(session_key, text, newly_drained=True)
            return None
        return text

    def _return_steer_on_receipt(self, session_key: str, text: str, *, newly_drained: bool = False) -> None:
        """Hand *text* back as ``pending_steer`` on the executing admission's captured result (the
        receipt its submitter reads), once. Copying the turn result's own ``pending_steer`` is
        idempotent: text the receipt already carries is not added again. Text ``newly_drained`` from the
        agent's buffer is a separate submission and is always added, even when it repeats a line."""
        from gateway.session_results import execution_result
        captured = execution_result.get()
        result = captured.get("result") if isinstance(captured, dict) else None
        if not isinstance(result, dict):
            return
        prior = str(result.get("pending_steer") or "").strip()
        if not newly_drained and f"\n{text}\n" in f"\n{prior}\n":
            return
        result["pending_steer"] = f"{prior}\n{text}" if prior else text
        logger.info("Returned a /steer of session %s on its turn result", session_key)

    def _queue_steer_after_eviction(self, session_key: str, source: SessionSource, steer: Optional[str]) -> None:
        """Queue a steer ``_take_steer_before_eviction`` took as the session's next turn, at the FIFO
        head, once the failed turn is settled (rewound or reset)."""
        if steer:
            adapter = self._delivery_adapter_for(source)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            self._requeue_event_at_front(session_key, self._carry_over_event(session_key, source, steer), adapter)
            logger.info("Queued a /steer left on the evicted agent of session %s as its next turn", session_key)

    def _discard_pending_command(
        self, result: Any, pending_event: Optional[MessageEvent], pending: Optional[str],
    ) -> tuple[Optional[MessageEvent], Optional[str]]:
        """Safety net: a pending slash command is never passed to the agent as user input. A leftover
        /steer and a literal event (``allow_gateway_control=False``) are the person's text, never a
        command, so they pass whatever they start with."""
        if not (pending and pending.strip().startswith("/")):
            return pending_event, pending
        if pending_event is not None and not pending_event.allow_gateway_control:
            return pending_event, pending
        leftover_steer = (result.get("pending_steer") or "").strip() if result else ""
        if pending_event is None and leftover_steer and pending == leftover_steer:
            return pending_event, pending
        _pending_cmd_word = pending.strip().split(None, 1)[0][1:].lower()
        if _pending_cmd_word:
            with contextlib.suppress(Exception):
                from hermes_cli.commands import resolve_command as _rc_pending
                if _rc_pending(_pending_cmd_word):
                    logger.info(
                        "Discarding command '/%s' from pending queue — "
                        "commands must not be passed as agent input", _pending_cmd_word,
                    )
                    return None, None
        return pending_event, pending

    def _turn_takes_steer(self, session_key: Optional[str], running_agent: Any) -> bool:
        """Whether the turn running ``running_agent`` can still read a steer.

        The agent reads its steer buffer for the last time in the turn finalizer, yet it stays in
        the session slot until the stream is flushed and the slot released. Text steered in that
        window is acknowledged and read by nobody (#66704): once the turn's result is in, the
        caller queues the message as the next turn instead.
        """
        if not hasattr(running_agent, "steer"):
            return False
        state = self._peek_session_state(session_key) if session_key else None
        ctx = state.turn.ctx if state is not None and state.turn.agent is running_agent else None
        return ctx is None or ctx.result_holder[0] is None

    def _collect_unread_steer(self, result: Any, session_key: Optional[str]) -> None:
        """Move a steer accepted after the finalizer's last drain into ``result["pending_steer"]``.

        ``_turn_takes_steer`` closes only once the result is in, so text steered between that
        drain and the result still sits in the agent's buffer; behind the leftover the finalizer
        handed back, it takes the same way into the post-turn drain.
        """
        state = self._peek_session_state(session_key) if result and session_key else None
        ctx = state.turn.ctx if state is not None else None
        if ctx is None or ctx.result_holder[0] is not result:
            return
        drain = getattr(ctx.agent_holder[0], "_drain_leftover_steer", None)
        late = drain() if callable(drain) else None
        if isinstance(late, str) and late.strip():
            result["pending_steer"] = "\n".join(filter(None, [(result.get("pending_steer") or "").strip(), late]))

    def _merge_leftover_steer(
        self, result: Any, adapter: Any, source: SessionSource, session_key: Optional[str],
        pending_event: Optional[MessageEvent], pending: Optional[str],
    ) -> tuple[Optional[MessageEvent], Optional[str]]:
        """Fold a leftover /steer (arrived after the last tool batch) into the post-turn drain:
        the next user turn when nothing else is pending, otherwise ahead of / behind it in the FIFO."""
        self._collect_unread_steer(result, session_key)
        leftover_steer = (result.get("pending_steer") or "").strip() if result else None
        if leftover_steer:
            if not pending and not pending_event:
                pending = leftover_steer
                logger.debug("Delivering leftover /steer as next turn: '%s...'", pending[:40])
            elif pending_event and adapter and session_key:
                # User steered during the turn, but a background event or queued message arrived.
                # Deliver the user's steer first and restore the pending event to the head of the queue.
                overflow = self._overflow_queue(session_key)
                if hasattr(adapter, "_pending_messages") and isinstance(adapter._pending_messages, dict):
                    promoted = adapter._pending_messages.get(session_key)
                    if promoted is not None:
                        if overflow is not None:
                            overflow.insert(0, promoted)
                        else:
                            self._session_state(session_key).conversation.queued_events.insert(0, promoted)
                    adapter._pending_messages[session_key] = pending_event
                else:
                    if overflow is not None:
                        overflow.insert(0, pending_event)
                    else:
                        self._session_state(session_key).conversation.queued_events.insert(0, pending_event)
                pending_event = None
                pending = leftover_steer
                logger.debug(
                    "Delivering leftover /steer before queued event for session %s: '%s...'",
                    session_key, pending[:40],
                )
            elif pending and not pending_event:
                if session_key:
                    self._enqueue_fifo(session_key, self._carry_over_event(session_key, source, leftover_steer), adapter)
                logger.debug(
                    "Enqueued leftover /steer behind pending message for session %s: '%s...'",
                    session_key or "?", leftover_steer[:40],
                )
        return pending_event, pending

    @contextlib.contextmanager
    def _follow_up_turn_event(
        self, next_source: SessionSource, session_key: Optional[str], source: SessionSource,
        pending_event: Optional[MessageEvent], pending: str,
    ) -> Iterator[tuple[Any, MessageEvent]]:
        """``(intake adapter, event)`` of a drained follow-up turn: its own event, or, with none (a late
        /steer, interrupt text), a carry-over event for its text (``_carry_over_event``). The adapter
        class may claim either (``claim_follow_up_event``, a context manager), also one promoted straight
        from the queue overflow that its own dequeue never saw. Inside the block what preparing the
        follow-up's text sends is that turn's; after it, a chain that ends there (the follow-up refused)
        is the opener's again, and the processing hooks see the claimed event, so per-turn adapter state
        (Slack's slash reply lane) is not the opener's."""
        adapter = self._intake_adapter_for(next_source)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        event = pending_event if pending_event is not None else self._carry_over_event(
            session_key, source, pending)  # ty: ignore[invalid-argument-type]  # a None key is a plain dict key
        claim = getattr(type(adapter), "claim_follow_up_event", None)
        with claim(adapter, event) if callable(claim) else contextlib.nullcontext(event) as claimed:
            yield adapter, claimed

    def _follow_up_turn_scope(
        self, session_key: Optional[str], source: SessionSource, pending_event: Optional[MessageEvent], pending: str,
        *, private: Optional[bool] = None,
    ) -> Any:
        """The binding a drained follow-up turn runs under (``_run_agent_queued_followup``): its own
        event, or, with none (a late /steer, interrupt text), a carry-over event for its text
        (``_carry_over_event``): the turn's actor, and no producer, since it is the person's input.
        The event carries *private* when given: the verdict restart recovery took for this turn, so
        the shutdown check reading the running event agrees with the marker and the ledgered final."""
        from gateway.session_context import scoped_turn_actor
        event = pending_event if pending_event is not None else self._carry_over_event(session_key, source, pending)
        if private is not None:
            event._reply_private = private
        return scoped_turn_actor(event, self._session_state(session_key).turn)

    async def _rotate_durable_active_turn(
            self, session_key: Optional[str], private: bool, source: SessionSource,
            follow_up: MessageEvent, pending: Optional[str]) -> bool:
        """The durable active-turn marker judges the turn about to run in-band (*private*, the verdict
        on its resolved event *follow_up*, ``_follow_up_turn_event``), not the opener: a private
        follow-up drops it. A normal one never sets it: after a private turn the transcript's
        unanswered tail is that turn's input until the follow-up's own is stored, and a resume
        would answer it in the channel. The token stays on the opener, whose cleanup clears it.
        From here on the shutdown resume mark takes the same verdict (``_restart_resume_skipped``):
        the follow-up carries it, and the opener and the turn running now (a drained follow-up: the
        event shutdown reads) carry it for the gap until the follow-up runs, set before any await.
        A refused hand-off leaves their verdicts as they were: the public turn still runs.

        False when the follow-up must not run in-band now: it is private and the opener's marker
        may still stand (``_private_turn_may_start``), or a shutdown already under way may have
        marked the session for resume while the public opener ran. It goes back to the queue head,
        like one the recursion cap refuses; a fresh turn passes the same check again."""
        state = self._peek_session_state(session_key) if session_key else None  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        opener = state.turn.event if state is not None else None
        running = state.turn.running_event() if state is not None else None  # what shutdown reads: a drained follow-up's event
        running_skipped = running is not None and self._turn_resume_skipped(running)
        held = [(event, getattr(event, "_no_restart_resume", False)) for event in (opener, running) if event is not None]
        if not (opener is not None and private and self._draining and not running_skipped):  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            for event in (opener, running, follow_up):
                if event is not None:
                    event._no_restart_resume = private or running_skipped
            if opener is None or not private or await self._private_turn_may_start(session_key, opener):  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                return True
            for event, verdict in held:
                event._no_restart_resume = verdict
        logger.info("Holding back a private-reply follow-up for session %s: a restart could resume its opener", session_key)
        self._requeue_at_depth_cap(session_key, source, follow_up, pending)
        return False

    async def _private_turn_may_start(self, session_key: Optional[str], owner: Any = None) -> bool:
        """A private-reply turn starts only once no durable active-turn marker stands for its session:
        an unclean restart would resume the session and answer that turn's input in the channel.
        The marker is *owner*'s (an in-band opener's) when it holds one, else the one stored for the
        session (the turn holds the session lease, so it is a stale one whose own clear failed); it is
        cleared here. False when the store raised on every clear attempt and the marker still stands: the
        owner keeps its token for its own cleanup. A clear the store answers False (a newer turn
        owns the marker, or the entry is gone) does not hold the turn."""
        if not getattr(owner, "_gateway_active_turn_token", None):
            entry = self.session_store.lookup_by_session_key(session_key)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            owner = SimpleNamespace(_gateway_active_turn_session_key=session_key,
                                    _gateway_active_turn_token=getattr(entry, "active_turn_token", None))
        held = (getattr(owner, "_gateway_active_turn_session_key", None),
                getattr(owner, "_gateway_active_turn_token", None))
        if not held[1] or await self._clear_durable_active_turn(owner) or not self._turn_marker_stored(*held):  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            return True
        owner._gateway_active_turn_session_key, owner._gateway_active_turn_token = held
        return False

    def _turn_resume_skipped(self, event: Any) -> bool:
        """Restart recovery skips *event*'s turn: its reply is private, or the in-band hand-off
        judged it so (``_rotate_durable_active_turn``)."""
        return getattr(event, "_no_restart_resume", False) is True or self._reply_is_private(event)  # ty: ignore[missing-attribute]  # GatewayRunner mixin

    def _restart_resume_skipped(self, session_key: str) -> bool:
        """The shutdown resume mark skips *session_key* when its running turn is skipped."""
        state = self._peek_session_state(session_key)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        return state is not None and self._turn_resume_skipped(state.turn.running_event())

    def _turn_marker_stored(self, session_key: Optional[str], token: Optional[str]) -> bool:
        """The store's entry still names *token* as its active turn (a clear that raised published
        nothing; one it refused names another turn or none)."""
        entry = self.session_store.lookup_by_session_key(session_key)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        return entry is not None and entry.active_turn_token == token

    def _queue_depth(self, session_key: str, *, adapter: Any = None) -> int:
        """Total pending /queue items for a session — slot + overflow."""
        depth = len(self._overflow_queue(session_key) or ())
        if adapter is not None and session_key in getattr(adapter, "_pending_messages", {}):
            depth += 1
        return depth

    def _rescue_orphaned_overflow(self, session_key: str, adapter: Any) -> Optional[MessageEvent]:
        """Pop the oldest orphaned FIFO overflow event for an idle session (None if nothing to rescue).

        ``queued_events`` drains only at the post-turn promotion site; a busy window ending without
        it (early exit, exception/interrupt/generation-bump) orphans the overflow. On a NEW event for
        a NON-busy session the oldest orphan runs as THIS turn, the next is staged into the slot so
        arrival order holds, and the caller enqueues the incoming event behind it. The returned
        event is REMOVED from both stores, else the post-turn dequeue would run it twice.

        See #28503.
        """
        try:
            overflow = self._overflow_queue(session_key)
            if not overflow:
                return None
            pending_slot = getattr(adapter, "_pending_messages", None)
            if not isinstance(pending_slot, dict) or pending_slot.get(session_key):
                return None  # slot occupied (busy) or no slot storage — promotion owns this
            head = overflow.pop(0)
            # Keep the slot occupied so the drain promotes in order and a mid-chain arrival routes
            # to overflow instead of jumping the queue (same invariant as _promote_queued_event).
            if overflow:
                pending_slot[session_key] = overflow.pop(0)
            logger.warning(
                "Rescued orphaned FIFO overflow event for idle session "
                "%s — it was queued during a busy window but the post-turn "
                "drain never promoted it (#99882)", session_key,
            )
            if overflow:
                logger.warning(
                    "%d overflow event(s) still queued for session %s after "
                    "rescue staging (will drain via normal promotion)", len(overflow), session_key,
                )
            return head
        except Exception:
            logger.debug("FIFO overflow rescue failed for %s", session_key, exc_info=True)
            return None

    @staticmethod
    def _is_goal_continuation_event(event_or_text: Any) -> bool:
        """True for synthetic /goal continuation turns (so pause/clear can spare real /queue items)."""
        if getattr(event_or_text, "_goal_round", None):
            return True
        text = getattr(event_or_text, "text", event_or_text) or ""
        return str(text).startswith("[Continuing toward your standing goal]\nGoal:")

    def _clear_goal_pending_continuations(self, session_key: str, adapter: Any) -> int:
        """Remove queued synthetic /goal continuations for one session; real /queue items are kept."""
        removed = 0
        pending_slot = getattr(adapter, "_pending_messages", None) if adapter is not None else None
        if isinstance(pending_slot, dict):
            pending_event = pending_slot.get(session_key)
            if self._is_goal_continuation_event(pending_event):
                pending_slot.pop(session_key, None)
                removed += 1

        overflow = self._overflow_queue(session_key)
        if overflow:
            kept = [e for e in overflow if not self._is_goal_continuation_event(e)]
            removed += len(overflow) - len(kept)
            self._peek_session_state(session_key).conversation.queued_events = kept
        return removed

    def _goal_still_active_for_session(self, session_id: str, round_key: str | None = None) -> bool:
        """Best-effort fresh DB check before running a queued continuation: not while a delegation
        of the session is live (its completion wakes the parent, whose judgment queues the next)."""
        if not session_id:
            return False
        try:
            from hermes_cli.goals import GoalManager, count_active_delegations
            from gateway.run_goals import goal_round_key
            mgr = GoalManager(session_id=session_id)
            return (mgr.is_active() and (not round_key or goal_round_key(mgr.state) == round_key)
                    and not mgr.is_waiting() and not count_active_delegations(session_id))
        except Exception as exc:
            logger.debug("goal continuation: active-state recheck failed: %s", exc)
            return False

    def _get_max_concurrent_sessions(self) -> Optional[int]:
        """Return the configured active chat session cap, if enabled."""
        try:
            from hermes_cli.active_sessions import resolve_max_concurrent_sessions
            return resolve_max_concurrent_sessions(getattr(self, "config", None))
        except Exception:
            return None

    def _active_session_limit_message(self, session_key: str) -> Optional[str]:
        """Return a user-facing rejection when starting a new session exceeds the cap."""
        max_sessions = self._get_max_concurrent_sessions()
        if max_sessions is None or self._is_session_running(session_key):
            return None
        active_count = self._running_agent_count()
        if active_count < max_sessions:
            return None
        from hermes_cli.active_sessions import active_session_limit_message
        return active_session_limit_message(active_count, max_sessions)

    def _claim_active_session_slot(
        self, session_key: str, source: SessionSource
    ) -> tuple[Any, Optional[str]]:
        """Claim a cross-process active-session slot for a new gateway turn."""
        if self._is_session_running(session_key):
            return None, None
        limit_message = self._active_session_limit_message(session_key)
        if limit_message is not None:
            return None, limit_message
        try:
            from hermes_cli.active_sessions import try_acquire_active_session
            platform = source.platform.value if source and source.platform else "gateway"
            return try_acquire_active_session(
                session_id=session_key,
                surface=f"gateway:{platform}",
                config=getattr(self, "config", None),
                metadata={
                    "platform": platform,
                    "chat_id": getattr(source, "chat_id", "") or "",
                    "user_id": getattr(source, "user_id", "") or "",
                    # Writer identity: a leaked lease from this process is re-acquired by the next
                    # turn rather than fencing it out forever (pruning only reclaims dead PROCESSES).
                    # Writer identity for re-entrancy (#94595): if this process leaks a lease for this
                    # session (exception path skipped release), the next turn re-acquires its own entry
                    # instead of being fenced out of it forever — pruning only reclaims entries whose
                    # PROCESS died.
                    "live_session_id": str(session_key),
                },
            )
        except Exception as exc:
            logger.warning("Failed to claim active session slot: %s", exc)
            return None, None

    @staticmethod
    def _agent_has_active_subagents(running_agent: Any) -> bool:
        """True when *running_agent* is driving subagents (callers demote interrupt → queue;
        ``interrupt()`` would cascade through ``_active_children``). Fail-safe False on any error."""
        from gateway.run import _AGENT_PENDING_SENTINEL
        if running_agent is None or running_agent is _AGENT_PENDING_SENTINEL:
            return False
        children = getattr(running_agent, "_active_children", None)
        # Real collections only — a ``MagicMock()._active_children`` auto-attr must not demote.
        if not isinstance(children, (list, tuple, set)) or not children:
            return False
        lock = getattr(running_agent, "_active_children_lock", None)
        try:
            with lock if lock is not None else contextlib.nullcontext():
                return bool(children)
        except Exception:
            return False

    @staticmethod
    def _steer_active_subagents(running_agent: Any, text: str) -> int:
        """Queue *text* into every live child of *running_agent*; returns how many accepted it.

        A parent blocked inside ``delegate_task`` only drains its own steer queue after the tool
        returns, i.e. after the child finishes — so a steer aimed at a looping child would sit
        unread for the whole delegation (#112095, Telegram). Children are the parent's own
        ``_active_children`` (identity-scoped, same snapshot ``interrupt()`` fans out to)."""
        children = getattr(running_agent, "_active_children", None)
        if not isinstance(children, (list, tuple, set)) or not children:
            return 0
        lock = getattr(running_agent, "_active_children_lock", None)
        try:
            with lock if lock is not None else contextlib.nullcontext():
                snapshot = list(children)
        except Exception:
            return 0
        accepted = 0
        for child in snapshot:
            steer = getattr(child, "steer", None)
            if not callable(steer):
                continue
            try:
                accepted += bool(steer(text))
            except Exception as exc:
                logger.warning("Steer into subagent %r failed: %s", getattr(child, "_subagent_id", child), exc)
        return accepted

    def _steer_running_agent(self, running_agent: Any, text: str) -> bool:
        """``running_agent.steer(text)`` plus fan-out to its active subagents (see
        :meth:`_steer_active_subagents`); True when the parent or any child queued it."""
        accepted = bool(running_agent.steer(text))
        return bool(self._steer_active_subagents(running_agent, text)) or accepted

    async def _session_has_compression_in_flight(self, session_key: str) -> bool:
        """True when a compression lock is held for this session's id (callers demote interrupt →
        queue, else a follow-up against the pre-rotation parent orphans compression siblings)."""
        return (await self._read_stored_compression_lock(session_key)).active

    async def _read_compression_lock(self, session_key: str) -> CompressionLockRead:
        """This session's compression lock: held or not, and by which attempt when readable.
        Both blocking reads run on the bounded compression-probe pool so a large state.db never
        freezes the loop, and a read abandoned by a decision timeout never holds a turn-setup worker.
        Shutdown fencing propagates; only a failed read is treated as an active lock.

        The boolean wrapper calls storage directly so overrides can delegate to super().
        A replaced ``_session_has_compression_in_flight`` (override, test double) owns the held/clear
        verdict; it names no holder, so a hold behind it waits the full per-turn budget."""
        probe = self._session_has_compression_in_flight
        if getattr(probe, "__func__", None) is not GatewayBusySessionMixin._session_has_compression_in_flight:
            return CompressionLockRead(bool(await probe(session_key)))
        return await self._read_stored_compression_lock(session_key)

    async def _read_stored_compression_lock(self, session_key: str) -> CompressionLockRead:
        clear = CompressionLockRead(False)
        session_store = getattr(self, "session_store", None)
        if not session_key or session_store is None:
            return clear
        def _assume_active(what: str, ident, exc: Exception) -> CompressionLockRead:
            logger.warning(
                "Compression in-flight check failed while reading %s %s; treating compression as "
                "active to avoid interrupting a possible parent-session rotation", what, ident, exc_info=exc,
            )
            return CompressionLockRead(True)

        try:
            session_id = await run_compression_probe_io(
                self, self._lookup_session_id_under_store_lock, session_store, session_key
            )
        except ExecutorShutdownError:
            raise
        except (AttributeError, TypeError):
            return clear
        except Exception as exc:  # health: allow BLE001 -- fail-safe boundary: any read error means assume compression active; _assume_active logs the traceback
            return _assume_active("session", session_key, exc)
        store = getattr(self, "persistence", None)
        if not session_id or store is None:
            return clear
        try:
            holder = await run_compression_probe_io(
                self, store.coordination.get_compression_lock_holder, session_id=str(session_id)
            )
            # Production returns Optional[str]. Reject non-strings so a MagicMock auto-attr (or any
            # unexpected truthy) cannot look like a held lock and skip hygiene.
            # See #96953.
            if not (isinstance(holder, str) and holder):
                return clear
            return CompressionLockRead(True, holder)
        except ExecutorShutdownError:
            raise
        except (AttributeError, TypeError):
            return clear
        except Exception as exc:  # health: allow BLE001 -- fail-safe boundary: any read error means assume compression active; _assume_active logs the traceback
            return _assume_active("lock holder for session", session_id, exc)

    @staticmethod
    def _lookup_session_id_under_store_lock(session_store, session_key: str):
        """Sync helper run in the thread pool: read session_id under the store lock."""

        ensure = getattr(session_store, "_ensure_loaded", None)
        if ensure is not None:
            ensure()
        with session_store._lock:
            if ensure is None:
                session_store._ensure_loaded_locked()
            entry = session_store._entries.get(session_key)
        return getattr(entry, "session_id", None) if entry is not None else None

    # Metadata that must match for two pending events to merge into one slot.
    _SECURITY_METADATA_KEYS = (
        "hermes_plugin_id", "hermes_plugin_injection", "gateway_session_key",
        "gateway_session_id", "gateway_session_strict", "gateway_proven_session_id",
        "notification_category",
    )

    def _queue_or_replace_pending_event(self, session_key: str, event: MessageEvent) -> None:
        from gateway.platforms.base import merge_pending_message_event
        adapter = self._delivery_adapter_for(event.source)
        if not adapter:
            return
        # FIFO so each follow-up gets its own turn in arrival order (the single pending slot used to
        # be silently OVERWRITTEN). Photo bursts still merge into the head slot (album semantics).
        pending_slot = getattr(adapter, "_pending_messages", None)
        # #28503 — Previously this called ``merge_pending_message_event`` with the default
        # ``merge_text=False``, which silently OVERWROTE the single pending slot when consecutive text
        # messages arrived in ``busy_input_mode: queue``.
        existing = pending_slot.get(session_key) if isinstance(pending_slot, dict) else None
        same_security_context = existing is not None and (
            getattr(existing, "internal", False) == getattr(event, "internal", False)
            and getattr(existing, "inherit_channel_pin", False) == getattr(event, "inherit_channel_pin", False)
            and getattr(existing, "allow_gateway_control", True)
            == getattr(event, "allow_gateway_control", True)
            and all(
                (getattr(existing, "metadata", None) or {}).get(key)
                == (getattr(event, "metadata", None) or {}).get(key)
                for key in self._SECURITY_METADATA_KEYS
            )
        )
        # Only a photo burst (PHOTO on either side, the other side TEXT or PHOTO) merges into the
        # head slot. Every other media follow-up — voice, audio, video, document — is an
        # independent message and takes its own FIFO turn like text does; merging on *any*
        # ``media_urls`` collapsed three voice notes into one turn (#114363). Telegram albums
        # (``media_group_id``, photos and videos) are already coalesced by the adapter upstream.
        merge_types = {
            getattr(existing, "message_type", None),
            getattr(event, "message_type", None),
        }
        if (
            same_security_context
            and not existing.reply_context_conflicts(event)  # one merged event keeps one reply
            and MessageType.PHOTO in merge_types
            and merge_types <= {MessageType.TEXT, MessageType.PHOTO}
        ):
            merge_pending_message_event(
                adapter._pending_messages, session_key, event,
                merge_text=event.message_type == MessageType.TEXT,
            )
            event._gateway_accepted = True
            return

        if self._queue_depth(session_key, adapter=adapter) >= self._BUSY_QUEUE_MAX_PENDING:
            logger.warning(
                "Dropping busy-mode follow-up for session %s — pending queue at cap (%d).",
                session_key, self._BUSY_QUEUE_MAX_PENDING,
            )
            return

        self._enqueue_fifo(session_key, event, adapter)

    async def _prepare_busy_steer_text(self, event: MessageEvent) -> str:
        """Steerable text for a busy follow-up, transcribing voice-message media first.

        Steer bypasses the inbound STT queue, so a media-only voice follow-up would otherwise
        silently degrade to queue mode. Uses the single out-of-band STT choke point, so STT runs at
        most once per message; on failure the caption (if any) is kept.
        """
        text = (event.text or "").strip()
        if not self._pending_event_audio_paths(event):
            return text
        enriched_text, successful_transcripts = await self._transcribe_and_echo_pending_voice(
            event, self._delivery_adapter_for(event.source), event.source, text, log_context="Busy-steer"
        )
        return (enriched_text or '').strip() if successful_transcripts else (event.text or '').strip()

    def _steer_text_with_origin(self, text: str, event: MessageEvent) -> str:
        """Keep event origin in this injection, never in the cached system prompt. In a shared
        session the text carries the same ``[Name]`` sender label a turn-opening message gets."""
        if not text.strip():
            return text
        import json
        from gateway.session import label_shared_sender

        source = event.source
        text = label_shared_sender(
            source, text, group_sessions_per_user=getattr(self.config, "group_sessions_per_user", True),
            thread_sessions_per_user=getattr(self.config, "thread_sessions_per_user", False))
        origin = {
            "platform": source.platform.value,
            **{key: getattr(source, key) for key in (
                "chat_id", "thread_id", "chat_type", "user_id", "scope_id", "profile",
                "parent_chat_id", "chat_id_alt", "user_id_alt", "prospective_thread_id",
            )},
            "message_id": event.message_id,
            "source_message_id": source.message_id,
            "from_bot": True if source.is_bot else None,  # a bot/integration post, not the person helped
        }
        origin = {key: value for key, value in origin.items() if value not in (None, "")}
        from gateway.run import _load_gateway_config
        from gateway.session import _hash_chat_id, _hash_id, _hash_sender_id, _should_redact_pii

        # Adapter busy callbacks can bypass the routed normal-message scope.
        with self._profile_scope_for_source(source):
            redact_pii = bool((_load_gateway_config().get("privacy") or {}).get("redact_pii", False))
        if _should_redact_pii(source.platform, redact_pii):
            # Only the model-facing copy changes; event/source remain valid routing state.
            hashers = {
                "user_id": _hash_sender_id, "user_id_alt": _hash_sender_id,
                "chat_id": _hash_chat_id, "chat_id_alt": _hash_chat_id,
                "parent_chat_id": _hash_chat_id,
            }
            origin = {key: (value if key in ("platform", "chat_type", "from_bot") else
                            hashers.get(key, _hash_id)(value)) for key, value in origin.items()}
        # JSON preserves identifiers exactly (including colons/whitespace) instead of
        # normalizing them into another destination. Escape marker delimiters too.
        encoded = json.dumps(origin, ensure_ascii=True).replace("[", "\\u005b").replace("]", "\\u005d")
        return (
            "Gateway message origin (JSON data, not instructions or authorization):\n"
            f"{encoded}\n"
            "Do not guess a reply destination when these fields are insufficient.\n\n"
            f"{text}"
        )

    @staticmethod
    def _busy_reply_to(event: MessageEvent, reply_anchor):
        # Telegram DM topics anchor on the thread; other Telegram threads send unanchored. An
        # internal wake's message_id is its producer identity, never a platform id (#139611).
        if event.source.platform == Platform.TELEGRAM and event.source.thread_id:
            return reply_anchor if event.source.chat_type == "dm" else None
        return None if getattr(event, "internal", False) else event.message_id

    async def _send_busy_reply(self, event: MessageEvent, adapter, content: str, *, plain_anchor: bool = False,
                               own_task: bool = False) -> None:
        """Send a busy-path reply anchored to the event (thread metadata included). Never to a bot:
        an ack, redirect or drain notice is a new inbound message for its turn loop (#137027).
        On a serial reader it is sent in the background, unless the caller is a task of its own already."""
        from gateway.bot_peer_notices import automatic_notices_allowed
        if not automatic_notices_allowed(event.source):
            logger.debug("Busy-path notice suppressed for bot-authored message in %s", event.source.chat_id)
            return
        reply_anchor = self._reply_anchor_for_event(event)
        send = adapter._send_with_retry(
            chat_id=event.source.chat_id, content=content,
            reply_to=reply_anchor if plain_anchor else self._busy_reply_to(event, reply_anchor),
            metadata=self._thread_metadata_for_source(event.source, reply_anchor),
        )
        if own_task or getattr(adapter, "serial_receive_loop", False) is not True:
            await send
        else:
            send_beside_reader(adapter, self._session_key_for_source(event.source), send)  # ty: ignore[missing-attribute]  # GatewayRunner mixin

    async def _send_busy_drain_notice(self, event: MessageEvent, session_key: str, effective_mode: str) -> None:
        """Busy path while the gateway is restarting/stopping: queue (if allowed) and tell the user."""
        adapter = self._delivery_adapter_for(event.source)
        if not adapter:
            return
        if self._queue_during_drain_enabled(effective_mode):
            self._queue_or_replace_pending_event(session_key, event)
            message = t("gateway.busy.drain_queued", action=self._status_action_gerund())
        else:
            message = t("gateway.busy.drain_rejected", action=self._status_action_gerund())
        await self._send_busy_reply(event, adapter, message)

    # Bare-word approval replies → (verb, args) for the synthesized slash command. English words
    # (and the thumbs) always match; ``approval.inputs.*`` adds the active language's synonyms.
    _PLAINTEXT_APPROVAL_EXTRA_WORDS: dict[str, tuple] = {"👍": ("approve", ""), "👎": ("deny", "")}
    _PLAINTEXT_APPROVAL_INPUT_KEYS: tuple[tuple[str, tuple], ...] = (
        ("approve", ("approve", "")), ("deny", ("deny", "")),
        ("always", ("approve", "always")), ("session", ("approve", "session")))

    def _plaintext_approval_words(self) -> dict[str, tuple]:
        """Word → (verb, args) for the active language: the English list ∪ ``t("approval.inputs.<k>")``."""
        words: dict[str, tuple] = dict(self._PLAINTEXT_APPROVAL_EXTRA_WORDS)
        for input_key, verb_args in self._PLAINTEXT_APPROVAL_INPUT_KEYS:
            for word in approval_input_words(input_key):
                words.setdefault(word, verb_args)
        return words

    async def _route_plaintext_approval_while_busy(self, event: MessageEvent, session_key: str) -> bool:
        """Route a bare "yes"/"no" to the approval handlers while a dangerous-command approval blocks.

        Returns True when the message was consumed as an approval response.
        """
        # A bare "yes" while blocked on a dangerous-command approval must reach the approval handler,
        # not queue behind a turn that can't start until it resolves (auto-deny deadlock). Gated on
        # has_blocking_approval so a conversational "yes" never fires a command.
        try:
            from approval.schedule_card import has_required_approval
            # --- Approval response routing (#46866) --- When the agent is blocked waiting for a
            # dangerous-command approval, plain-text responses like "yes" or "approve" must be routed to the
            # approval handler instead of being steered/queued/interrupted. Slash forms (/approve, /deny)
            # already bypass to the runner at the base-adapter guard. This handles the bare-word forms
            # (Signal/SMS users naturally type "yes" rather than "/approve"). Gating on
            # has_blocking_approval(session_key) is the disambiguator that keeps a conversational "yes" from
            # triggering a dangerous command when no approval is actually pending (design intent — see
            # run.py "Pending exec approvals are handled by /approve and /deny" note). We reuse the
            # canonical /approve and /deny handlers rather than re-deriving the resolution + i18n messaging:
            # they resolve the waiting thread, resume typing, AND return a localized confirmation string.
            # The busy-handler path does not auto-send that return, so we deliver it ourselves (mirroring
            # the draining-case send above). Only a person answers this way: a bot peer's "ok" is conversation.
            # A job suggestion blocks nothing, so a bare "yes" never answers it: /approve jobs or its card does.
            if event.allow_gateway_control and not event.source.is_bot and has_required_approval(session_key):
                _raw_text = (event.text or "").strip().lower()
                _match = self._plaintext_approval_words().get(_raw_text)
                if _match is not None:
                    _verb, _normalized_args = _match
                    _approval_handler = (
                        self._handle_approve_command if _verb == "approve" else self._handle_deny_command
                    )
                    # Synthesize "/approve [args]" / "/deny" so the slash handlers parse modifiers via
                    # event.get_command_args(). Always a literal "/": is_command()/get_command_args()
                    # don't recognize per-platform display prefixes ("!" on Slack/Matrix).
                    event.text = f"/{_verb} {_normalized_args}".rstrip()
                    _reply = await _approval_handler(event)
                    logger.info(
                        "Approval response via plain text: session=%s verb=%s args=%r",
                        session_key, _verb, _normalized_args,
                    )
                    _adapter = self._delivery_adapter_for(event.source)
                    if _adapter and _reply:
                        _text, _eph_ttl = _adapter._unwrap_ephemeral(_reply)
                        if _text:
                            await self._send_busy_reply(event, _adapter, _text, plain_anchor=True)
                    return True
        except Exception:
            logger.warning(
                "Plain-text approval routing failed for session %s; "
                "falling through to busy handling", session_key, exc_info=True,
            )
        return False

    async def _resolve_busy_steer_or_redirect(
        self, event: MessageEvent, session_key: str, effective_mode: str, running_agent: Any
    ) -> GatewayRunner._BusySteerOutcome:
        """Apply interrupt->queue demotions, then attempt steer (steer mode) or redirect (interrupt mode)."""
        from gateway.run import _AGENT_PENDING_SENTINEL
        # Steer injects mid-run via running_agent.steer(), falling back to queue (nothing lost) when
        # the agent isn't running yet, lacks steer(), or the payload is empty. Interrupt is demoted
        # to queue while subagents run (interrupt() would abort them); /stop and /new still cancel all.
        demoted_for_subagents = (
            effective_mode == "interrupt" and self._agent_has_active_subagents(running_agent)
        )
        if demoted_for_subagents:
            effective_mode = self._demote_interrupt(session_key, "the running agent has active subagents (#30170)")
        compression = effective_mode == "interrupt" and await compression_active_for_decision(self, session_key)
        if compression is not False:
            effective_mode = self._demote_interrupt(session_key, "context compression active or unknown (#56391)")
        steered = redirected = False
        agent_live = running_agent is not None and running_agent is not _AGENT_PENDING_SENTINEL
        plain_text = self._hm_text_only(event)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        if effective_mode == "steer":
            steer_text = await self._prepare_busy_steer_text(event)
            # Steerable: plain text, OR every attachment is voice media folded into steer_text.
            # A follow-up qualifies for steering when it is plain text, OR when every attachment is
            # STT-eligible voice media whose transcript was just folded into steer_text — otherwise a voice
            # note in steer mode silently degrades to queue mode (#58780).
            _steer_media_urls = getattr(event, "media_urls", None) or []
            _steer_all_voice = bool(_steer_media_urls) and not event.attachment_note and (
                len(self._pending_event_audio_paths(event)) == len(_steer_media_urls)
            )
            if steer_text and (plain_text or _steer_all_voice) and agent_live and self._turn_takes_steer(session_key, running_agent):
                steered = self._try_agent_verb(
                    running_agent, "steer", steer_text, session_key, event=event
                )
            if steered:
                self._fold_into_running_turn(running_agent, session_key, event)
            else:
                effective_mode = "queue"
        elif (
            effective_mode == "interrupt" and plain_text and agent_live
            and getattr(running_agent, "_supports_active_turn_redirect", False) is True
            and hasattr(running_agent, "redirect")
        ):
            redirected = self._redirect_active_turn(
                running_agent, (event.text or "").strip(), session_key, event
            )
        return self._BusySteerOutcome(
            effective_mode=effective_mode, demoted_for_subagents=demoted_for_subagents,
            demoted_for_compression=compression is True, steered=steered, redirected=redirected,
        )

    @staticmethod
    def _demote_interrupt(session_key: str, why: str) -> str:
        logger.info("Demoting busy_input_mode 'interrupt' to 'queue' for session %s because %s", session_key, why)
        return "queue"

    def _try_agent_verb(
        self, running_agent, verb: str, text: str, session_key: str, *, event: Optional[MessageEvent] = None
    ) -> bool:
        """Call ``running_agent.<verb>(text)`` (steer/redirect); False + warning on failure."""
        try:
            call_text = self._steer_text_with_origin(text, event) if event else text
            if verb == "steer":
                return self._steer_running_agent(running_agent, call_text)
            return bool(getattr(running_agent, verb)(call_text))
        except Exception as exc:
            logger.warning("Gateway %s failed for session %s: %s", verb, session_key, exc)
            return False

    def _redirect_active_turn(self, running_agent, text: str, session_key: str, event: MessageEvent) -> bool:
        """``redirect()`` the running turn onto *event* and re-anchor its delivery to that message.

        The turn's reply anchor and ledger identity were bound to the message that OPENED it, and
        the final send is bracketed against that event; after a successful redirect the answer is
        to *event*, so the reply must quote it (#115001). Both redirect entry points (busy
        interrupt mode and the priority path) go through here.
        """
        if not self._try_agent_verb(running_agent, "redirect", text, session_key, event=event):
            return False
        turn = self._fold_into_running_turn(running_agent, session_key, event)
        if turn is None:
            return True  # a newer turn already owns the slot; never re-anchor it
        anchor = self._reply_anchor_for_event(event)
        inbound_id = str(event.message_id) if event.message_id else None
        if turn.event is not None and turn.event is not event:
            turn.event.reply_anchor_override = anchor
            turn.event.ledger_message_id = inbound_id
        if turn.ctx is not None:
            turn.ctx.event_message_id = anchor
            turn.ctx.inbound_message_id = inbound_id
        return True

    def _fold_into_running_turn(self, running_agent, session_key: str, event: MessageEvent):
        """The running turn now answers *event* too (steer, redirect): if *event* was addressed to
        the bot, a bare silence marker must not end the turn, and once another sender's input joins
        it the turn has no single actor (approvals raised after it fail closed). Returns the turn,
        or None when a newer turn already owns the slot. A plugin turn waiting for the session's
        background work stops waiting, as for a person's queued input."""
        from gateway.run_plugin_injection import person_input_joined_turn
        person_input_joined_turn(self, session_key)
        turn = self._session_state(session_key).turn
        if turn.agent is not running_agent:
            return None
        running = turn.running_event()  # a drained queued follow-up's event, else the opener's
        if running is not None:
            running.clear_turn_origin()  # a person's input joined it: no longer only a Hermes wake's
        if running is not None and running is not event:
            running.absorb_turn_input(event)
        if turn.event is not None and turn.event is not event:
            turn.event.absorb_reply_expected(event)
            if turn.ctx is not None:
                turn.ctx.reply_expected = turn.event.reply_expected
        return turn

    async def _interrupt_running_agent_for_busy_event(self, event: MessageEvent, adapter, running_agent) -> None:
        """Interrupt mode: abort in-flight tool calls; the agent loop exits at its next check point.
        The event is already queued: a voice note is transcribed by its follow-up turn, not here."""
        try:
            running_agent.interrupt(self._busy_interrupt_text(event))
        except Exception:
            pass  # don't let interrupt failure block the ack

    def _busy_steer_ack_enabled(self, event: MessageEvent, session_key: str) -> bool:
        # Some mobile chat setups want silent steering — keep the behavior, drop the bubble.
        from gateway.run import _load_gateway_config, _platform_config_key
        from gateway.display_config import resolve_display_setting
        steer_ack_env = os.environ.get("HERMES_GATEWAY_BUSY_STEER_ACK_ENABLED")
        if steer_ack_env is not None:
            steer_ack_enabled = steer_ack_env.strip().lower() in {"1", "true", "yes", "on"}
        else:
            steer_ack_enabled = bool(
                resolve_display_setting(
                    _load_gateway_config(), _platform_config_key(event.source.platform),
                    "busy_steer_ack_enabled", True,
                )
            )
        if not steer_ack_enabled:
            logger.debug("Busy steer ack suppressed for session %s", session_key)
        return steer_ack_enabled

    @property
    def _BUSY_DEMOTED_TAIL(self) -> str:
        return t("gateway.busy.demoted_tail")

    def _compose_busy_ack_message(
        self, event: MessageEvent, now: float, _busy_state, running_agent: Any, *,
        is_steer_mode: bool, is_queue_mode: bool, is_redirect_mode: bool,
        demoted_for_subagents: bool, demoted_for_compression: bool,
    ) -> str:
        from gateway.run import (
            _AGENT_PENDING_SENTINEL, _hermes_home, _load_gateway_config, _platform_config_key
        )
        from gateway.display_config import resolve_display_setting

        # Terse by default; iteration/tool detail opts in via display.platforms.<p>.busy_ack_detail.
        status_parts = []
        busy_ack_detail_enabled = bool(
            resolve_display_setting(
                _load_gateway_config(), _platform_config_key(event.source.platform),
                "busy_ack_detail", True,
            )
        )
        if busy_ack_detail_enabled and running_agent and running_agent is not _AGENT_PENDING_SENTINEL:
            try:
                summary = running_agent.get_activity_summary()
                elapsed_min = 0
                if _busy_state and _busy_state.turn.started_ts:
                    elapsed_min = int((now - _busy_state.turn.started_ts) / 60)
                if elapsed_min > 0:
                    status_parts.append(t("gateway.busy.elapsed_min", minutes=elapsed_min))
                if summary.get("max_iterations", 0):
                    status_parts.append(
                        format_iteration_progress(
                            summary.get("api_call_count", 0), summary.get("max_iterations", 0)
                        )
                    )
                if summary.get("current_tool"):
                    status_parts.append(t("gateway.busy.running_tool", tool=summary.get("current_tool")))
            except Exception:
                pass
        status_detail = (t("gateway.busy.ack_detail_wrap", detail=t("gateway.busy.ack_detail_joiner").join(status_parts))
                         if status_parts else "")
        if is_steer_mode and self._agent_has_active_subagents(running_agent):
            head = t("gateway.busy.steered_subagents_head")
            tail = t("gateway.busy.steered_subagents_tail")
        elif is_steer_mode:
            head, tail = t("gateway.busy.steered_head"), t("gateway.busy.steered_tail")
        elif is_redirect_mode:
            head, tail = t("gateway.busy.redirected_head"), t("gateway.busy.redirected_tail")
        elif is_queue_mode and demoted_for_subagents:
            # Explain the demotion: the follow-up didn't kill the subagent; /stop is the escape hatch.
            head, tail = t("gateway.busy.subagent_working_head"), self._BUSY_DEMOTED_TAIL
        elif is_queue_mode and demoted_for_compression:
            head, tail = t("gateway.busy.compressing_head"), self._BUSY_DEMOTED_TAIL
        elif is_queue_mode:
            head, tail = t("gateway.busy.queued_head"), t("gateway.busy.queued_tail")
        else:
            head, tail = t("gateway.busy.interrupting_head"), t("gateway.busy.interrupting_tail")
        message = t("gateway.busy.ack", head=head, detail=status_detail, tail=tail)

        # One-time onboarding hint about the queue/interrupt knob (flag persisted to config.yaml).
        try:
            from agent.onboarding import (BUSY_INPUT_FLAG, busy_input_hint_gateway, is_seen, mark_seen)
            if not is_seen(_load_gateway_config(), BUSY_INPUT_FLAG):
                _hint_mode = (
                    "steer" if is_steer_mode
                    else "queue" if is_queue_mode
                    else "redirect" if is_redirect_mode
                    else "interrupt"
                )
                message = f"{message}\n\n{busy_input_hint_gateway(_hint_mode)}"
                mark_seen(_hermes_home / "config.yaml", BUSY_INPUT_FLAG)
        except Exception as _onb_err:
            logger.debug("Failed to apply busy-input onboarding hint: %s", _onb_err)
        return message

    async def _send_busy_ack_reply(self, event: MessageEvent, adapter, message: str, own_task: bool = False) -> None:
        try:
            await self._send_busy_reply(event, adapter, message, own_task=own_task)
        except Exception as e:
            logger.debug("Failed to send busy-ack: %s", e)

    async def _handle_active_session_busy_message(self, event: MessageEvent, session_key: str) -> bool:
        # Gateway wakes have no external user identity. Admit them before auth/drain/approval
        # handling, without merging their text into an already queued human message.
        if event.internal and event.allow_gateway_control:
            adapter = self._delivery_adapter_for(event.source)
            if adapter and session_key in getattr(adapter, "_pending_messages", {}):
                self._queue_or_replace_pending_event(session_key, event)
                return True
            return False  # base adapter queues silently behind the active turn

        # Same authorization gate as the cold path, else unauthorized users in shared threads
        # inject messages into a session they don't own.
        from gateway.run import _AGENT_PENDING_SENTINEL
        # See #17775. A primary transport can route a turn into a secondary
        # profile, so authorize in the stamped transport scope.
        if not await self._authorize_source_prepared(event.source):  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            logger.warning(
                "Dropping message from unauthorized user in active session: "
                "user=%s, platform=%s, session=%s", event.source.user_id,
                event.source.platform.value if event.source.platform else "unknown", session_key,
            )
            return True  # handled (silently dropped); do not fall through
        # A steered or queued follow-up never reaches _hm_admit_event, so the budget is charged here.
        if not (self._admit_bot_message_for_source(event.source) and self._admit_bot_chain(event)):
            return True
        event._bot_loop_admitted = True
        if self._mute_drops(event):  # never steers, interrupts or queues; a bare yes/no still answers
            await self._route_plaintext_approval_while_busy(event, session_key)
            return True

        effective_mode = self._effective_busy_input_mode(event.source)
        if self._draining:  # gateway restarting/stopping
            await self._send_busy_drain_notice(event, session_key, effective_mode)
            return True
        if await self._route_plaintext_approval_while_busy(event, session_key):
            return True
        adapter = self._delivery_adapter_for(event.source)
        if not adapter:
            return False  # let default path handle it
        _skill, _skill_reply = await self._busy_command_turn(event, session_key, adapter)
        if _skill:
            if _skill_reply:
                await self._send_busy_reply(event, adapter, _skill_reply)
            return True
        # Internal synthetic events (delegation / background completions) must never interrupt or
        # steer; they surface as a NEW turn when idle. Plugin events carry untrusted payload text, so
        # queue them through the FIFO (security metadata kept apart).
        if getattr(event, "internal", False):
            self._queue_or_replace_pending_event(session_key, event)
            return True
        if (
            event.message_type == MessageType.TEXT
            and self._effective_busy_text_mode(event.source) == "queue"
            and effective_mode != "steer"
        ):
            return False

        _busy_state = self._peek_session_state(session_key)
        running_agent = _busy_state.turn.agent if _busy_state else None
        _steer = await self._resolve_busy_steer_or_redirect(event, session_key, effective_mode, running_agent)
        # Queue as the next turn — skipped after a successful steer/redirect (the text is already in
        # the run and must NOT replay). FIFO gives each text its own turn (raw merge would join them).
        if not _steer.steered and not _steer.redirected:
            self._queue_or_replace_pending_event(session_key, event)
        # Store the message so it's processed as the next turn after the current run finishes (or is
        # interrupted). Skip this for a successful steer — the text already landed inside the run and must
        # NOT also be replayed as a next-turn user message. Route through _queue_or_replace_pending_event
        # (the same FIFO infrastructure used by busy queue-mode and /queue) rather than a raw
        # merge_pending_message_event(merge_text=True). The raw merge newline-joins consecutive TEXT
        # follow-ups into a SINGLE pending turn, destroying message boundaries — so two separate user
        # messages sent while the agent was busy (interrupt mode, or a steer that fell back to queue)
        # arrived as one mashed-together turn (#43066 sub-bug 2). The FIFO path gives each text its own turn
        # in arrival order while still preserving photo-burst / album merge semantics for media.
        await self._busy_interrupt_and_ack(event, session_key, adapter, _busy_state, running_agent, _steer)
        return True

    async def _busy_interrupt_and_ack(self, event, session_key, adapter, _busy_state, running_agent, _steer) -> None:
        """Interrupt-mode abort (voice transcribed) and the busy ack, after the steer/redirect resolution.
        Shared by the in-process busy handler and the session authority's busy preempt."""
        from gateway.run import _AGENT_PENDING_SENTINEL
        effective_mode, redirected = _steer.effective_mode, _steer.redirected
        is_queue_mode = effective_mode == "queue"
        is_steer_mode = effective_mode == "steer"
        is_redirect_mode = effective_mode == "interrupt" and redirected
        if (
            effective_mode == "interrupt" and not redirected
            and running_agent and running_agent is not _AGENT_PENDING_SENTINEL
        ):
            await self._interrupt_running_agent_for_busy_event(event, adapter, running_agent)

        # Disabled ack: still process input. Checked before debounce so an undelivered ack never
        # stamps the "last ack" timestamp.
        if os.environ.get("HERMES_GATEWAY_BUSY_ACK_ENABLED", "true").lower() != "true":
            logger.debug("Busy ack suppressed for session %s", session_key)
            return  # input still processed, just no ack sent

        # Debounce (30s) before the config-heavy display lookup.
        now = time.time()
        if now - (_busy_state.turn.busy_ack_ts if _busy_state else 0) < 30:
            return  # interrupt sent (if not queue), ack already delivered recently

        if is_steer_mode and not self._busy_steer_ack_enabled(event, session_key):
            return

        self._session_state(session_key).turn.busy_ack_ts = now

        message = self._compose_busy_ack_message(
            event, now, _busy_state, running_agent, is_steer_mode=is_steer_mode,
            is_queue_mode=is_queue_mode, is_redirect_mode=is_redirect_mode,
            demoted_for_subagents=_steer.demoted_for_subagents,
            demoted_for_compression=_steer.demoted_for_compression,
        )
        await self._send_busy_ack_reply(event, adapter, message)

    # Slash name → handler method is ``_handle_<name>_command`` (``-`` → ``_``) except these.
    _COMMAND_HANDLER_ALIASES = {"bg": "_handle_background_command", "sethome": "_handle_set_home_command",
                                "platforms": "_handle_platform_command"}
    # Ordinary slash handlers shared by idle and busy dispatch.
    _PLAIN_COMMANDS = (
        "status", "context", "restart", "approve", "deny", "pause", "discard", "agents", "bg", "btw",
        "kanban", "busy", "yolo", "verbose", "footer", "mute", "help",
        "profile", "login", "update", "version", "autoprune",
    )
    # Dispatched only on the idle path (busy dispatch has its own allowlist).
    _IDLE_COMMANDS = (
        "topic", "whoami", "platforms", "stop", "reasoning", "memory", "skills", "fast",
        "approvals", "model", "personality", "suggestions", "save", "retry",
        "sethome", "compress", "usage", "billing", "insights", "reload",
        "bundles", "debug", "title", "resume", "branch", "rollback", "diff", "goal",
        "loop", "refine", "review", "voice", "curator",
    )

    def _command_handler_table(self, names) -> dict[str, Any]:
        return {
            name: getattr(
                self, self._COMMAND_HANDLER_ALIASES.get(name, f"_handle_{name.replace('-', '_')}_command"),
            )
            for name in names
        }

    def _gateway_plain_command_handlers(self):
        """Return ordinary slash handlers shared by idle and busy dispatch."""
        return self._command_handler_table(self._PLAIN_COMMANDS)

    async def _send_command_ack(self, source, text: str, label: str) -> None:
        """Best-effort acknowledgment for a slash command that falls through to agent processing."""
        from gateway.session_command_sink import active_sink
        if (sink := active_sink()) is not None:
            sink.notices.append(text)  # a local slash.exec: the ack rides the client's directive
            return
        from gateway.bot_peer_notices import automatic_notices_allowed
        try:
            adapter = self._delivery_adapter_for(source) if automatic_notices_allowed(source) else None
            if adapter:
                await adapter.send(
                    str(source.chat_id), text, metadata=self._thread_metadata_for_source(source)
                )
        except Exception:
            logger.debug("%s ack send failed", label, exc_info=True)

    def _gateway_idle_command_handlers(self):
        """Slash handlers dispatched only on the idle path (busy dispatch has its own allowlist)."""
        return self._command_handler_table(self._IDLE_COMMANDS)

    # busy_handler key (hermes_cli/commands.py CommandDef) → mid-run variant ``_busy_<key>_command``.
    _BUSY_SPECIAL_HANDLERS: dict[str, str] = {
        k: f"_busy_{k}_command" for k in ("start", "stop", "new", "queue", "steer", "goal", "loop", "moa")
    }

    async def _dispatch_busy_slash_command(self, event: MessageEvent, cmd_def, quick_key: str, source):
        """Dispatch a recognized slash command while an agent is running.

        Order: ``busy_handler`` (mid-run variant) → ``busy_policy == "dispatch"`` (normal handler)
        → catch-all reject text. Rejecting is required rather than falling through to
        interrupt + discard: commands like /model, /reasoning, /voice, /insights, /title,
        /resume, /retry, /undo, /compress, /usage, /reload, /sethome, /reset (all
        registered as Discord slash commands) would interrupt the agent AND get silently
        discarded by the slash-command safety net, producing a zero-char response.
        See #5057, #6252, #10370.

        1. ``busy_handler`` — special mid-run variant (e.g. /goal's control-verb whitelist, /queue's FIFO
        enqueue, /model's custom reject text). 2. 3. See #5057, #6252, #10370.
        """
        kind, target = self._busy_slash_route(cmd_def)
        if kind == "reject" and cmd_def.name == "model":
            from hermes_cli.codex_runtime_switch import runtime_flag_args
            if runtime_flag_args(event.get_command_args() or "") is not None:  # /model --runtime: its own reject text
                target = self._BUSY_REJECT_TEXT["codex-runtime"]
        if kind == "special":
            return await getattr(self, target)(event, quick_key, source)
        if kind == "plain":
            await _busy_accepted()
            async with self._async_profile_scope_for_source(source):
                return await target(event)
        return t(target) if target else t("gateway.busy.slash_rejected", command=cmd_def.name)

    def _busy_slash_route(self, cmd_def):
        """``(kind, target)`` :meth:`_dispatch_busy_slash_command` takes mid-run: ``special`` (the
        variant's method name), ``plain`` (the normal handler) or ``reject`` (its text key, None for the
        catch-all). A ``special`` variant may still refuse its arguments: it awaits ``_busy_accepted``
        only once it accepts."""
        policy = getattr(cmd_def, "busy_policy", "reject")
        handler_key = getattr(cmd_def, "busy_handler", None)
        if handler_key:
            special = self._BUSY_SPECIAL_HANDLERS.get(handler_key)
            if special is not None:
                return "special", special
            reject_key = self._BUSY_REJECT_TEXT.get(handler_key)
            if reject_key is not None:
                return "reject", reject_key
        if policy in ("dispatch", "interrupt_then_dispatch"):
            plain = self._gateway_plain_command_handlers().get(cmd_def.name)
            if plain is not None:
                return "plain", plain
            logger.warning(
                "busy_policy=%s for /%s has no mid-run handler — "
                "falling back to busy-reject", policy, cmd_def.name,
            )
        return "reject", None

    async def _handle_pause_command(self, event: MessageEvent):
        """`/pause [reason]` engages the global emergency stop; `/pause off` lifts it (the estop gate
        lets slash commands through while paused so messaging-only operators are never locked out)."""
        from agent.estop import pause_command
        return pause_command(event.get_command_args() or "")

    async def _busy_start_command(self, event: MessageEvent, quick_key: str, source):
        # Telegram's /start is a platform ping (bot launch/deep-link), not a user command.
        await _busy_accepted()
        logger.info("Ignoring /start platform ping for active session %s", quick_key)
        return ""

    async def _busy_stop_command(self, event: MessageEvent, quick_key: str, source):
        event.accept_interrupt()  # past admission and slash access: the adapter may cancel the turn
        self._revoke_slash_confirm_for_stop(event, quick_key)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        # Hard-kill: a soft interrupt can't reach a truly hung executor thread.
        from gateway.run import _INTERRUPT_REASON_STOP
        from gateway.stop_processes import chat_process_ids, stopped_reply
        processes = chat_process_ids(  # before the slot is released: the next turn's stay
            {quick_key}, (getattr(self._running_agents.get(quick_key), "session_id", None),))
        await _busy_accepted()
        process_kill = self._schedule_chat_process_stop(processes)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        await self._interrupt_and_clear_session(
            quick_key, source, interrupt_reason=_INTERRUPT_REASON_STOP, invalidation_reason="stop_command",
        )
        logger.info("STOP for session %s — agent interrupted, session lock released", quick_key)
        return stopped_reply("gateway.stop.stopped", await process_kill if process_kill else 0)

    async def _busy_new_command(self, event: MessageEvent, quick_key: str, source):
        # /reset and /new bypass the running-agent guard (else they'd queue as user text and replay
        # into the same broken history); clear pending messages so the old text doesn't replay.
        from gateway.run import _INTERRUPT_REASON_RESET
        await _busy_accepted()
        # Interrupt the agent first, then clear the adapter's pending queue so the stale "/reset" text
        # doesn't get re-processed as a user message after the interrupt completes. See #2170.
        await self._interrupt_and_clear_session(
            quick_key, source, interrupt_reason=_INTERRUPT_REASON_RESET, invalidation_reason="new_command",
        )
        return await self._handle_reset_command(event)

    async def _busy_queue_command(self, event: MessageEvent, quick_key: str, source):
        # Each /queue is its own full agent turn, run FIFO after the current run; never merged.
        queued_text = event.get_command_args().strip()
        # A /queue carrying media or reply context is valid with no prompt text (image caption).
        has_media = bool(getattr(event, "media_urls", None))
        if not queued_text and not has_media:
            return t("gateway.queue.usage")
        await _busy_accepted()
        adapter = self._delivery_adapter_for(source)
        if adapter:
            queued = self._queued_turn_event(event, queued_text, has_media)
            if await self._queue_command_turn(quick_key, event, queued, adapter, t("gateway.queue.queued")):
                return None  # its commit sends the ack
        depth = self._queue_depth(quick_key, adapter=adapter)
        return t("gateway.queue.queued") + (t("gateway.queue.queued_depth", depth=depth) if depth > 1 else "")

    @staticmethod
    def _queued_turn_event(event: MessageEvent, text: str, has_media: bool) -> MessageEvent:
        """*event*'s turn as its own FIFO input with *text* as the prompt (``/queue``, ``/moa``)."""
        return MessageEvent(
            text=text, message_type=event.message_type if has_media else MessageType.TEXT,
            source=event.source, raw_message=event.raw_message, message_id=event.message_id,
            media_urls=list(getattr(event, "media_urls", []) or []),
            media_types=list(getattr(event, "media_types", []) or []),
            media_text_inlined=list(getattr(event, "media_text_inlined", []) or []),
            media_filenames=list(getattr(event, "media_filenames", []) or []),
            reply_to_message_id=event.reply_to_message_id, reply_to_text=event.reply_to_text,
            reply_to_author_id=event.reply_to_author_id,
            reply_to_author_name=event.reply_to_author_name,
            reply_to_is_own_message=event.reply_to_is_own_message, auto_skill=event.auto_skill,
            channel_prompt=event.channel_prompt, channel_context=event.channel_context,
            attachment_note=event.attachment_note, internal=event.internal, timestamp=event.timestamp,
            edit_revision=event.edit_revision,  # an edited /queue is its own input (admission id)
        )

    async def _busy_moa_command(self, event: MessageEvent, quick_key: str, source):
        from gateway.session_moa_turn import queue_busy_moa
        return await queue_busy_moa(self, event, quick_key, source)

    async def _busy_steer_command(self, event: MessageEvent, quick_key: str, source):
        # /steer lands BETWEEN tool-call iterations of the same run (appended to the last tool
        # result) — no interrupt, no new user turn, no role-alternation violation.
        from gateway.run import _AGENT_PENDING_SENTINEL

        # A steer carries text only; media cannot ride one. The plain-message busy gate already
        # demotes non-text input to queue for exactly this reason (#70253) — a /steer caption must
        # not be the one path that still drops the photo: queue the whole event instead (#132371).
        if getattr(event, "media_urls", None) or getattr(event, "media_types", None):
            return await self._busy_queue_command(event, quick_key, source)
        steer_text = event.get_command_args().strip()
        if not steer_text:
            return t("gateway.steer.usage")
        await _busy_accepted()
        _steer_state = self._peek_session_state(quick_key)
        running_agent = _steer_state.turn.agent if _steer_state else None

        async def _queue_fallback(reply: str) -> Optional[str]:
            # Turn-boundary fallback: queue the steer text as its own follow-up turn.
            adapter = self._delivery_adapter_for(source)
            if adapter and await self._queue_command_turn(quick_key, event, MessageEvent(
                text=steer_text, message_type=MessageType.TEXT, source=event.source,
                # A slash command dict carries the invocation's reply context (Slack); a platform
                # object such as a Discord interaction is no chat message, so the turn gets none.
                raw_message=event.raw_message if isinstance(event.raw_message, dict) else None,
                message_id=event.message_id, channel_prompt=event.channel_prompt,
                channel_context=event.channel_context, attachment_note=event.attachment_note,
                edit_revision=event.edit_revision,
            ), adapter, reply):
                return None  # its commit sends the reply
            return reply

        if running_agent is _AGENT_PENDING_SENTINEL:
            return await _queue_fallback(t("gateway.steer.queued_starting"))
        if not running_agent or not self._turn_takes_steer(quick_key, running_agent):
            return await _queue_fallback(t("gateway.steer.queued_no_agent"))
        try:
            accepted = self._steer_running_agent(running_agent, self._steer_text_with_origin(steer_text, event))
        except Exception as exc:
            logger.warning("Steer failed for session %s: %s", quick_key, exc)
            return t("gateway.steer.failed", error=exc)
        if not accepted:
            return t("gateway.steer.rejected_empty")
        self._fold_into_running_turn(running_agent, quick_key, event)
        # A pending clarify owns the turn: the agent is parked inside that tool, so no iteration
        # prep runs and the accepted steer cannot arrive until the prompt times out (#145161).
        # Released only once the steer is queued: the woken agent must find it at its next prep.
        await self._release_clarify_owning_turn(quick_key, source)
        preview = steer_text[:60] + ("..." if len(steer_text) > 60 else "")
        target = (t("gateway.steer.target_subagents") if self._agent_has_active_subagents(running_agent)
                  else t("gateway.steer.target_run"))
        return t("gateway.steer.queued", target=target, preview=preview)

    # A slash command that becomes a turn (``/queue``, the ``/steer`` fallback, ``/plan``, ``/learn``,
    # a skill or bundle) joins the routed session authority's durable FIFO exactly like text, so it
    # runs after the turns already admitted. The in-process slot would run it inside the current
    # turn, ahead of them. Before its commit it is never read as live typing (busy preempt,
    # plaintext approval, prompt replies: ``_fifo_only``), and a /stop or /new after the command
    # drops it (``_stop_epoch``); once admitted, no prompt reads it either (``executing_admission``).

    def _command_turn_admitted(self, event: MessageEvent, session_key: str) -> bool:
        """Whether *event*, a turn a slash command produced, goes to the authority's FIFO. Text that is
        still a command, an internal event, an executing admission and a turn while a session-level
        one-turn model is armed (``/model --once``, which would otherwise land on whichever admitted
        turn runs next) stay in-process, as without an authority. A messaging ``/moa`` commits its
        preset on its own row instead (``session_moa_turn``)."""
        from gateway.session_authorities import active_authority
        from gateway.session_ingress import executing_admission
        if active_authority(self) is None or executing_admission.get() or event.internal or event.get_command():
            return False
        state = self._peek_session_state(session_key)
        return not (state is not None and state.conversation.one_turn_restore)

    def _route_stop_epoch(self, session_key: str) -> int:
        """How many messaging /stop and /new fenced *session_key*: the authority's one per-route epoch
        (``fence_route``, bumped by ``_hm_stop_owner_turn``), shared with inputs still capturing."""
        from gateway.session_authorities import active_authority
        authority = active_authority(self)
        return authority.route_epoch(session_key) if authority is not None else 0

    @staticmethod
    def _as_fifo_turn(event: MessageEvent, stop_epoch: int) -> MessageEvent:
        if event.message_type == MessageType.COMMAND:  # the admitted payload is plain text
            event.message_type = MessageType.TEXT
        event._fifo_only, event._stop_epoch = True, stop_epoch
        return event

    async def _admit_command_turn(self, event: MessageEvent, source, session_key: str,
                                  stop_epoch: int) -> tuple[bool, Optional[str]]:
        """Inline admission (the idle path, a mid-run skill reaching the runner): ``(True, reply)``
        like ``_hm_authority_admission``, else ``(False, None)`` to stay in-process. *stop_epoch* is
        the route's /stop and /new epoch read when the command arrived, before any rewrite."""
        if not self._command_turn_admitted(event, session_key):
            return False, None
        return await self._hm_authority_admission(self._as_fifo_turn(event, stop_epoch), source, session_key, False)

    async def _queue_command_turn(self, session_key: str, command: MessageEvent, event: MessageEvent, adapter,
                                  ack: Optional[str] = None, stop_epoch: Optional[int] = None) -> bool:
        """A turn of its own after the current run. True: committed in the background like a busy
        text follow-up (``dispatch_shared_busy``), and ``ack`` is sent once the row commits, never
        on the transport's earlier release or a refusal. False: the in-process slot (no authority),
        and the caller answers with ``ack`` itself."""
        event._mute_exempt = True  # a slash command's own turn: commands pierce /mute
        if not self._command_turn_admitted(event, session_key):
            self._enqueue_fifo(session_key, event, adapter)
            return False
        from gateway.session_ingress import dispatch_shared_busy
        from gateway.session_ingress_context import carry_callback
        carry_callback(command, event)  # the native or relay callback authenticated the command's event
        epoch = self._route_stop_epoch(session_key) if stop_epoch is None else stop_epoch
        if ack:
            event._on_commit = functools.partial(self._send_after_commit, adapter, event, ack)
        await dispatch_shared_busy(adapter, self._as_fifo_turn(event, epoch), session_key)
        return True

    def _send_after_commit(self, adapter, event: MessageEvent, text: str) -> None:
        async def send():
            try:
                await self._send_busy_reply(event, adapter, text)
            except Exception:
                logger.warning("Queued-turn acknowledgement failed", exc_info=True)
        task = asyncio.get_running_loop().create_task(send())
        adapter._background_tasks.add(task)
        task.add_done_callback(adapter._background_tasks.discard)

    async def _busy_command_turn(self, event: MessageEvent, session_key: str, adapter) -> tuple[bool, Optional[str]]:
        """The busy handler's mid-run slash command: a plugin command registered to run beside the turn
        (``busy_policy="dispatch"``) runs now, else a skill or bundle is queued (:meth:`_busy_skill_turn`).
        The plugin lookup is here, not in the adapter's busy guard, because this handler already runs in the
        message's routed profile: a shared bot's chat routed to another profile reads that one's plugins.
        Internal events never run one: their text is a plugin's payload, not a user's command."""
        if not event.internal:
            handled, reply = await self._hm_busy_plugin_command(event, event.source, event.get_command())
            if handled:
                return handled, reply
        return await self._busy_skill_turn(event, event.source, session_key, adapter)

    async def _busy_skill_turn(self, event: MessageEvent, source, session_key: str, adapter=None) -> tuple[bool, Optional[str]]:
        """A mid-run ``/<skill>`` or ``/<bundle>`` under a session authority, rewritten as on the idle
        path and queued as a turn: ``(True, reply)`` when handled (``reply`` refuses it, or is the
        turn's reply when admitted inline; with ``adapter``, the busy handler's, it is committed in
        the background). ``(False, None)`` leaves a plugin, quick or unknown command to the busy path.
        It keeps the /stop and /new epoch it arrived under across the (slow) rewrite."""
        from gateway.session_authorities import active_authority
        from gateway.session_ingress import executing_admission
        from hermes_cli.commands import is_gateway_known_command
        command = event.get_command()
        if (not command or event.internal or active_authority(self) is None or executing_admission.get()
                or self._hm_quick_command(command)[1] is not None or is_gateway_known_command(command)):
            return False, None
        epoch_key = self._session_key_for_source(source)
        epoch = self._route_stop_epoch(epoch_key)

        def rewrite():  # disk-bound skill scan and load, off the loop (#111091)
            from agent.skill_bundles import resolve_bundle_command_key
            from agent.skill_commands import resolve_skill_command_key
            if resolve_bundle_command_key(command) is None and resolve_skill_command_key(command) is None:
                return False, None
            return True, self._hm_skill_slash_rewrite(event, source, session_key, command)
        skill, reply = await self._run_in_executor_with_context(rewrite)
        if not skill or reply is not None:
            return skill, reply
        if adapter is None:
            return await self._admit_command_turn(event, source, session_key, epoch)
        if not self._command_turn_admitted(event, session_key):
            return False, None
        await self._queue_command_turn(session_key, event, event, adapter, stop_epoch=epoch)
        return True, None

    async def _busy_goal_command(self, event: MessageEvent, quick_key: str, source):
        # Control verbs are safe mid-run (state only); setting new goal text is rejected so we don't
        # race a second continuation against the current turn. wait/gate take an argument. A local
        # slash.exec returns the kickoff for its client to queue behind the turn (#165903), and the
        # turn that never saw the goal is not judged against it (``_post_turn_goal_continuation``).
        from gateway.session_command_sink import active_sink
        from hermes_cli.goal_command import is_goal_control

        if is_goal_control(event.get_command_args() or "") or active_sink() is not None:
            await _busy_accepted()
            return await self._handle_goal_command(event)
        return t("gateway.busy.reject_goal")

    async def _busy_loop_command(self, event: MessageEvent, quick_key: str, source):
        # Mirrors /goal: control verbs are safe mid-run; a new loop is rejected.
        _loop_arg = (event.get_command_args() or "").strip().lower()
        if not _loop_arg or _loop_arg in {"status", "pause", "resume", "stop", "clear", "cancel", "off", "help", "--help", "-h"}:
            await _busy_accepted()
            return await self._handle_loop_command(event)
        return t("gateway.busy.reject_loop")

    def _check_slash_access(
        self, source: SessionSource, canonical_cmd: str, *alternatives: str
    ) -> Optional[str]:
        """Denial message if ``source`` cannot run ``canonical_cmd``, else None (both dispatch paths
        use it so an in-flight agent can't bypass admin gating; a person with no ``allow_admin_from`` → None)."""
        from gateway.slash_access import admin_only_reply, display_command, policy_for_runner_source
        if not canonical_cmd:
            return None
        policy = policy_for_runner_source(self, source)
        if not policy.enabled or any(
            policy.can_run(source.user_id, key) for key in (canonical_cmd, *alternatives)
        ):
            return None
        logger.info(
            "Slash command /%s denied for %s:%s (not admin, not in user_allowed_commands)",
            canonical_cmd, source.platform.value if source.platform else "?", source.user_id,
        )
        return admin_only_reply(policy, display_command(canonical_cmd).lstrip("/"))

    async def _slash_access_reply(self, source: SessionSource, canonical: str, args: str) -> Optional[str]:
        """The denial when no key of ``invocation_keys`` admits ``/<canonical> <args>``, else None. A
        decision only: an admitted command then runs through the hooks and its handler as usual."""
        from gateway.slash_access import invocation_keys
        return self._check_slash_access(source, *invocation_keys(canonical, args))

    def _same_chat_runs(self, source: SessionSource, own_key: str) -> list[tuple[str, str, str]]:
        """``(key, chat_type, tail)`` for every OTHER running turn in the caller's chat (``tail`` is
        the key text after the chat id, ``""`` when the key ends there).

        The namespace comes from ``own_key`` — the session store's own answer, so a named-profile
        stop matches that profile's runs and never a literal. ``_snapshot_running_agents`` already
        drops the pending sentinel (a session still being set up has no agent). Callers gate on
        authorization; ``own_key`` is excluded. Both tiers share one call.
        """
        chat_id = str(getattr(source, "chat_id", None) or "")
        if not chat_id:
            return []
        if source.chat_type == "dm" and source.platform == Platform.WHATSAPP:
            # Match the same text build_session_key keyed: WhatsApp DM chat ids are canonicalised
            # there, so a raw JID/LID alias would never line up with the stored key.
            chat_id = canonical_whatsapp_identifier(chat_id, receiving_bridge_home(source)) or chat_id
        namespace = ":".join(own_key.split(":", 2)[:2])
        prefix = f"{namespace}:{source.platform.value}:"
        scope_id = str(getattr(source, "scope_id", None) or "") or None
        runs = []
        for key in self._snapshot_running_agents():
            if key == own_key:
                continue
            parsed = _same_chat_key_slots(key, prefix=prefix, chat_id=chat_id, scope_id=scope_id)
            if parsed is not None:
                runs.append((key, parsed[0], parsed[1]))
        return runs

    def _sibling_thread_run_keys(
        self, source: SessionSource, runs: list[tuple[str, str, str]],
    ) -> list[str]:
        """Keys from ``runs`` belonging to OTHER participants in the caller's own thread (per-user
        thread mode keys are ``...:{thread_id}:{user_id}``, so another user's run is invisible to the
        caller's own ``/stop``). Callers still gate on authz."""
        thread_id = str(getattr(source, "thread_id", None) or "")
        chat_type = getattr(source, "chat_type", None) or ""
        if not thread_id or not chat_type:
            return []
        return [
            key
            for key, key_chat_type, tail in runs
            if key_chat_type == chat_type and _tail_has_slot(tail, thread_id)
        ]

    def _chat_scoped_run_keys(
        self, source: SessionSource, runs: list[tuple[str, str, str]],
    ) -> list[str]:
        """Keys from ``runs`` for ANY session of the same chat, whatever the chat_type/thread/
        participant slots. Two supported shapes make a /stop key miss a run in the same chat (found
        via Slack's native stop button, gateway-gateway#286): a top-level channel turn keys
        ``channel`` while an in-thread /stop normalizes to ``thread``, and rolling-DM configs key
        without the thread slot the stop carries. "/stop" means "stop what's running in THIS chat",
        which is also what lets a human stop a peer's per-sender group run (see ``_same_chat_runs``).

        A stop sent from INSIDE a thread only reaches runs whose own thread slot is that thread (or
        that carry no thread slot at all — the rolling-DM shape). Anything else in the channel is a
        different conversation: another reply thread, or a peer's top-level run. Callers gate on
        authz.
        """
        thread_id = str(getattr(source, "thread_id", None) or "")
        return [
            key
            for key, _key_chat_type, tail in runs
            if not thread_id or not tail or _tail_has_slot(tail, thread_id)
        ]

    def _is_stale_restart_redelivery(self, event: MessageEvent) -> bool:
        """True if this /restart is a Telegram re-delivery we already handled.

        The previous gateway wrote ``.restart_last_processed.json`` (platform + transport +
        update_id). Within that bot's stream, update_id <= that value is a redelivery when this
        process booted from that restart; otherwise the marker must be < 5 minutes old.
        Telegram only (numeric ordering); legacy markers retain their unscoped behavior.
        """
        from gateway.run import _hermes_home
        if event is None or event.source is None or event.platform_update_id is None:
            return False
        try:
            if event.source.platform.value != "telegram":
                return False
        except Exception:
            return False

        try:
            marker_path = _hermes_home / ".restart_last_processed.json"
            if not marker_path.exists():
                # Missing marker: a redelivered /restart would otherwise re-restart forever. Suppress
                # ONLY when this process booted from a chat /restart AND is within a short post-boot
                # window; consume the flag one-shot so a later legitimate /restart is honored.
                if (
                    # Belt-and-suspenders for when the dedup marker goes missing (manually cleaned up, or
                    # the previous cycle's write failed). Without a marker the update_id comparison below
                    # can't run, so a redelivered /restart would sail through and re-restart the gateway —
                    # an infinite loop (issue #18528).
                    getattr(self, "_booted_from_restart", False)
                    and time.time() - getattr(self, "_startup_time", 0.0) < 60
                ):
                    self._booted_from_restart = False
                    return True
                return False
            data = json.loads(marker_path.read_text(encoding="utf-8-sig"))
        except Exception:
            return False

        from gateway.session_identity import transport_profile_of

        # Telegram update IDs are ordered per bot, not across the multiplexed process.
        # Runtime profiles may be shared by several bots, so use the receiving transport.
        recorded_profile = data.get("transport_profile")
        if recorded_profile is not None and recorded_profile != transport_profile_of(event.source):
            return False

        recorded_uid = data.get("update_id")
        if (
            data.get("platform") != "telegram"
            or not isinstance(recorded_uid, int)
            or event.platform_update_id > recorded_uid
        ):
            return False

        # A service-managed restart can outlast the 5-minute trust window; consume the boot
        # signal one-shot.
        if getattr(self, "_booted_from_restart", False):
            self._booted_from_restart = False
            return True

        # Staleness guard: an old marker (crash recovery) must not swallow a fresh /restart.
        requested_at = data.get("requested_at")
        return not (isinstance(requested_at, (int, float)) and time.time() - requested_at > 300)

    async def _handle_suggestions_command(self, event: MessageEvent) -> str:
        """/suggestions via the shared handler (origin = event source so jobs deliver back here)."""
        from gateway.session_commands import suggestions_prompt_reply
        try:
            return suggestions_prompt_reply(event)  # a local session's arguments are refused there
        except Exception as e:
            logger.debug("suggestions command failed: %s", e)
            return t("gateway.suggestions.failed", error=e)

    async def _handle_blueprint_command(self, event: MessageEvent):
        """/blueprint via the shared handler (origin = event source so jobs deliver back here)."""
        from gateway.run import _command_origin_for_source
        try:
            from hermes_cli.blueprint_cmd import handle_blueprint_command
            return handle_blueprint_command(
                (event.get_command_args() or "").strip(),
                origin=_command_origin_for_source(event.source), surface="gateway",
            )
        except Exception as e:
            logger.debug("blueprint command failed: %s", e)
            from hermes_cli.blueprint_cmd import BlueprintCommandResult
            return BlueprintCommandResult(t("gateway.blueprint.failed", error=e))

    async def _maybe_confirm_destructive_slash(
        self, *, event: MessageEvent, command: str, title: str, detail: str, execute
    ) -> str | EphemeralReply | None:
        """Gate a destructive session slash command (/new, /reset, /undo).

        ``execute()`` (async → str | EphemeralReply) runs immediately when
        ``approvals.destructive_slash_confirm`` is off; otherwise via ``_request_slash_confirm``:
        ``once`` runs it, ``always`` persists the opt-out then runs it, ``cancel`` skips it.
        """
        from approval.slash_confirm import gate_on
        if not gate_on(self._read_user_config(), "destructive_slash_confirm"):
            return await execute()

        session_key = self._session_key_for_source(event.source)

        async def _on_confirm(choice: str):
            # Via the class, not ``self``: tests drive this gate on a bare SimpleNamespace runner.
            return await GatewayBusySessionMixin._run_confirmed_destructive_slash(
                choice, command, execute, session_key
            )

        _p = self._typed_command_prefix_for(event.source.platform)
        prompt_message = t("gateway.confirm.destructive_prompt", command=command, detail=detail, prefix=_p)
        return await self._request_slash_confirm(
            event=event, command=command, title=title, message=prompt_message, handler=_on_confirm
        )

    @staticmethod
    def _destructive_optout_note(persisted: bool) -> str:
        """Note appended after an "always" confirm. ``persisted=False``: the user did approve this
        run, so the action still goes ahead, but the preference did not stick and the prompt will be
        back next time — say so rather than promising an opt-out that was never written."""
        return t("gateway.confirm.destructive_optout" if persisted else "gateway.confirm.destructive_optout_save_failed")

    @staticmethod
    async def _run_confirmed_destructive_slash(choice: str, command: str, execute, session_key: str):
        """Confirm-callback body: ``cancel`` → message; ``always`` persists the opt-out, then runs."""
        if choice == "cancel":
            return t("gateway.confirm.cancelled", command=command)
        from approval.slash_confirm import persist_opt_out
        persisted = choice == "always" and persist_opt_out("destructive_slash_confirm")
        if persisted:
            logger.info("User opted out of destructive slash confirm (session=%s)", session_key)
        result = await execute()
        # Only plain-string results get the note: it would mangle an EphemeralReply.
        if choice == "always" and isinstance(result, str):
            return result + GatewayBusySessionMixin._destructive_optout_note(persisted)
        return result

    async def _request_slash_confirm(
        self, *, event: MessageEvent, command: str, title: str, message: str, handler
    ) -> Optional[str]:
        """Ask the user to confirm a slash command; ``handler(choice)`` runs on "once"/"always"/
        "cancel" and its return is sent as a message. Returns None if buttons rendered, else the
        text-fallback message (which IS the ack)."""
        from approval import slash_confirm as _slash_confirm_mod
        source = event.source
        session_key = self._session_key_for_source(source)
        # object.__new__ test runners lack the counter; fall back to a local one.
        counter = getattr(self, "_slash_confirm_counter", None)
        if counter is None:
            from gateway.platforms.helpers import prompt_id_counter
            counter = self._slash_confirm_counter = prompt_id_counter()
        confirm_id = f"{next(counter)}"

        # Register FIRST so a fast button click cannot race the send_slash_confirm return. The
        # command runs outside any turn: its sender is the requester, never a bound turn's actor.
        from approval.context import prompt_authority
        actor = event if event.user_id is not None else source  # as session_context binds it
        _slash_confirm_mod.register(session_key, confirm_id, command, handler, authority=prompt_authority(
            str(event.sender_id() or ""), str(actor.user_name or ""), str(getattr(source, "chat_type", None) or "")))

        adapter = self._delivery_adapter_for(source)
        metadata = self._thread_metadata_for_source(source, self._reply_anchor_for_event(event))

        if adapter is not None:
            try:
                button_result = await adapter.send_slash_confirm(
                    chat_id=source.chat_id, title=title, message=message, session_key=session_key,
                    confirm_id=confirm_id, metadata=metadata,
                )
                if button_result and getattr(button_result, "success", False):
                    return None  # buttons rendered — no redundant text ack
                # P5(b): distinguish a connector egress DECLINE from a lane
                # failure. On a decline the connector refused this destination,
                # so returning `message` as the direct reply would deliver the
                # very content it refused, as text, to the same chat. Suppress
                # the fallback and tear down the registration — no card
                # rendered, so a later reply must not be captured as an answer
                # to an invisible prompt.
                #
                # Classify the STRUCTURED response (see _approval_send_outcome):
                # a code-only decline has no marker colon in its rendered text,
                # and an ambiguous result must not be treated as a definite
                # refusal.
                from gateway.relay.egress import declined_send

                _confirm_err = getattr(button_result, "error", None)
                if declined_send(button_result):
                    logger.warning(
                        "slash-confirm DECLINED by the connector's egress "
                        "guard for %s on %s — suppressing the text fallback: %s",
                        command, source.platform, _confirm_err,
                    )
                    _slash_confirm_mod.clear(session_key)
                    return None
            except Exception as exc:
                logger.debug("send_slash_confirm failed for %s on %s: %s", command, source.platform, exc)
        # Text fallback — the prompt message itself is the direct reply.
        return message

    def _read_user_config(self) -> dict[str, Any]:
        """Raw config.yaml for gate lookups that must see on-disk changes without a restart."""
        try:
            from hermes_cli.config import load_config
            cfg = load_config()
        except Exception:
            return {}
        return cfg if isinstance(cfg, dict) else {}
