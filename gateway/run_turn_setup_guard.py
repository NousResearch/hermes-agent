"""The pre-agent setup guard (#138358) and durable active-turn marker lifecycle helpers: session
resolve, turn prepare and ``agent:start`` hooks run before the inactivity watchdog exists, so a
hang there held the turn's slot (and the session's durable FIFO behind it) forever. The guard
bounds that phase and lets /stop or /new end it; the marker helpers coordinate cancel-safe active
turn writes and bounded, deduplicated durable CAS cleanup so a wedged writer never blocks release.

It runs on the turn's own task, so ContextVars set during prepare stay visible to the agent run.
Ending setup cancels that task and converts the cancellation at the guard, so the turn returns
normally: its finally blocks release the slot, lease and marker, and a FIFO drain awaiting it
settles the admission and moves on.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import traceback
import uuid
from collections.abc import Callable, Coroutine
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from typing import Any, Literal, Optional

from agent.i18n import t
from agent.stream_diag import turn_trace_begin, turn_trace_mark
from agent.turn_facade_lease import STOPPED_BEFORE_START
from gateway.bot_peer_notices import automatic_notices_allowed, mark_public_followup, public_failure_notice
from gateway.config import Platform
from gateway.delivery_ledger import relay_turn_route
from gateway.turn_setup_io import run_store_setup

logger = logging.getLogger("gateway.run")

_TIMEOUT = "timeout"
_STOPPED = "stopped"
# A /stop or /new gives setup this long to reach the agent, where the Stop is delivered as for any
# running turn (the authority latches it for adoption, and a moved route drops the claim). Only a
# setup still running past it, the wedge, is cancelled.
STOP_GRACE_S = 3.0


class PreagentSetupStopped(Exception):
    """/stop or /new ended the turn while it was still in setup. ``notice`` is the turn's own reply
    when the Stop's reply could not tell the user (a Stop latched for a claim it never saw)."""

    def __init__(self, notice: Optional[str] = None):
        super().__init__(notice)
        self.notice = notice


def end_if_stopped(runner, event, quick_key: str, run_generation: int) -> None:
    """Setup's last step: a turn /stop or /new already ended never builds an agent. Either the Stop
    invalidated this run generation (its reply said the turn was stopped), or the session authority
    latched it for this exact claim before the turn existed here (its reply saw no active task), which
    the agent would only obey after it was built."""
    # /stop and /new only ever advance the monotonic generation: a key that never claimed one
    # (current 0) is not stopped, only one a newer claim or invalidation moved past.
    if quick_key and runner._current_session_run_generation(quick_key) > int(run_generation):
        raise PreagentSetupStopped
    claim = getattr(event, "_claimed_owner", None)
    if claim is None:
        return
    from gateway.session_authorities import active_authority
    authority = active_authority(runner)
    if authority is not None and authority.pending_stops.get(claim[0]) == claim[1]:
        raise PreagentSetupStopped(STOPPED_BEFORE_START)


class PreagentSetupTimeout(Exception):
    """Setup outlived ``HERMES_AGENT_TIMEOUT``. Not a ``TimeoutError``: setup's own timeouts (the
    turn lease's ``TurnLeaseTimeoutError``) must still reach the caller that answers them."""


@asynccontextmanager
async def preagent_setup_guard(runner, session_key: str):
    """Bound setup by ``HERMES_AGENT_TIMEOUT`` (``agent.gateway_timeout``; ``<= 0`` = unbounded) and
    publish a stop handle on the turn slot. Raises ``PreagentSetupTimeout`` past the deadline and
    ``PreagentSetupStopped`` after ``cancel_preagent_setup``."""
    from gateway.run import _dump_wedged_turn_stacks, _float_env
    delay = _float_env("HERMES_AGENT_TIMEOUT", 1800)
    task = asyncio.current_task()
    turn = runner._session_state(session_key).turn
    reason = None
    active = True

    def _end(why: str) -> bool:
        nonlocal reason
        if not active or reason is not None or task is None or task.done():
            return False  # never cancels the agent run that follows setup on this task
        reason = why
        task.cancel()
        return True

    def _fire() -> None:
        try:
            frames = task.get_stack(limit=25) if task is not None else []
            stack = "".join(traceback.format_stack(frames[-1])) if frames else ""
            logger.error(
                "Pre-agent setup timed out for %s after %.0fs (HERMES_AGENT_TIMEOUT / "
                "agent.gateway_timeout); cancelling the wedged turn:\n%s",
                session_key, delay, stack or "<no asyncio stack>",
            )
            _dump_wedged_turn_stacks(session_key)
        except Exception:
            logger.error("Pre-agent setup timed out for %s after %.0fs; stack dump failed",
                         session_key, delay, exc_info=True)
        _end(_TIMEOUT)

    handle = asyncio.get_running_loop().call_later(delay, _fire) if delay > 0 else None
    def stop() -> bool:
        return _end(_STOPPED)

    turn.setup_stop = stop
    try:
        try:
            yield
        except asyncio.CancelledError:
            if reason is None or (task is not None and task.cancelling() > 1):
                raise  # a real cancellation (shutdown, the drain's) is never swallowed
        if reason is not None:
            # Also when setup swallowed the cancel and finished: the turn was ended either way, and
            # the pending cancel request must not outlive it on this (possibly the drain's) task.
            if task is not None:
                task.uncancel()
            if reason == _TIMEOUT:
                raise PreagentSetupTimeout from None
            raise PreagentSetupStopped from None
    finally:
        active = False
        if handle is not None:
            handle.cancel()
        if turn.setup_stop is stop:
            turn.setup_stop = None


def cancel_preagent_setup(runner, session_key: str) -> bool:
    """End the session's turn if it is still in setup ``STOP_GRACE_S`` from now (no agent ran yet).
    True when a turn was in setup."""
    peek = getattr(runner, "_peek_session_state", None)
    state = peek(session_key) if peek is not None else None
    stop = state.turn.setup_stop if state is not None else None
    if stop is None:
        return False

    def _cancel() -> None:
        if stop():
            logger.info("Cancelled pre-agent setup for session %s", session_key)

    asyncio.get_running_loop().call_later(STOP_GRACE_S, _cancel)
    return True


async def run_preagent_setup(runner, event, source, quick_key: str, run_generation: int) -> tuple[Optional[tuple], Any]:
    """Session resolve, turn prepare and ``agent:start`` under the guard. ``(setup, None)`` to run
    the agent, setup = ``(source, session_entry, session_key, prepared, env_tokens, hook_ctx,
    (channel_prompt, turn_source))``, hook_ctx None for a heartbeat whose owner moved meanwhile;
    ``(None, reply)`` when the turn ends here. A deadline ends it with a visible resend notice, so
    a person's message is never dropped silently; a /stop or /new answers for itself."""
    turn_trace_begin("inbound")  # the turn's own task: the trace rides into the agent run
    event._setup_ended = False
    session_entry = session_id = None
    mark_public_followup(event, runner._delivery_adapter_for(source))
    try:
        async with preagent_setup_guard(runner, quick_key):
            resolved = await runner._hmwa_resolve_session(event, source)
            if resolved is None:
                return None, None
            source, session_entry, session_key = resolved
            session_id = session_entry.session_id  # the conversation it was sent to: /new moves the entry
            turn_trace_mark("resolved")
            prepared, env_tokens = await runner._hmwa_prepare_turn(
                event, source, session_entry, session_key, quick_key, run_generation,
            )
            if not isinstance(prepared, runner._PreparedTurn):
                return None, (prepared and public_failure_notice(event)) or prepared
            hook_ctx = {
                "platform": source.platform.value if source.platform else "",
                "user_id": source.user_id,
                "chat_id": source.chat_id or "",
                "thread_id": str(source.thread_id) if getattr(source, "thread_id", None) else "",
                "chat_type": getattr(source, "chat_type", "") or "",
                "session_id": session_entry.session_id,
                "message": prepared.message_text[:500],
            }
            await runner.hooks.emit("agent:start", hook_ctx)
            from gateway.run_heartbeat_acceptance import heartbeat_owner_is_current
            if not heartbeat_owner_is_current(runner, event, session_key):
                return (source, session_entry, session_key, prepared, env_tokens, None, None), None
            from gateway.run_loop_acceptance import loop_tick_is_current
            if not await loop_tick_is_current(runner, event, session_entry.session_id):
                return (source, session_entry, session_key, prepared, env_tokens, None, None), None
            channel = runner._pinned_channel_inputs(  # internal/synthetic reuse pins
                session_key, event.channel_prompt, source,
                internal=event.internal or getattr(event, "inherit_channel_pin", False))
            if not event.internal:
                # Persist the coherent context+channel pair before execution: a crash during the
                # human turn may be followed by an internal startup-resume on the next process.
                await runner._persist_prompt_pins(session_key, session_entry.session_id)
            end_if_stopped(runner, event, quick_key, run_generation)
            turn_trace_mark("prepared")
    except (PreagentSetupTimeout, PreagentSetupStopped) as ended:
        # Cancellation doesn't end a session-store worker. Hooks may finish a loop tick
        # with an already resolved entry, but must never wait for that worker again.
        event._setup_ended = True
        event._ended_setup_entry = session_entry
        runner._clear_session_env([])  # prepare may have bound them before the hang
        from gateway.session_results import execution_result, record_unexecuted_failure
        if isinstance(ended, PreagentSetupStopped):
            captured = execution_result.get()
            if captured is not None:  # a claimed admission settles interrupted, as the Stop would have
                captured['result'] = {'final_response': '', 'messages': [], 'interrupted': True}
        else:
            # The turn never ran: a failed result, so /goal never grades the resend notice as an
            # answer (``_turn_failed``) and the admission does not settle "completed".
            record_unexecuted_failure(t("gateway.busy.setup_timeout"))
        stopped = isinstance(ended, PreagentSetupStopped)
        if session_id:  # accepted, so it stays in the chat like a message stopped mid-reply
            await runner.hmwa_keep_message_of_ended_setup(
                event, session_id, STOPPED_BEFORE_START if stopped else t("gateway.busy.setup_timeout"), stopped=stopped)
        if stopped:
            # A local viewer's Stop has no reply of its own (a chat's /stop answers for itself).
            return None, ended.notice or (STOPPED_BEFORE_START if source.platform == Platform.LOCAL else None)
        if public := public_failure_notice(event):
            return None, public
        return None, (t("gateway.busy.setup_timeout") if automatic_notices_allowed(source) else None)
    return (source, session_entry, session_key, prepared, env_tokens, hook_ctx, channel), None


def pending_setup_busy_notice(runner, session_key: str, source) -> Optional[str]:
    """Visible busy ack for a follow-up queued behind a turn still in setup (the in-process busy
    path and the durable FIFO's admission alike). Fresh setup stays silent (the historical
    race-avoidance); past ``session_stall_timeout`` (0 disables) the user gets the same class of
    notice as a stalled running turn, debounced to one per 30 s. Never to a known bot peer."""
    import os
    import time
    from gateway.run import _AGENT_PENDING_SENTINEL, _float_env
    if (os.environ.get("HERMES_GATEWAY_BUSY_ACK_ENABLED", "true").lower() != "true"
            or not automatic_notices_allowed(source)):
        return None
    timeout = _float_env("HERMES_SESSION_STALL_TIMEOUT", 300)
    state = runner._peek_session_state(session_key)
    started = float(getattr(getattr(state, "turn", None), "started_ts", 0.0) or 0.0)
    if timeout <= 0 or state is None or not started or state.turn.agent is not _AGENT_PENDING_SENTINEL:
        return None
    now = time.time()
    age = now - started
    if age < timeout or now - float(state.turn.busy_ack_ts or 0.0) < 30:
        return None
    state.turn.busy_ack_ts = now
    return t("gateway.busy.setup_waiting", minutes=max(1, int(age // 60)))


TURN_MARKER_ATTRS = ("_gateway_active_turn_session_key", "_gateway_active_turn_token")


def drop_turn_marker_attrs(event: Any) -> None:
    """Remove durable active-turn marker attributes from *event* (if present)."""
    for attr in TURN_MARKER_ATTRS:
        with suppress(AttributeError):
            delattr(event, attr)


def signal_turn_marker_cancel(event: Any) -> None:
    """Signal any in-flight durable active-turn write for *event* to abort/compensate."""
    cancel = getattr(event, "_gateway_marker_cancel", None)
    if cancel is not None:
        cancel.set()


async def mark_durable_active_turn(
    runner: Any,
    event: Any,
    session_key: str,
    *,
    expected_session_id: Optional[str] = None,
) -> bool:
    """Persist active-turn ownership; pre-attach process-local attrs (never in payloads) for cancel-safe CAS."""
    if runner._reply_is_private(event):
        return False
    pending = uuid.uuid4().hex
    cancel = threading.Event()
    event._gateway_active_turn_session_key = session_key
    event._gateway_active_turn_token = pending
    event._gateway_marker_cancel = cancel
    token = None
    try:
        routing = relay_turn_route(getattr(event, "source", None))
        if routing is not None:
            token = await run_store_setup(
                runner, runner.async_session_store.mark_turn_active,
                session_key, token=pending, expected_session_id=expected_session_id,
                cancel_event=cancel, routing=routing,
            )
        else:
            token = await run_store_setup(
                runner, runner.async_session_store.mark_turn_active,
                session_key, token=pending, expected_session_id=expected_session_id, cancel_event=cancel,
            )
    except Exception as exc:
        logger.warning("Could not persist active-turn marker for %s: %s", session_key, exc, exc_info=True)
    except BaseException:
        cancel.set()
        raise
    finally:
        with suppress(AttributeError):
            delattr(event, "_gateway_marker_cancel")
    if token:
        event._gateway_active_turn_token = token
        if getattr(event, "_unsaved_touch", None) == session_key:
            event._unsaved_touch = None  # the marker row carried resolve's activity touch
        return True
    drop_turn_marker_attrs(event)
    return False


async def save_unsaved_touch(runner: Any, event: Any) -> None:
    """Persist resolve's activity touch for a turn that wrote no crash marker (private-reply lane,
    lost marker CAS): the same single-row save resolve used to make, and it raises like that one."""
    key = getattr(event, "_unsaved_touch", None)
    if key:
        event._unsaved_touch = None
        await run_store_setup(runner, runner.async_session_store._save_entry, key)


async def advance_durable_active_relay_turn(
    runner: Any, key: str, token: str, source: Any, follow_up: Any,
) -> bool:
    """Move an active relay recovery marker onto a queued follow-up turn's route."""
    try:
        routing = relay_turn_route(getattr(follow_up, "source", None))
        if routing is None and getattr(source, "delivered_via_upstream_relay", False) is not True:
            return True
        return await runner.async_session_store.advance_relay_turn(key, token, routing)
    except Exception:
        logger.warning("Could not move the relay recovery marker to the queued turn", exc_info=True)
        return False


def _active_turn_events(runner: Any, session_key: Optional[str]) -> tuple[Any, Any]:
    state = runner._peek_session_state(session_key) if session_key else None
    if state is None:
        return None, None
    return state.turn.event, state.turn.running_event()


async def rotate_durable_active_turn(
    runner: Any,
    session_key: Optional[str],
    private: bool,
    source: Any,
    follow_up: Any,
    pending: Optional[str],
) -> bool:
    """The durable active-turn marker judges the turn about to run in-band (*private*, the verdict
    on its resolved event *follow_up*, ``_follow_up_turn_event``), not the opener: a private
    follow-up drops it. A normal one never sets it: after a private turn the transcript's
    unanswered tail is that turn's input until the follow-up's own is stored, and a resume
    would answer it in the channel. An existing relay marker moves to the follow-up's
    sender and start time. The token stays on the opener, whose cleanup clears it.
    From here on the shutdown resume mark takes the same verdict (``_restart_resume_skipped``):
    the follow-up carries it, and the opener and the turn running now (a drained follow-up: the
    event shutdown reads) carry it for the gap until the follow-up runs, set before any await.
    A refused hand-off leaves their verdicts as they were: the public turn still runs.

    False when the follow-up must not run in-band now: it is private and the opener's marker
    may still stand (``_private_turn_may_start``), or a shutdown already under way may have
    marked the session for resume while the public opener ran, or the relay route write failed.
    It goes back to the queue head like one the recursion cap refuses; a fresh turn
    passes the same check again."""
    opener, running = _active_turn_events(runner, session_key)
    running_skipped = running is not None and runner._turn_resume_skipped(running)
    token = getattr(opener, "_gateway_active_turn_token", None)
    if session_key and token and not private and not running_skipped:
        if not await advance_durable_active_relay_turn(runner, session_key, token, source, follow_up):
            runner._requeue_at_depth_cap(session_key, source, follow_up, pending)
            return False
    if not (opener is not None and private and runner._draining and not running_skipped):
        held = [(event, getattr(event, "_no_restart_resume", False)) for event in (opener, running) if event is not None]
        skip_resume = private or running_skipped
        for event in (opener, running, follow_up):
            if event is not None:
                event._no_restart_resume = skip_resume
        if opener is None or not private or await runner._private_turn_may_start(session_key, opener):
            return True
        for event, verdict in held:
            event._no_restart_resume = verdict
    logger.info("Holding back a private-reply follow-up for session %s: a restart could resume its opener", session_key)
    runner._requeue_at_depth_cap(session_key, source, follow_up, pending)
    return False


# Bound how long /stop, /new, and turn finalizers wait on a tracked durable CAS cleanup task
# (registered in ``_background_tasks`` on creation) so a wedged SQLite writer holding the
# per-key write lock never blocks turn-slot or lease release.
DURABLE_CLEANUP_WAIT_S = 0.5
_DURABLE_CLEANUP_ATTEMPTS = 3


@dataclass(frozen=True)
class DurableCleanupKey:
    """Typed deduplication identity for an in-flight bounded durable CAS cleanup."""

    kind: Literal["stop", "token"]
    session_key: str
    expected_token: Optional[str] = None
    stop_target: Optional[Any] = None

    def covers(self, other: DurableCleanupKey) -> bool:
        """True when an in-flight task for *self* already satisfies *other*."""
        if self == other:
            return True
        if (
            self.session_key != other.session_key
            or not self.expected_token
            or self.expected_token != other.expected_token
        ):
            return False
        # A stop cleanup covers a token-only cleanup; a token-only cleanup covers a stop
        # cleanup only when the stop target does not also clear resume_pending.
        return other.kind == "token" or (
            self.kind == "token"
            and other.stop_target is not None
            and not other.stop_target.clear_resume
        )


def _pending_cleanup_map(runner: Any) -> dict[DurableCleanupKey, tuple[asyncio.Task[Any], list[bool]]]:
    pending = getattr(runner, "_pending_durable_cleanups", None)
    if not isinstance(pending, dict):
        pending = runner._pending_durable_cleanups = {}
    return pending


def schedule_durable_cleanup(
    runner: Any,
    dedup_key: DurableCleanupKey,
    attempt_fn: Callable[[], Coroutine[Any, Any, bool]],
    *,
    label: str = "active-turn marker",
) -> tuple[asyncio.Task[bool], list[bool]]:
    """Synchronously deduplicate and register a 3-attempt durable CAS cleanup task in
    ``runner._background_tasks`` so it is guaranteed to run even if the caller is cancelled
    during an earlier await (e.g. ``adapter.interrupt_session_activity``)."""
    pending = _pending_cleanup_map(runner)
    existing = pending.get(dedup_key)
    if existing is None:
        existing = next(
            (entry for key, entry in pending.items() if not entry[0].done() and key.covers(dedup_key)),
            None,
        )
    if existing is not None and not existing[0].done():
        return existing
    wedged = [False]

    async def _run_with_retries() -> bool:
        last_error: Optional[Exception] = None
        for attempt in range(1, _DURABLE_CLEANUP_ATTEMPTS + 1):
            try:
                return bool(await attempt_fn())
            except Exception as exc:
                last_error = exc
                if attempt < _DURABLE_CLEANUP_ATTEMPTS:
                    logger.debug(
                        "Retrying %s cleanup for %s (%d/%d): %s",
                        label, dedup_key.session_key, attempt, _DURABLE_CLEANUP_ATTEMPTS,
                        exc, exc_info=True,
                    )
        logger.warning(
            "Could not clear %s for %s after %d attempts: %s",
            label, dedup_key.session_key, _DURABLE_CLEANUP_ATTEMPTS, last_error,
        )
        return False

    task = asyncio.create_task(_run_with_retries())
    pending[dedup_key] = (task, wedged)
    runner._retain_background_task(task)

    def _on_done(done_task: asyncio.Task[Any]) -> None:
        if pending.get(dedup_key, (None, None))[0] is done_task:
            pending.pop(dedup_key, None)

    task.add_done_callback(_on_done)
    return task, wedged


async def await_bounded_durable_cleanup(
    task: asyncio.Task[bool], wedged: list[bool],
) -> tuple[bool, bool]:
    """Wait up to ``DURABLE_CLEANUP_WAIT_S`` on a scheduled cleanup task without cancelling it
    or letting direct background-task cancellation interrupt foreground slot/lease release."""
    if wedged[0]:
        return False, False
    current = asyncio.current_task()
    entry_cancelling = current.cancelling() if current is not None else 0
    try:
        result = await asyncio.wait_for(asyncio.shield(task), timeout=DURABLE_CLEANUP_WAIT_S)
        return True, bool(result)
    except TimeoutError:
        wedged[0] = True
        return False, False
    except asyncio.CancelledError:
        # Direct cancellation of the tracked background task (e.g. shutdown sweep) must not
        # interrupt foreground slot/lease release even when the caller is already unwinding a
        # prior cancellation; re-raise only if a NEW cancellation hit our caller during the await.
        if current is not None and current.cancelling() > entry_cancelling:
            raise
        return False, False


async def run_bounded_durable_cleanup(
    runner: Any,
    dedup_key: DurableCleanupKey,
    attempt_fn: Callable[[], Coroutine[Any, Any, bool]],
    *,
    label: str = "active-turn marker",
) -> tuple[bool, bool]:
    """Schedule and bounded-await a 3-attempt durable CAS cleanup task."""
    task, wedged = schedule_durable_cleanup(runner, dedup_key, attempt_fn, label=label)
    return await await_bounded_durable_cleanup(task, wedged)
