"""``/stop``, ``/new`` and ``/reset`` reaching a busy session (``BasePlatformAdapter``).

The command bypasses the active-session guard, so it runs inline under a command guard of its own.
The adapter cancels the session's task only on the runner's verdict: its stop/reset handlers run
past admission and slash access and mark the event (``MessageEvent.accept_interrupt``). A refused
sender in a shared session must not abort another user's turn or drop their held input (#136759).
An adapter with no authorization check registered has no verdict to wait for and always cancels.

Also guards the shared text batch: a slash command must not be newline-joined behind earlier
text, which would hide it from ``get_command()`` and silently discard it (#162716).
"""
import asyncio
import logging
import weakref

logger = logging.getLogger(__name__)

# Command guard -> the guard it replaced (kept while anything still refers to it), and the commands
# still in flight. A refusal hands the session to the nearest earlier command still in flight, which
# settles it itself, else to the owner's guard under the finished ones: never to a settled command's.
_replaced_guard: "weakref.WeakKeyDictionary[asyncio.Event, asyncio.Event | None]" = weakref.WeakKeyDictionary()
_in_flight: "weakref.WeakKeyDictionary[asyncio.Event, object]" = weakref.WeakKeyDictionary()  # -> the command's event


def guard_under_commands(guard):
    """The guard under every command guard, settled or still in flight: a processing task that first runs
    while a command is replying belongs to the guard it was scheduled under, which a refusal hands back."""
    while guard in _replaced_guard:
        guard = _replaced_guard[guard]
    return guard


def command_in_flight(guard) -> bool:
    """True while *guard* is a command still replying: its own restore settles the session, so a
    stale-lock heal must not clear it (and drop the finished owner's held input) underneath it."""
    return guard in _in_flight


def interrupts_turn(guard, current_run: bool) -> bool:
    """True when the session's *guard* tells a turn to stop. An accepted command has ended the turn before it, whose run
    is then no longer the current one: while it replies its guard stops that turn, never the current one (#176036)."""
    if guard is None or not guard.is_set():
        return False
    return not (current_run and getattr(_in_flight.get(guard), "_interrupt_accepted", False) is True)


async def dispatch_active_session_command(adapter, event, session_key: str, cmd: str) -> None:
    """Reply, then cancel + drain if accepted; refused, the owner's turn and held input stay."""
    logger.debug("[%s] Command '/%s' bypassing active-session guard for %s", adapter.name, cmd, session_key)
    current_guard = adapter._active_sessions.get(session_key)
    command_guard = adapter._active_sessions[session_key] = asyncio.Event()
    _replaced_guard[command_guard] = current_guard
    _in_flight[command_guard] = event
    if (held := adapter._text_debounce_store().pop(session_key, None)) is not None:
        held.cancel_timer()
    cancelled = False
    try:
        await adapter._dispatch_inline_reply(event, log_cmd=cmd)
        if adapter._authorization_check is None or getattr(event, "_interrupt_accepted", False) is True:
            adapter._discard_text_debounce(session_key)  # adapter-held media too (Telegram, #81370)
            await adapter.cancel_session_processing(session_key, release_guard=False, discard_pending=False)
            cancelled = True
    finally:
        _in_flight.pop(command_guard, None)
        if not cancelled:
            while current_guard in _replaced_guard and current_guard not in _in_flight:
                current_guard = _replaced_guard[current_guard]
            await _restore_after_refused_command(adapter, session_key, command_guard, current_guard, held)
    if cancelled:
        await adapter._drain_pending_after_session_command(session_key, command_guard)


async def _restore_after_refused_command(adapter, session_key, command_guard, current_guard, held) -> None:
    """Hand the session back as the command found it: a still-running owner gets its guard back and
    drains the held text itself; an owner that finished during the reply left nobody to drain it,
    so it runs now instead of waiting in the pending slot for the next stale-lock heal to drop it."""
    if held is not None:
        adapter._text_debounce_store()[session_key] = held
    if adapter._active_sessions.get(session_key) is not command_guard:
        await adapter._flush_text_debounce_now(session_key)  # a newer owner took the session; it drains
        return
    if (current_guard is not None and session_key in adapter._session_tasks
            and not adapter._session_task_is_stale(session_key)):
        adapter._active_sessions[session_key] = current_guard
        await adapter._flush_text_debounce_now(session_key)
        return
    await adapter._drain_pending_after_session_command(session_key, command_guard)


def dispatch_command_without_batching(adapter, event) -> bool:
    """Return True when *event* is a slash command taken out of the text batch.

    ``_enqueue_text_event`` newline-joins rapid chunks; a command merged behind
    earlier text loses its leading slash, so ``get_command()`` returns None and
    the active-session bypass never fires — the command is silently discarded
    (#162716). Flush the pending batch first so text-then-command order survives,
    then dispatch the command as its own event.
    """
    if not event.is_command():
        return False
    key = adapter._text_batch_key(event)
    prior_task = adapter._pending_text_batch_tasks.pop(key, None)
    if prior_task is not None and not prior_task.done():
        prior_task.cancel()
    pending = adapter._pop_text_batch(key)

    async def _dispatch() -> None:
        try:
            if prior_task is not None:
                try:
                    await asyncio.shield(prior_task)  # let an in-flight batch settle first
                except asyncio.CancelledError:
                    pass
            if pending is not None:
                await asyncio.shield(adapter._dispatch_text_batch(pending))
            await asyncio.shield(adapter._dispatch_text_batch(event))
        except asyncio.CancelledError:
            pass

    task = asyncio.create_task(_dispatch())
    background = getattr(adapter, "_background_tasks", None)
    if background is None:
        background = adapter._background_tasks = set()
    background.add(task)

    def _settle(done: asyncio.Task) -> None:
        background.discard(done)
        if not done.cancelled():
            exc = done.exception()
            if exc is not None:
                logger.warning("[%s] Command dispatch failed: %s", getattr(adapter, "name", "?"), exc, exc_info=exc)

    task.add_done_callback(_settle)
    return True
