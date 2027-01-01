"""``/stop``, ``/new`` and ``/reset`` reaching a busy session (``BasePlatformAdapter``).

The command bypasses the active-session guard, so it runs inline under a command guard of its own.
The adapter cancels the session's task only on the runner's verdict: its stop/reset handlers run
past admission and slash access and mark the event (``MessageEvent.accept_interrupt``). A refused
sender in a shared session must not abort another user's turn or drop their held input (#136759).
An adapter with no authorization check registered has no verdict to wait for and always cancels.

Also keeps slash commands out of the shared text batch (``_enqueue_text_event``), on every adapter.
"""
import asyncio
import copy
import logging
import weakref

from gateway.platforms.event import shared_sender_suffix, text_batch_slot
from hermes_cli.commands import is_interrupt_then_dispatch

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
    """True when *event* is a slash command, which runs at once as its own event: joined behind earlier
    text it would lose its leading slash and never run, and joined ahead of later text it would swallow
    it (#162716). Text already held keeps its own timer. A command as long as ``_COMMAND_PASTE_LEN`` may
    be the first piece of a longer paste, so it opens a batch of its own for the pieces that follow."""
    if not event.get_command():
        return False
    if len(event.text or "") >= (adapter._COMMAND_PASTE_LEN or adapter._SPLIT_THRESHOLD):
        _close_text_batch(adapter, event)
        return False
    close_text_batch_at_stop(adapter, event)
    task = asyncio.create_task(adapter._dispatch_text_batch(event))
    background = adapter.__dict__.setdefault("_background_tasks", set())
    background.add(task)
    task.add_done_callback(background.discard)
    return True


def close_text_batch_at_stop(adapter, event) -> None:
    """``/stop``, ``/new`` or ``/reset`` arrived: text its sender sends from now on starts a new batch, so
    an accepted command can drop what came before it and keep what comes after. Drops nothing itself."""
    if is_interrupt_then_dispatch(event.get_command()):
        _close_text_batch(adapter, event)


def _close_text_batch(adapter, event) -> None:
    """Move the sender's held text to a slot no later text can join, under a fresh flush timer."""
    pending, tasks = adapter._pending_text_batches, adapter._pending_text_batch_tasks
    if not pending:
        return
    key = text_batch_slot(pending, adapter._text_batch_key(copy.copy(event)), event)
    held = pending.get(key)
    if held is None or held._received_at > event._received_at:
        return
    _take_text_batch(adapter, key)
    closed = (key if isinstance(key, str) else key[0], f"{shared_sender_suffix(event)}:before:{event._received_at}")
    pending[closed] = held
    tasks[closed] = asyncio.create_task(adapter._flush_text_batch(closed))


def drop_text_sent_before(adapter, event) -> None:
    """An accepted ``/stop``, ``/new`` or ``/reset`` drops its own sender's text still waiting for its quiet
    period, so it never becomes a turn after the command. Other members' text and later text stay."""
    if not getattr(adapter, "_pending_text_batches", None):
        return
    key, sender = adapter._text_batch_key(copy.copy(event)), shared_sender_suffix(event)
    for slot, held in list(adapter._pending_text_batches.items()):
        if ((slot if isinstance(slot, str) else slot[0]) == key and shared_sender_suffix(held) == sender
                and held._received_at <= event._received_at):
            _take_text_batch(adapter, slot)
            logger.info("[%s] Dropped held text (%d chars) sent before /%s", adapter.name,
                        len(held.text or ""), event.get_command())


def _take_text_batch(adapter, slot) -> None:
    adapter._pending_text_batches.pop(slot, None)
    task = adapter._pending_text_batch_tasks.pop(slot, None)
    if task is not None and not task.done():
        task.cancel()
