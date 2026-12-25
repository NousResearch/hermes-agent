"""``/stop``, ``/new`` and ``/reset`` reaching a busy session (``BasePlatformAdapter``).

The command bypasses the active-session guard, so it runs inline under a command guard of its own.
The adapter cancels the session's task only on the runner's verdict: its stop/reset handlers run
past admission and slash access and mark the event (``MessageEvent.accept_interrupt``). A refused
sender in a shared session must not abort another user's turn or drop their held input (#136759).
An adapter with no authorization check registered has no verdict to wait for and always cancels.
Cancelling waits for the session task, and for the whole of a worker it settles via ``run_to_completion``.
"""
import asyncio
import logging
import weakref

logger = logging.getLogger(__name__)

# Command guard -> the guard it replaced (kept while anything still refers to it), and the commands
# still in flight. A refusal hands the session to the nearest earlier command still in flight, which
# settles it itself, else to the owner's guard under the finished ones: never to a settled command's.
_replaced_guard: "weakref.WeakKeyDictionary[asyncio.Event, asyncio.Event | None]" = weakref.WeakKeyDictionary()
_in_flight: "weakref.WeakSet[asyncio.Event]" = weakref.WeakSet()
# Session tasks awaiting a worker thread that cancellation cannot stop (see ``run_to_completion``).
_settling: weakref.WeakSet = weakref.WeakSet()


def settling(task) -> bool:
    """True while *task* is inside ``run_to_completion``: it owns the chat until its worker returns."""
    return task in _settling


async def run_to_completion(fn, /, *args, **kwargs):
    """Run blocking ``fn`` on a worker thread from the chat's session task, keeping that task alive, and so
    the chat reserved, until the worker returns. A cancelled ``to_thread`` await ends at once while the
    thread keeps writing: a queued message would start on a half-done effect (#175960). Every cancellation,
    a repeated /stop included, is held until the worker settles, then re-raised."""
    task = asyncio.current_task()
    worker = asyncio.ensure_future(asyncio.to_thread(fn, *args, **kwargs))
    cancelled = False
    _settling.add(task)
    try:
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                cancelled = True
    finally:
        _settling.discard(task)
    if cancelled:
        raise asyncio.CancelledError
    return worker.result()


async def cancel_session_processing(adapter, session_key: str, *, release_guard: bool, discard_pending: bool) -> None:
    """Cancel in-flight processing for one session. ``release_guard=False`` keeps the guard so reset-like
    commands finish atomically. The await is bounded (5 s) so a wedged ``finally`` can't stall, except for a
    task still settling a worker (``run_to_completion``): that one stays the registered owner and is awaited
    in full, so the chat is not released early and a repeated /stop finds it and waits as well."""
    adapter._requeue_counts.pop(session_key, None)
    task = adapter._session_tasks.get(session_key)
    if not (held := settling(task)):
        adapter._session_tasks.pop(session_key, None)
    if task is not None and not task.done():
        logger.debug("[%s] Cancelling active processing for session %s", adapter.name, session_key)
        adapter._expected_cancelled_tasks.add(task)
        task.cancel()
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=None if held else 5.0)
        except asyncio.CancelledError:
            if held and not task.done():
                raise  # this caller was cancelled (shutdown): the settling owner keeps the chat
        except TimeoutError:
            logger.warning("[%s] Cancelled task for %s did not exit within 5s; "
                           "unblocking dispatch and letting the task unwind in the background",
                           adapter.name, session_key)
        except Exception:
            logger.debug("[%s] Session cancellation raised while unwinding %s", adapter.name,
                         session_key, exc_info=True)
    if held and adapter._session_tasks.get(session_key) is task:
        adapter._session_tasks.pop(session_key, None)
    if discard_pending:
        adapter._pending_messages.pop(session_key, None)
        adapter._discard_text_debounce(session_key)
    if release_guard:
        adapter._release_session_guard(session_key)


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


async def dispatch_active_session_command(adapter, event, session_key: str, cmd: str) -> None:
    """Reply, then cancel + drain if accepted; refused, the owner's turn and held input stay."""
    logger.debug("[%s] Command '/%s' bypassing active-session guard for %s", adapter.name, cmd, session_key)
    current_guard = adapter._active_sessions.get(session_key)
    command_guard = adapter._active_sessions[session_key] = asyncio.Event()
    _replaced_guard[command_guard] = current_guard
    _in_flight.add(command_guard)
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
        _in_flight.discard(command_guard)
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
