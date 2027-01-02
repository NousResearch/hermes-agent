"""Busy same-sender bursts become one shared-runtime admission.

Main merged a busy photo burst into the pending slot and debounced queue-mode text from one sender
(``BasePlatformAdapter._queue_text_debounce``) so a thought split over two messages ran as one
turn. The authority FIFO admits each input as it arrives, so the burst is held here for main's
bounded window first, then committed once through ``dispatch_shared_busy``. Every absorbed caller
returns only after that commit, with its acceptance copied from it (committed before ACK), and
input that arrives later never commits before the burst. An adapter declaring
``serial_receive_loop`` (Signal, IRC, ...) delivers a chat's next input only after this returns, and
returning triggers no acknowledgement, so its caller returns once the input is held, as main
returned once merged. Its reader still never runs ahead of what it returned on: a chat holds at
most one uncommitted burst (the next one waits for that commit, main's backpressure), and a
command first waits until every earlier input of that reader has committed (``burst_gate``).
"""
import asyncio
from dataclasses import dataclass, field
from functools import partial
import logging
import time

from gateway.platforms.event import MessageEvent, MessageType
from hermes_cli.observability.shared_metrics_busy import note_busy_merged, settle_busy_arrival, stamp_busy_arrival

logger = logging.getLogger(__name__)


@dataclass(eq=False)
class _Burst:
    head: MessageEvent
    done: asyncio.Future
    first_ts: float
    last_ts: float
    timer: asyncio.Task | None = None
    commit: asyncio.Task | None = None
    absorbed: list = field(default_factory=list)


def _kind(adapter, event):
    if event.message_type == MessageType.PHOTO and not event.internal:
        return 'photo'
    return 'text' if adapter._is_queue_text_debounce_candidate(event) else None


def _state(adapter, name):
    return adapter.__dict__.setdefault(name, {})


def _serial(adapter):
    return getattr(adapter, 'serial_receive_loop', False)


def holds_busy_burst(adapter, session_key):
    """A burst is held or committing: later input for the route must queue behind it."""
    return any(session_key in adapter.__dict__.get(name, ()) for name in ('_shared_bursts', '_shared_burst_commits'))


async def burst_gate(adapter, event, session_key):
    """``handle_message``'s entry check. True: a held or committing burst owns the route, so this
    shared-runtime input must queue behind it. A command on a serial reader first waits for every
    input that reader already returned on, as main's reader reached it only after their commits:
    every held burst commits now, and every pending commit lands before the command runs. That
    includes the chat's own burst under /stop, /new and /reset: the sender is not authorized yet,
    so an accepted command cancels the queued row (``_hm_stop_owner_turn``), a refused one keeps it."""
    if adapter._shared_runtime_owns_input(event):
        return holds_busy_burst(adapter, session_key)
    if event.get_command() and _serial(adapter):
        for key, burst in list(adapter.__dict__.get('_shared_bursts', {}).items()):
            _flush(adapter, key, burst)
        if pending := list(adapter.__dict__.get('_shared_burst_commits', {}).values()):
            await asyncio.wait(pending)
        if held := list(adapter.__dict__.get('_uncommitted_inputs', ())):
            await asyncio.wait(held)  # a non-burst input released behind an earlier one, not durable yet
    return False


async def dispatch_busy_burst(adapter, event, session_key):
    """``dispatch_shared_busy`` for one busy input, merging a same-sender PHOTO+PHOTO or
    queue-mode TEXT+TEXT burst first."""
    from gateway.platforms.base import merge_pending_message_event
    from gateway.session_ingress import dispatch_shared_busy
    stamp_busy_arrival(adapter, event)
    kind, bursts = _kind(adapter, event), _state(adapter, '_shared_bursts')
    while (burst := bursts.get(session_key)) is not None:
        if kind is not None and kind == _kind(adapter, burst.head) and adapter._can_merge_text_debounce_events(
                burst.head, event):
            merge_pending_message_event({session_key: burst.head}, session_key, event, merge_text=kind == 'text')
            burst.absorbed.append(event)
            note_busy_merged(burst.head, event)
            burst.last_ts = time.monotonic()
            _arm(adapter, session_key, burst)
            return await _accepted(adapter, burst, event)
        # A different sender, kind or quote: the held burst commits first. Its commit is now the route's
        # tail, and this input takes its place behind it NOW, before anything is awaited, so a later
        # arrival cannot start a burst that commits ahead of this one.
        _flush(adapter, session_key, burst)
    previous = _state(adapter, '_shared_burst_commits').get(session_key)
    if kind is not None and previous is not None and not previous.done() and _serial(adapter):
        await asyncio.wait({previous})  # one uncommitted burst per chat: the reader waits, as on main
        return await dispatch_busy_burst(adapter, event, session_key)  # a burst may have started meanwhile
    if kind is None:
        if previous is not None:
            await asyncio.wait({previous})
        # A polling transport needs a settled disposition before retiring its
        # input. A place behind a media capture is not yet a committed row.
        if getattr(adapter, "wait_for_gateway_admission", False) is True:
            return await dispatch_shared_busy(adapter, event, session_key, durable=True)
        return await dispatch_shared_busy(adapter, event, session_key)
    now = time.monotonic()
    burst = bursts[session_key] = _Burst(event, asyncio.get_running_loop().create_future(), now, now)
    _arm(adapter, session_key, burst)
    return await _accepted(adapter, burst, event)


async def _accepted(adapter, burst, event):
    if _serial(adapter):
        return  # waiting out the hold window here would keep the burst's next input unread
    await asyncio.shield(burst.done)  # raises the merged admission's own refusal
    if burst.head._gateway_accepted:
        event._gateway_accept()
    elif reason := getattr(burst.head, "_gateway_drop_reason", None):
        event._gateway_drop(reason)


def _track(adapter, task):
    adapter._background_tasks.add(task)
    task.add_done_callback(adapter._background_tasks.discard)
    return task


def send_beside_reader(adapter, session_key, send):
    """Send a busy-path notice (coroutine *send*) without holding a serial reader: WeCom and SimpleX
    confirm a send on the socket that reader reads, so waiting for it there stops every chat until the
    send times out, and repeats the notice (#167762). Notices of a chat keep their order, and its next
    turn starts only after them (``busy_notices_sent``), so an answer never overtakes one."""
    notices = _state(adapter, '_busy_notices')
    previous = notices.get(session_key)

    async def run():
        if previous is not None:
            await asyncio.wait({previous})
        try:
            await send
        except Exception:
            logger.warning('[%s] Busy notice for %s was not sent', adapter.name, session_key, exc_info=True)
    task = notices[session_key] = _track(adapter, asyncio.create_task(run()))
    task.add_done_callback(lambda done: notices.get(session_key) is done and notices.pop(session_key))


async def busy_notices_sent(adapter, session_key):
    notice = getattr(adapter, '__dict__', {}).get('_busy_notices', {}).get(session_key)
    if notice is not None:
        await asyncio.wait({notice})


def _arm(adapter, session_key, burst):
    if burst.timer is not None:
        burst.timer.cancel()
    delay = max(0.0, min(burst.last_ts + adapter._busy_text_debounce_seconds,
                         burst.first_ts + adapter._busy_text_hard_cap_seconds) - time.monotonic())

    async def fire():
        await asyncio.sleep(delay)
        await asyncio.shield(_flush(adapter, session_key, burst))
    burst.timer = _track(adapter, asyncio.create_task(fire()))


def _flush(adapter, session_key, burst):
    """Start committing ``burst`` (once), after any earlier commit for the route."""
    if burst.commit is None:
        bursts, tails = _state(adapter, '_shared_bursts'), _state(adapter, '_shared_burst_commits')
        if bursts.get(session_key) is burst:
            del bursts[session_key]
        if burst.timer is not asyncio.current_task():
            burst.timer.cancel()
        burst.commit = tails[session_key] = _track(adapter, asyncio.create_task(
            _commit(adapter, session_key, burst, tails.get(session_key))))
        burst.commit.add_done_callback(lambda task: tails.get(session_key) is task and tails.pop(session_key))
        burst.commit.add_done_callback(partial(_settle, burst))
    return burst.commit


async def _commit(adapter, session_key, burst, previous):
    from gateway.session_ingress import dispatch_shared_busy
    if previous is not None:
        await asyncio.wait({previous})
    try:
        # Durable: this task is what the chat's next burst, a command barrier and /restart wait on, so
        # it ends once the row is committed, not when its FIFO position is fixed behind a capture.
        await dispatch_shared_busy(adapter, burst.head, session_key, durable=True)
    except Exception:
        if not _serial(adapter):
            raise  # every absorbed caller sees it (``_settle``)
        # No caller waits on a serial reader's burst: log it as its receive loop would have.
        logger.exception('[%s] Busy burst for %s was not queued', adapter.name, session_key)


def _settle(burst, task):
    """Every absorbed caller sees the merged admission's outcome, refusal or cancellation."""
    if burst.done.done():
        return
    if task.cancelled():
        burst.done.cancel()
    elif task.exception() is not None:
        burst.done.set_exception(task.exception())
    else:
        burst.done.set_result(None)


def _undurable(adapter):
    """Inputs the reader already returned on that are not committed yet: held bursts, burst commits
    and busy inputs released before their commit (``session_ingress._hold_until_committed``)."""
    pending = [burst.done for burst in adapter.__dict__.get('_shared_bursts', {}).values()]
    pending += [*adapter.__dict__.get('_shared_burst_commits', {}).values(),
                *adapter.__dict__.get('_uncommitted_inputs', ())]
    return [future for future in pending if not future.done()]


async def when_returned_inputs_durable(adapter, persist):
    """Run ``persist()`` once every input a serial reader returned on is committed: a reader that
    saves its own receive cursor after the call returns (Buzz) must not advance it past a held burst,
    or a restart in the hold window loses it. Inline when nothing is pending; otherwise one tracked
    task per adapter, so the reader reads on (a lost cursor write only replays inputs admission
    already holds). ``persist`` carries the cursor as of this call; while that task waits, a newer
    call replaces it, and the task picks the newest in the same step that saw nothing pending, so
    an input that arrives during the write's I/O is never in it."""
    if getattr(adapter, '_durable_persist', None) is not None:
        adapter._durable_persist = persist
        return
    if not _undurable(adapter):
        await persist()
        return
    adapter._durable_persist = persist

    async def later():
        try:
            while pending := _undurable(adapter):
                await asyncio.wait(pending)
        finally:
            latest = adapter.__dict__.pop('_durable_persist', None)
        await latest()
    _track(adapter, asyncio.create_task(later()))


def fence_held_burst(adapter, session_key, epoch):
    """A reset may still be awaiting confirmation when the timer starts admission.
    Keep the old epoch on that input; Cancel leaves the epoch unchanged.
    """
    burst = adapter.__dict__.get('_shared_bursts', {}).get(session_key)
    if burst is not None:
        burst.head._burst_stop_epoch = epoch


def discard_busy_burst(adapter, session_key):
    """``/stop`` / ``/new`` drop a held burst as main dropped its debounce buffer; nothing was ACKed,
    and nothing of it stays retryable: the discarded input is terminal for every waiter."""
    burst = adapter.__dict__.get('_shared_bursts', {}).pop(session_key, None)
    if burst is not None:
        burst.timer.cancel()
        burst.head._gateway_drop("stopped")  # before the wake: head and absorbed followers share it
        settle_busy_arrival(burst.head, discarded=True)
        burst.done.done() or burst.done.set_result(None)
