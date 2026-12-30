"""Opted-in idle admission wait for polling transports (``BasePlatformAdapter.handle_message``).

A transport that retires an input on ``gateway_status == "ACK"`` (a webhook or poller) sets
``wait_for_gateway_admission = True``. Its idle input must then settle on what actually owns the
input, not on its raw syntax and not on the moment a background task exists: a full FIFO can
still refuse the row (``queue_full``) after the task was spawned, the acceptance future alone can
resolve early once the FIFO position is fixed behind an earlier same-route capture, and a slash
command (``/queue``, ``/steer``, a skill) can become such a FIFO turn while plain text a plugin
rewrote into a command is handled as an effect. Every idle input therefore waits; the receipt
follows the resolved path — the authority verdict for a FIFO row, ``settle_idle_receipt()`` for a
handled effect or an in-process turn. Busy input already waits that way
(``session_ingress_burst.dispatch_busy_burst``); this is the idle twin.
"""
import asyncio


async def await_idle_admission(adapter, event, session_key) -> None:
    """Spawn the processing task and settle *event* on the verdict or the consumed effect.

    ``busy_commit`` resolves after ``admit_native`` returned (the row is committed, any status)
    — never on a position release and never on cancellation. ``idle_receipt_settled`` resolves
    when the task records that the input was consumed as an effect (``_hm_ack_idle_effect``) or
    claimed as an in-process turn. A refusal raises inside the task (its handler answers, the
    task ends) and the wait ends there: the event keeps the disposition the handler recorded
    (terminal kinds drop with their reason, ``queue_full`` stays RETRY). The task, its reply and
    its turn keep running regardless; cancelling this wait never cancels them and never turns
    into ACK.
    """
    from gateway.session_ingress import busy_commit, idle_receipt_settled
    loop = asyncio.get_running_loop()
    committed, settled = loop.create_future(), loop.create_future()
    waiting = adapter.__dict__.setdefault("_idle_admission_events", {})
    token = busy_commit.set(committed)
    settle_token = idle_receipt_settled.set(settled)
    waiting[session_key] = event  # a /stop cancelling this task drops the input instead of RETRY
    try:
        started = adapter._start_session_processing(event, session_key)
    finally:
        busy_commit.reset(token)
        idle_receipt_settled.reset(settle_token)
    if not started:
        waiting.pop(session_key, None)
        return
    task = adapter._session_tasks.get(session_key)
    try:
        if task is not None:
            await asyncio.wait({committed, settled, task}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        if waiting.get(session_key) is event:
            waiting.pop(session_key, None)


async def dispatch_inline_handler(handler, event):
    """Run an inline (active-session bypass) handler. A plugin rewrite may turn the command into
    a FIFO turn: that admission settles at the row's commit (``admit_message`` returns without a
    waiter; the drain delivers the turn's reply), and the event ACKs then — never over a recorded
    DROP or transient RETRY. Marked on the event for this task only, so tasks the handler spawns
    (a shared-busy observer, a drain) admit normally."""
    root = event._gateway_root_event()
    root._inline_dispatch_task = asyncio.current_task()
    try:
        response = await handler(event)
    finally:
        root._inline_dispatch_task = None
    if event._gateway_drop_reason is None and not event._gateway_retry:
        event._gateway_accept()
    return response
