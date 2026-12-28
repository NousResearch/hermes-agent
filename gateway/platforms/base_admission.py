"""Opted-in idle admission wait for polling transports (``BasePlatformAdapter.handle_message``).

A transport that retires an input on ``gateway_status == "ACK"`` (a webhook or poller) sets
``wait_for_gateway_admission = True``. Its idle input must then settle on the session authority's
admission verdict, not on the moment a background task exists: a full FIFO can still refuse the
row (``queue_full``) after the task was spawned, and the acceptance future alone can resolve
early once the FIFO position is fixed behind an earlier same-route capture. Busy input already
waits that way (``session_ingress_burst.dispatch_busy_burst``); this is the idle twin.
"""
import asyncio


async def await_idle_admission(adapter, event, session_key) -> None:
    """Spawn the processing task and settle *event* on the authority's admission verdict.

    ``busy_commit`` resolves after ``admit_native`` returned (the row is committed, any status)
    — never on a position release and never on cancellation. A refusal raises inside the task
    (its handler answers, the task ends) and the wait ends there: the event keeps the
    disposition the handler recorded (terminal kinds drop with their reason, ``queue_full``
    stays RETRY). The task, its reply and its turn keep running regardless; cancelling this
    wait never cancels them and never turns into ACK.
    """
    from gateway.session_ingress import busy_commit
    committed = asyncio.get_running_loop().create_future()
    token = busy_commit.set(committed)
    try:
        started = adapter._start_session_processing(event, session_key)
    finally:
        busy_commit.reset(token)
    if not started:
        return
    task = adapter._session_tasks.get(session_key)
    if task is not None:
        await asyncio.wait({committed, task}, return_when=asyncio.FIRST_COMPLETED)
