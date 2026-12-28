"""Opted-in idle admission wait for polling transports (``BasePlatformAdapter.handle_message``).

A transport that retires an input on ``gateway_status == "ACK"`` (a webhook or poller) sets
``wait_for_gateway_admission = True``. Its idle input must then settle on the session authority's
admission verdict, not on the moment a background task exists: a full FIFO can still refuse the
row (``queue_full``) after the task was spawned. Busy input already waits that way
(``session_ingress_burst.dispatch_busy_burst``); this is the idle twin.
"""
import asyncio


async def await_idle_admission(adapter, event, session_key) -> None:
    """Spawn the processing task and settle *event* on the authority's admission verdict.

    The task, its reply and its turn keep running regardless; only the receipt waits. An admitted
    row becomes ``ACK``; a refusal leaves ``RETRY`` (``queue_full``, drain) or the recorded
    terminal ``DROP`` (``stale_generation``, ``invalid_params``, ``admission_conflict``); an
    early task end (an intercepted reply, a drop) leaves the disposition the handler recorded.
    """
    from gateway.session_ingress import busy_acceptance
    admitted = asyncio.get_running_loop().create_future()
    token = busy_acceptance.set(admitted)
    try:
        started = adapter._start_session_processing(event, session_key)
    finally:
        busy_acceptance.reset(token)
    if not started:
        return
    task = adapter._session_tasks.get(session_key)
    if task is not None:
        await asyncio.wait({admitted, task}, return_when=asyncio.FIRST_COMPLETED)
    if admitted.done():
        event._gateway_accept()
