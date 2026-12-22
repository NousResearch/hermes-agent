"""A long-lived worker drops each job once it finishes, so a finished turn's agent can be collected.

Workers that serve many jobs (the gateway turn executor, the TUI cache-edge pool, the outbound
webhook sender) outlive every job they run. Anything such a worker still references after a job
is done (a ``Thread`` argument, a loop local waiting on the next ``get``) pins that job's
arguments, and with them the finished turn's agent, until the worker exits: 60 s of idle for a
turn worker, never for a busy gateway or the always-on pools.
"""

from __future__ import annotations

import asyncio
import gc
import threading
import time
import weakref

import pytest

from gateway.turn_executor import _UnboundedThreadExecutor


class _Payload(dict):
    """Stands in for a finished turn's agent: weakref-able, and a dict for the webhook queue."""


def _job(payload):
    return None


def _collected(ref, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        gc.collect()
        if ref() is None:
            return True
        time.sleep(0.02)
    return False


async def _submit_on_loop(ex, payload):
    return ex.submit(_job, payload)  # on the loop: the starter thread starts the worker


def _turn_executor(on_loop):
    def run():
        ex = _UnboundedThreadExecutor("release-probe")
        payload = _Payload()
        ref = weakref.ref(payload)

        fut = asyncio.run(_submit_on_loop(ex, payload)) if on_loop else ex.submit(_job, payload)
        fut.result(5)
        del fut, payload
        deadline = time.monotonic() + 5
        while not ex._idle:
            assert time.monotonic() < deadline, "the worker never parked"
            time.sleep(0.01)
        worker = ex._idle[0].thread
        return ref, worker, lambda: ex.shutdown(wait=True)
    return run


def _cache_expiry_pool():
    from tui_gateway import session_reaper

    payload = _Payload()
    ref = weakref.ref(payload)
    session_reaper._cache_expiry_submit(_job, payload).result(5)
    del payload
    worker = next(t for t in session_reaper._cache_expiry_workers if t.is_alive())
    return ref, worker, lambda: None


def _webhook_sender(monkeypatch):
    from agent import outbound_webhooks

    def run():
        monkeypatch.setattr(outbound_webhooks, "_deliver", lambda delivery: None)
        payload = _Payload(label="probe", event="probe")
        ref = weakref.ref(payload)
        outbound_webhooks._enqueue(payload)
        del payload
        outbound_webhooks._delivery_queue.join()
        return ref, outbound_webhooks._worker, lambda: None
    return run


@pytest.mark.parametrize("site", ["turn_executor_off_loop", "turn_executor_on_loop", "cache_expiry_pool", "webhook_sender"])
def test_a_finished_job_is_collectable_while_its_worker_stays_alive(site, monkeypatch):
    run = {
        "turn_executor_off_loop": _turn_executor(on_loop=False),
        "turn_executor_on_loop": _turn_executor(on_loop=True),
        "cache_expiry_pool": _cache_expiry_pool,
        "webhook_sender": _webhook_sender(monkeypatch),
    }[site]
    ref, worker, cleanup = run()
    try:
        assert _collected(ref), f"{site}: a finished job is still referenced by its idle worker"
        assert isinstance(worker, threading.Thread) and worker.is_alive(), "the worker must still be alive"
    finally:
        cleanup()
