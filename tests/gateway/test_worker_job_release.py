"""A long-lived worker drops each job once it finishes, so a finished turn's agent can be collected.

Workers that serve many jobs (the gateway turn executor, the TUI cache-edge pool, the outbound
webhook sender, the plugin event, prompt-hook and stream-hook workers) outlive every job they run. Anything such a worker still references after a job
is done (a ``Thread`` argument, a loop local waiting on the next ``get``) pins that job's
arguments, and with them the finished turn's agent, until the worker exits: 60 s of idle for a
turn worker, never for a busy gateway or the always-on pools.
"""

from __future__ import annotations

import asyncio
import gc
import threading
import weakref

import pytest

from gateway.turn_executor import _UnboundedThreadExecutor
from tests.waiting import wait_until


class _Payload(dict):
    """Stands in for a finished turn's agent: weakref-able, and a dict for the webhook queue."""


def _job(payload):
    return None


def _collected(ref, timeout=5.0):
    def gone():
        gc.collect()
        return ref() is None
    try:
        return wait_until(gone, timeout=timeout, interval=0.02)
    except AssertionError:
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
        wait_until(lambda: ex._idle, timeout=5, interval=0.01, what="the worker never parked")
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


def _plugin_event_worker():
    from hermes_cli.plugins import PluginManager

    mgr = PluginManager()
    mgr._subscribe_event("probe", "probe_event", lambda **kw: None)
    payload = _Payload()
    ref = weakref.ref(payload)
    assert mgr._dispatch_event("probe_event", {"obj": payload}) == 1
    del payload
    assert mgr._wait_for_event_dispatch(5)
    return ref, mgr._event_worker, lambda: None


def _session_prompt_hook_worker(monkeypatch):
    from gateway import session_prompt_hooks
    from hermes_cli import lifecycle

    def run():
        done = threading.Event()
        monkeypatch.setattr(lifecycle, "invoke_hook", lambda hook_name, **kw: done.set())
        payload = _Payload()
        ref = weakref.ref(payload)
        session_prompt_hooks._enqueue("probe_hook", None, {"obj": payload})
        del payload
        assert done.wait(5)
        return ref, session_prompt_hooks._worker, lambda: None
    return run


def _plugin_stream_hook_worker(monkeypatch):
    from agent import plugin_stream_hooks

    def callback(**kw):
        return None

    def run():
        monkeypatch.setattr(plugin_stream_hooks, "_registered_callbacks", lambda name: (callback,))
        payload = _Payload()
        ref = weakref.ref(payload)
        assert plugin_stream_hooks.enqueue_plugin_stream_hook("on_stream_delta", obj=payload)
        del payload
        dispatcher = plugin_stream_hooks._dispatchers[("on_stream_delta", id(callback))]
        dispatcher.events.join()
        return ref, dispatcher.thread, plugin_stream_hooks.shutdown_plugin_stream_hook_dispatcher
    return run


@pytest.mark.parametrize("site", [
    "turn_executor_off_loop", "turn_executor_on_loop", "cache_expiry_pool", "webhook_sender",
    "plugin_event_worker", "session_prompt_hook_worker", "plugin_stream_hook_worker",
])
def test_a_finished_job_is_collectable_while_its_worker_stays_alive(site, monkeypatch):
    run = {
        "turn_executor_off_loop": _turn_executor(on_loop=False),
        "turn_executor_on_loop": _turn_executor(on_loop=True),
        "cache_expiry_pool": _cache_expiry_pool,
        "webhook_sender": _webhook_sender(monkeypatch),
        "plugin_event_worker": _plugin_event_worker,
        "session_prompt_hook_worker": _session_prompt_hook_worker(monkeypatch),
        "plugin_stream_hook_worker": _plugin_stream_hook_worker(monkeypatch),
    }[site]
    ref, worker, cleanup = run()
    try:
        assert _collected(ref), f"{site}: a finished job is still referenced by its idle worker"
        assert isinstance(worker, threading.Thread) and worker.is_alive(), "the worker must still be alive"
    finally:
        cleanup()
