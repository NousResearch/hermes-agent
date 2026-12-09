"""Detached Desktop/TUI turns use child-owned activity, not process heartbeats."""

import threading
import time
import types

import pytest

from tui_gateway import server


def _session(sid):
    return dict(agent=None, agent_ready=threading.Event(), session_key=sid,
                history=[], history_version=0, history_lock=threading.Lock(),
                running=True, transport=server._detached_ws_transport,
                attached_images=[], cols=80, source="desktop", inflight_turn=None)


@pytest.mark.parametrize("change", ["none", "other-session", "old-turn", "not-running", "stale", "missing"])
def test_activity_relay_is_fenced_and_ages(monkeypatch, change):
    session = _session("session")
    session.update(_compute_host_active=True, _compute_host_turn_id="new-turn")
    monkeypatch.setattr(server, "_sessions", {"session": session})
    monkeypatch.setattr(server, "_WS_ORPHAN_ACTIVITY_STALE_S", 30)
    monkeypatch.setattr(server, "write_json", lambda msg: pytest.fail("internal activity leaked to client"))
    params: dict = dict(session_id="session", turn_id="new-turn", activity_ns=time.perf_counter_ns())
    if change == "other-session":
        params["session_id"] = "other"
    elif change == "old-turn":
        params["turn_id"] = "old-turn"
    elif change == "not-running":
        session["running"] = False
    elif change == "stale":
        params["activity_ns"] -= 31_000_000_000
    elif change == "missing":
        params["activity_ns"] = None
    server._relay_compute_host_rpc({"jsonrpc": "2.0", "method": "compute_host.activity", "params": params})
    assert server._ws_orphan_turn_activity_is_fresh(session) is (change == "none")
    if change == "none":
        # Repeated delivery is an observation of the same clock, not a refresh.
        monkeypatch.setattr(server.time, "perf_counter_ns", lambda: params["activity_ns"] + 31_000_000_000)
        server._relay_compute_host_rpc({"method": "compute_host.activity", "params": params})
        assert not server._ws_orphan_turn_activity_is_fresh(session)


@pytest.mark.parametrize("source, deferred", [("oneshot", False), ("cli", True), ("desktop", True)])
def test_oneshot_orphan_is_interrupted_despite_fresh_activity(monkeypatch, source, deferred):
    """A one-shot run whose client died without a Stop (SIGKILL) never reattaches: fresh
    activity must not defer its client-gone interrupt. Interactive sources still defer."""
    callbacks, interrupted = [], []

    class _Timer:
        def __init__(self, _delay, callback):
            callbacks.append(callback)
            self.daemon = False

        def start(self):
            return None

    session = _session("oneshot-sid")
    session.update(
        source=source,
        agent=types.SimpleNamespace(
            get_activity_summary=lambda: {"seconds_since_activity": 0.5},
            interrupt=lambda message=None: interrupted.append(message),
        ),
        _run_thread=types.SimpleNamespace(is_alive=lambda: True),
    )
    monkeypatch.setattr(server, "_sessions", {"oneshot-sid": session})
    monkeypatch.setattr(server, "_WS_ORPHAN_REAP_GRACE_S", 0.01)
    monkeypatch.setattr(server, "_WS_ORPHAN_ACTIVITY_STALE_S", 300.0)
    monkeypatch.setattr(server.threading, "Timer", _Timer)
    monkeypatch.setattr(server, "_load_cfg", dict)

    server._schedule_ws_orphan_reap("oneshot-sid")
    callbacks.pop(0)()
    assert bool(interrupted) is not deferred
    assert bool(session.get("_client_gone_interrupt_requested")) is not deferred
