"""dashboard.turn_isolation must survive the Desktop's session lifecycle.

session.create / cold resume pre-warm the AIAgent ~50 ms later, and Desktop polls process.list (every 5 s)
and approval.pending for every open chat. Each of those used to build the agent in-process, which made
``_session_uses_compute_host`` false before the first prompt, so isolation never engaged.
"""

import threading
import time

import pytest

from tui_gateway import server


def _deferred(sid="iso-s1", key="20261130_000000_abcdef"):
    record = {"agent": None, "agent_ready": threading.Event(), "session_key": key,
              "history_lock": threading.Lock(), "history": [], "transport": None}
    server._sessions[sid] = record
    return sid, record


@pytest.fixture
def builds(monkeypatch):
    calls = []

    def fake_build(sid, session):
        calls.append(sid)
        session["agent"] = object()
        session["agent_ready"].set()
    monkeypatch.setattr(server, "_start_agent_build", fake_build)
    yield calls
    for sid in [s for s in server._sessions if str(s).startswith("iso-")]:
        server._sessions.pop(sid, None)


def _isolation(monkeypatch, on):
    monkeypatch.setattr(server, "_load_dashboard_process_isolation_config",
                        lambda cfg=None: {"turn_isolation": on, "compute_host_heartbeat_secs": 15,
                                          "compute_host_respawn_max": 3})


def test_prewarm_skipped_when_isolation_on(monkeypatch, builds):
    _isolation(monkeypatch, True)
    sid, record = _deferred()
    server._schedule_agent_build(sid, delay=0)
    time.sleep(0.2)
    assert builds == []
    assert record["agent"] is None
    assert server._session_uses_compute_host(record)


def test_prewarm_still_runs_when_isolation_off(monkeypatch, builds):
    _isolation(monkeypatch, False)
    sid, record = _deferred()
    server._schedule_agent_build(sid, delay=0)
    deadline = time.monotonic() + 2
    while not builds and time.monotonic() < deadline:
        time.sleep(0.01)
    assert builds == [sid]
    assert not server._session_uses_compute_host(record)


@pytest.mark.parametrize("method", ["process.list", "approval.pending", "approval.received"])
def test_polled_reads_do_not_build_isolated_session(monkeypatch, builds, method):
    _isolation(monkeypatch, True)
    sid, record = _deferred()
    params = {"session_id": sid, **({"request_id": "req-1"} if method == "approval.received" else {})}
    resp = server.handle_request({"id": "r", "method": method, "params": params})
    assert "error" not in resp, resp
    assert builds == []
    assert record["agent"] is None and server._session_uses_compute_host(record)


@pytest.mark.parametrize("method", ["process.list", "approval.received"])
def test_polled_reads_keep_building_without_isolation(monkeypatch, builds, method):
    _isolation(monkeypatch, False)
    sid, record = _deferred()
    params = {"session_id": sid, **({"request_id": "req-1"} if method == "approval.received" else {})}
    resp = server.handle_request({"id": "r", "method": method, "params": params})
    assert "error" not in resp, resp
    assert builds == [sid] and record["agent"] is not None


def test_live_rpc_still_builds_on_demand_under_isolation(monkeypatch, builds):
    """Anything that really needs the in-process agent keeps building it (falls back to in-process)."""
    _isolation(monkeypatch, True)
    sid, record = _deferred()
    session, err = server._sess({"session_id": sid}, "r")
    assert err is None and session is record and builds == [sid] and record["agent"] is not None
