"""Reclamation waits for review receipts; the isolated owner receives teardown."""
import threading
from types import SimpleNamespace

import pytest

from tui_gateway import server


@pytest.mark.parametrize("isolated", [False, True])
def test_orphan_and_lru_keep_review_but_timeout_is_bounded(monkeypatch, isolated):
    timers, retired, controls = [], [], []
    class Timer:
        def __init__(self, delay, callback):
            self.callback = callback
            timers.append(self)
        def start(self):
            pass
        def cancel(self):
            pass
    sid = "hidden-room-session"
    run = SimpleNamespace(worker_done=threading.Event())
    agent = SimpleNamespace(_background_review_workers=[run], _background_review_lock=threading.Lock(),
                            _review_shutdown_timeout_s=120)
    session = dict(agent=None if isolated else agent, session_key=sid, _sid=sid,
                   history_lock=threading.Lock(), running=False, transport=server._detached_ws_transport)
    monkeypatch.setattr(server, "_sessions", {sid: session})
    monkeypatch.setattr(server, "_pending_ws_reaps", {})
    monkeypatch.setattr(server.threading, "Timer", Timer)
    monkeypatch.setattr(server, "_WS_ORPHAN_REAP_GRACE_S", 20)
    monkeypatch.setattr(server, "_session_has_active_delegations", lambda *a: False)
    monkeypatch.setattr(server, "_session_pending_kind", lambda *a: None)
    monkeypatch.setattr(server, "write_json", lambda *a: True)
    monkeypatch.setattr(server, "_finalize_session", lambda *a, **kw: retired.append(sid))
    monkeypatch.setattr(server, "_announce_session_reclaimed", lambda *a: None)
    supervisor = SimpleNamespace(is_running=lambda: True, control=lambda *a, **kw: controls.append((a, kw)))
    monkeypatch.setattr(server, "_compute_host_supervisor", supervisor)
    if isolated:
        session["_compute_host_active"] = True
        def emit(revision, pending):
            server._relay_compute_host_rpc({"method": "compute_host.review_status", "params": {
                "session_id": sid, "pending": pending, "revision": revision, "shutdown_timeout_s": 120}})
        emit(2, True)
        emit(1, False)  # stale terminal delivery must not unpin newer work
    server._schedule_ws_orphan_reap(sid)
    timers[-1].callback()
    assert sid in server._sessions, "foreground completion discarded a still-owned review"
    assert not server._session_is_lru_evictable(sid, session)
    # No sleeps or global clock mocking: move only this grace's start into the past.
    session["_review_reclaim_started"] -= 121
    timers[-1].callback()
    assert sid not in server._sessions and retired == [sid]
    if isolated:
        from hermes_constants import get_hermes_home
        assert controls == [((sid,), {"route_name": "session.reclaim", "wait": False, "start_if_needed": False,
            "payload": {"expected_session_key": sid, "expected_profile_home": str(get_hermes_home()),
                        "expected_auth_user_id": None, "end_reason": "ws_orphan_reap"}})]
    else:
        assert not controls


def test_reclaim_control_does_not_start_dead_compute_host(monkeypatch, tmp_path):
    from tui_gateway.host_supervisor import HostSupervisor
    supervisor = HostSupervisor(registry_path=tmp_path / "host.json", autostart=False)
    def unexpected_start():
        pytest.fail("reclaim must not start a child")
    monkeypatch.setattr(supervisor, "start", unexpected_start)
    assert supervisor.control("gone", route_name="session.reclaim", wait=False, start_if_needed=False) == {
        "status": "not_running"
    }


@pytest.mark.parametrize("case", ["owned", "busy", "foreign-key", "foreign-profile", "foreign-auth", "bad-reason", "missing-owner", "missing-child-auth", "missing-session"])
def test_isolated_reap_control_claims_only_matching_idle_child(case, tmp_path):
    from tui_gateway.compute_host import ComputeHost
    called = []
    session = {"history_lock": threading.Lock(), "session_key": "chat", "profile_home": str(tmp_path),
               "auth_user_id": "owner", "running": case == "busy"}
    sessions = {"old": session} if case != "missing-session" else {}
    def pop(sid):
        claimed = sessions.pop(sid, None)
        if claimed is not None:
            claimed["_closing"] = True
        return claimed
    def teardown(claimed, *, end_reason):
        called.append((claimed, end_reason))
    server = SimpleNamespace(_session_resume_lock=threading.RLock(), _sessions_lock=threading.RLock(),
                             _sessions=sessions, _pop_session_by_id=pop, _teardown_popped_session=teardown)
    frame = {"sid": "old", "route_name": "session.reclaim", "request_id": "close1",
             "expected_session_key": "chat", "expected_profile_home": str(tmp_path),
             "expected_auth_user_id": "owner", "end_reason": "ws_orphan_reap"}
    if case == "foreign-key": frame["expected_session_key"] = "other"
    if case == "foreign-profile": frame["expected_profile_home"] = str(tmp_path / "other")
    if case == "foreign-auth": frame["expected_auth_user_id"] = "other"
    if case == "bad-reason": frame["end_reason"] = "tui_close"
    if case == "missing-owner": del frame["expected_auth_user_id"]
    if case == "missing-child-auth": del session["auth_user_id"]
    host = object.__new__(ComputeHost)
    ack = host._control_ack(server, frame, session)
    if case == "owned":
        assert ack == {"result": {"reclaimed": True}} and called == [(session, "ws_orphan_reap")]
        assert sessions == {} and session["_parent_reclaimed"] and session["_closing"]
    else:
        assert "error" in ack and called == []
        assert sessions == ({} if case == "missing-session" else {"old": session})


def test_reclaim_route_is_not_a_public_gateway_rpc():
    from tui_gateway import server
    from tui_gateway.host_supervisor import MUTATOR_ROUTE_TABLE
    assert MUTATOR_ROUTE_TABLE["session.reclaim"] == "idle-gated"
    assert "session.reclaim" not in server._methods
