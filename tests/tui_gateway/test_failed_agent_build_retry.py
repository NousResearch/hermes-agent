"""A failed agent build must not wedge the session.

The first send with the local server off fails agent init and stores
``agent_error`` with ``agent_ready`` set. Before the fix, prompt.submit's
build kick was a no-op on that state (``agent_build_started`` stayed True),
so every later send — including the error card's Retry — replayed the stored
failure even after the server came back; only NEW sessions worked. The fix
routes prompt.submit through ``_restart_completed_failed_agent_build`` first,
which clears one completed failed generation and rebuilds with fresh
provider resolution.

These tests pin the restart helper's contract directly: it is the seam the
prompt path now calls, and its answer decides retry-vs-replay.
"""

from __future__ import annotations

import threading

from tui_gateway import server


def failed_session(tmp_path, sid: str) -> dict:
    """A session record whose deferred agent build COMPLETED in failure."""
    ready = threading.Event()
    ready.set()
    session = {
        "agent": None,
        "agent_ready": ready,
        "agent_build_started": True,
        "agent_error": "The local model server is turned off.",
        "cwd": str(tmp_path),
        "history": [],
        "history_lock": threading.RLock(),
        "profile_home": str(tmp_path),
        "running": False,
        "session_key": sid,
    }
    server._sessions[sid] = session
    return session


def test_restart_clears_failed_generation_and_rebuilds(tmp_path, monkeypatch):
    sid = "wedged-session"
    session = failed_session(tmp_path, sid)
    failed_ready = session["agent_ready"]

    rebuilt = []
    monkeypatch.setattr(server, "_start_agent_build",
                        lambda s, sess: rebuilt.append(s))

    try:
        assert server._restart_completed_failed_agent_build(
            sid, session, failed_ready) is True

        # The failed generation is gone: error cleared, fresh unset ready
        # event, build flag dropped — the next build starts from zero.
        assert session["agent_error"] is None
        assert session["agent_ready"] is not failed_ready
        assert not session["agent_ready"].is_set()
        assert "agent_build_started" not in session
        assert rebuilt == [sid]
    finally:
        server._sessions.pop(sid, None)


def test_restart_declines_every_non_failure_state(tmp_path, monkeypatch):
    """False (caller falls through to the normal build) when there is no
    completed failure: healthy agent, build still in flight, or no error."""
    sid = "healthy-session"
    session = failed_session(tmp_path, sid)
    monkeypatch.setattr(server, "_start_agent_build",
                        lambda s, sess: None)

    try:
        # Build still in flight: ready not set.
        in_flight = threading.Event()
        session["agent_ready"] = in_flight
        assert server._restart_completed_failed_agent_build(
            sid, session, in_flight) is False

        # No error recorded.
        done = threading.Event()
        done.set()
        session["agent_ready"] = done
        session["agent_error"] = None
        assert server._restart_completed_failed_agent_build(
            sid, session, done) is False

        # Agent actually built.
        session["agent_error"] = "stale text"
        session["agent"] = object()
        assert server._restart_completed_failed_agent_build(
            sid, session, done) is False

        # No ready event at all.
        assert server._restart_completed_failed_agent_build(
            sid, session, None) is False
    finally:
        server._sessions.pop(sid, None)


def test_failed_build_is_logged_with_the_profile_home(tmp_path, monkeypatch, caplog):
    """The client only gets the error text; the backend log must name which profile's chat could not
    start and why, or a multi-profile host has nothing to diagnose from (#162590, #159884)."""
    sid = "unbuildable-session"
    session = failed_session(tmp_path, sid)
    session.update(agent_error=None, agent_ready=threading.Event())
    session.pop("agent_build_started")

    def unknown_provider(*_a, **_k):
        raise ValueError("Unknown provider 'claude-subscription-directsdk-experimental'")

    monkeypatch.setattr(server, "_make_agent", unknown_provider)
    monkeypatch.setattr(server, "_bind_build_profile_scopes", lambda _home: None)
    monkeypatch.setattr(server, "_open_profile_session_db", lambda _home: None)
    try:
        with caplog.at_level("WARNING"):
            server._start_agent_build(sid, session)
            assert session["agent_ready"].wait(30)
        assert "Unknown provider" in session["agent_error"]
        logged = [r.getMessage() for r in caplog.records if "agent build failed" in r.getMessage()]
        assert logged and str(tmp_path) in logged[0] and "Unknown provider" in logged[0]
    finally:
        server._sessions.pop(sid, None)
