"""A warm ``session.resume`` holds the process-wide attach lock only while it rebinds the live session.

Projecting a long transcript happens after the lock is released, so another chat's send, which takes the same
lock to attach its transport, is not held behind it.
"""

import threading
import types

from tui_gateway import server


def test_live_resume_does_not_hold_process_lock_while_projecting_history(monkeypatch):
    history_started = threading.Event()
    release_history = threading.Event()
    ctx = types.SimpleNamespace(rid="resume", target="long", cols=80, profile_home=None,
                                omit_messages=False, defer_history=False, inline_images=True)
    session = {"history_lock": threading.Lock(), "agent": object()}
    replies = []

    def rebind(_sid, _session, _transport):
        assert server._session_resume_lock.locked()
        assert session["history_lock"].locked()
        session["attached"] = True

    def project(sid, live, *, transport=None, **_kwargs):
        if transport is not None:
            with live["history_lock"]:
                rebind(sid, live, transport)
        assert live["attached"]
        history_started.set()
        assert release_history.wait(5)
        return {"messages": [{"role": "user", "content": "long chat"}]}

    monkeypatch.setattr(server, "_reattach_refusal", lambda *_: None)
    monkeypatch.setattr(server, "_cancel_ws_orphan_reap", lambda *_: None)
    monkeypatch.setattr(server, "_rebind_live_transport", rebind)
    monkeypatch.setattr(server, "_live_session_payload", project)
    restore = threading.Thread(target=lambda: replies.append(server._resume_reuse_live(ctx, "live", session)))
    restore.start()
    try:
        assert history_started.wait(5)
        # prompt.submit takes this same process-wide lock to attach another chat's transport.
        assert server._session_resume_lock.acquire(blocking=False)
        server._session_resume_lock.release()
    finally:
        release_history.set()
        restore.join(5)
    assert not restore.is_alive()
    assert replies[0]["result"]["messages"][0]["content"] == "long chat"
