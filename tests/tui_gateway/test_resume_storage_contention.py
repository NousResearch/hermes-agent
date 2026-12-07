"""Transient transcript contention must not strand a resume (#162062)."""

import pytest

from persistence import StoreContention
from tests.tui_gateway.test_resume_readonly_mount import _finalized_db, _mount
from tui_gateway import server


@pytest.mark.parametrize("mode", ["cold", "lazy", "deferred"])
def test_resume_retries_transient_queue_retirement(tmp_path, monkeypatch, mode):
    db, home = _finalized_db(tmp_path)
    events, built = _mount(monkeypatch, db, home, tmp_path)
    monkeypatch.setattr(server, "_schedule_agent_build", lambda *args: built.set())
    sessions_type = type(db.sessions)
    retire = sessions_type.retire_undrained_queue_rows
    calls = []

    def contended_once(self, session_id):
        calls.append(session_id)
        if len(calls) == 1:
            raise StoreContention("database is locked")
        return retire(self, session_id)

    monkeypatch.setattr(sessions_type, "retire_undrained_queue_rows", contended_once)
    sid = None
    try:
        response = server.handle_request({"id": "resume", "method": "session.resume", "params": {
            "session_id": "finalized", "source": "desktop", "lazy": mode == "lazy",
            "defer_history": mode == "deferred",
        }})
        assert "error" not in response, response
        sid = response["result"]["session_id"]
        if mode == "deferred":
            assert built.wait(5), events
        assert len(calls) == 2
        assert not any(kind == "error" for kind, _payload in events)
        assert server._sessions[sid]["history"]
    finally:
        if sid is not None:
            server._sessions.pop(sid, None)
        db.close()


def test_cold_resume_retries_a_contended_ancestor_prefix_read(tmp_path, monkeypatch):
    db, home = _finalized_db(tmp_path)
    events, built = _mount(monkeypatch, db, home, tmp_path)
    monkeypatch.setattr(server, "_schedule_agent_build", lambda *args: built.set())
    lineage_type = type(db.lineage)
    prefix = lineage_type.ancestor_display_prefix
    calls = []

    def contended_once(self, session_id):
        calls.append(session_id)
        if len(calls) == 1:
            raise StoreContention("database is locked")
        return prefix(self, session_id)

    monkeypatch.setattr(lineage_type, "ancestor_display_prefix", contended_once)
    sid = None
    try:
        response = server.handle_request({"id": "resume", "method": "session.resume", "params": {
            "session_id": "finalized", "source": "desktop"}})
        assert "error" not in response, response
        sid = response["result"]["session_id"]
        assert len(calls) == 2
        assert not any(kind == "error" for kind, _payload in events)
    finally:
        if sid is not None:
            server._sessions.pop(sid, None)
        db.close()


def test_resume_retry_is_bounded_and_does_not_retry_permanent_failures(monkeypatch):
    from tui_gateway import resume

    delays = []
    monkeypatch.setattr(resume.time, "sleep", delays.append)
    calls = []

    def contended():
        calls.append(1)
        raise StoreContention("database is locked")

    with pytest.raises(StoreContention):
        resume.read_with_retry(contended)
    assert len(calls) == 2
    assert delays == [0.25]

    calls.clear()
    delays.clear()

    def unreadable():
        calls.append(1)
        raise ValueError("invalid transcript")

    with pytest.raises(ValueError, match="invalid transcript"):
        resume.read_with_retry(unreadable)
    assert len(calls) == 1
    assert delays == []


def test_exhausted_resume_contention_preserves_recovery_advice():
    from tui_gateway.user_messages import resume_failed_message

    message = resume_failed_message(StoreContention("database is locked"))
    assert "retry" in message.lower()
    assert "/new" not in message
    assert "transcript could not be read" not in message
    permanent = resume_failed_message(ValueError("invalid transcript"))
    assert "transcript could not be read" in permanent
    assert "/new" in permanent
