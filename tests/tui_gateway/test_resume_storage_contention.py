"""Transient transcript contention must not strand a resume (#162062)."""

import types
from dataclasses import replace

import pytest

from persistence import StoreContention
from tests.tui_gateway.test_resume_readonly_mount import _finalized_db, _mount
from tui_gateway import server


# One ancestor display row, so a test can see the prefix the retry read reach the session.
_ANCESTOR = types.SimpleNamespace(as_openai_message=lambda: {"role": "user", "content": "ancestor ask"})


def _contend_once(monkeypatch, repository, name: str, then=None) -> list:
    """The repository method's first call raises StoreContention; later calls return ``then``, or run for real."""
    real = getattr(type(repository), name)
    calls = []

    def contended_once(self, session_id, **kwargs):
        calls.append(session_id)
        if len(calls) == 1:
            raise StoreContention("database is locked")
        return real(self, session_id, **kwargs) if then is None else then

    monkeypatch.setattr(type(repository), name, contended_once)
    return calls


def _contend_prefix(monkeypatch, db, combined):
    # Exercise the one-read backend and the separate-read compatibility path.
    history = db.messages.read_resume_conversations("finalized")
    if combined:
        return _contend_once(monkeypatch, db.messages, "read_resume_conversations",
                             then=replace(history, ancestor_prefix=(_ANCESTOR,)))
    monkeypatch.setattr(type(db.messages), "read_resume_conversations",
                        lambda self, session_id: replace(history, ancestor_prefix=None))
    return _contend_once(monkeypatch, db.lineage, "ancestor_display_prefix", then=(_ANCESTOR,))


def _resume(**params) -> dict:
    return server.handle_request({"id": "resume", "method": "session.resume", "params": {
        "session_id": "finalized", "source": "desktop", **params}})


@pytest.mark.parametrize("mode", ["cold", "lazy", "deferred"])
def test_resume_retries_transient_queue_retirement(tmp_path, monkeypatch, mode):
    db, home = _finalized_db(tmp_path)
    events, built = _mount(monkeypatch, db, home, tmp_path)
    monkeypatch.setattr(server, "_schedule_agent_build", lambda *args: built.set())
    calls = _contend_once(monkeypatch, db.sessions, "retire_undrained_queue_rows")
    sid = None
    try:
        response = _resume(lazy=mode == "lazy", defer_history=mode == "deferred")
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


@pytest.mark.parametrize("combined", [True, False])
def test_cold_resume_retries_a_contended_ancestor_prefix_read(tmp_path, monkeypatch, combined):
    db, home = _finalized_db(tmp_path)
    events, built = _mount(monkeypatch, db, home, tmp_path)
    monkeypatch.setattr(server, "_schedule_agent_build", lambda *args: built.set())
    calls = _contend_prefix(monkeypatch, db, combined)
    sid = None
    try:
        response = _resume()
        assert "error" not in response, response
        sid = response["result"]["session_id"]
        assert len(calls) == 2
        assert server._sessions[sid]["display_history_prefix"] == [_ANCESTOR.as_openai_message()]
        assert not any(kind == "error" for kind, _payload in events)
    finally:
        if sid is not None:
            server._sessions.pop(sid, None)
        db.close()


@pytest.mark.parametrize("contended", ["queue", "combined", "separate"])
def test_eager_resume_retries_a_contended_read(tmp_path, monkeypatch, contended):
    db, home = _finalized_db(tmp_path)
    events, _built = _mount(monkeypatch, db, home, tmp_path)
    histories = []

    def init_session(sid, key, agent, history, **_kwargs):
        histories.append(history)
        with server._sessions_lock:
            server._sessions[sid] = {"agent": agent, "session_key": key}

    monkeypatch.setattr(server, "_make_agent", lambda *args, **kwargs: types.SimpleNamespace(
        model="test", close=lambda: None))
    monkeypatch.setattr(server, "_init_session", init_session)
    monkeypatch.setattr(server, "_set_session_context", lambda _target, cwd=None: [])
    monkeypatch.setattr(server, "_clear_session_context", lambda _tokens: None)
    monkeypatch.setattr(server, "_stored_session_runtime_overrides", lambda _found: {})
    monkeypatch.setattr(server, "_session_info", lambda agent, *args: {"model": "test"})
    prefix = contended != "queue"
    calls = (_contend_prefix(monkeypatch, db, contended == "combined") if prefix else
             _contend_once(monkeypatch, db.sessions, "retire_undrained_queue_rows"))
    sid = None
    try:
        response = _resume(eager_build=True)
        assert "error" not in response, response
        sid = response["result"]["session_id"]
        assert len(calls) == 2
        assert histories and histories[0]
        assert server._sessions[sid]["display_history_prefix"] == ([_ANCESTOR.as_openai_message()] if prefix else [])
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
