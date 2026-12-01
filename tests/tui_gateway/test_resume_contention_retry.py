"""Transient state.db writer contention in the session.resume paths.

Regression for #162062: a resume that hits a contended writer must retry the
transcript read with backoff inside a bounded window, and — once the window is
spent — answer with the retryable ``storage_unavailable`` code instead of the
permanent "transcript could not be read / start a new session" failure.
"""

import sqlite3
import threading

import pytest

from persistence import StoreContention
from persistence.core.errors import CorruptStoreError
from persistence.sqlite._state.write import WriterMutexTimeout
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tui_gateway import resume_contention, server


# ── classifier + retry unit tests (pure helpers, no server binding needed) ──

@pytest.mark.parametrize("exc, expected", [
    (StoreContention("database is locked"), True),
    (WriterMutexTimeout("database is locked (in-process state.db writer mutex exceeded write patience)"), True),
    (sqlite3.OperationalError("database is locked"), True),
    (RuntimeError("read failed"), False),
    (ValueError("boom"), False),
    (CorruptStoreError("database disk image is malformed"), False),
    ("database is locked", True),
])
def test_is_resume_contention(exc, expected):
    assert resume_contention.is_resume_contention(exc) is expected


def test_is_resume_contention_walks_the_cause_chain():
    wrapped = RuntimeError("read failed")
    wrapped.__cause__ = StoreContention("database is locked")
    assert resume_contention.is_resume_contention(wrapped) is True
    wrapped_other = RuntimeError("read failed")
    wrapped_other.__cause__ = ValueError("boom")
    assert resume_contention.is_resume_contention(wrapped_other) is False


def test_retry_resume_read_retries_then_succeeds():
    calls, sleeps = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise StoreContention("database is locked")
        return "history"

    result = resume_contention.retry_resume_read(flaky, sleep=sleeps.append)
    assert result == "history"
    assert len(calls) == 3
    assert sleeps == [0.5, 1.0]


def test_retry_resume_read_gives_up_after_three_attempts():
    calls = []

    def always_locked():
        calls.append(1)
        raise StoreContention("database is locked")

    with pytest.raises(StoreContention):
        resume_contention.retry_resume_read(always_locked, sleep=lambda s: None)
    assert len(calls) == 3


def test_retry_resume_read_does_not_retry_other_errors():
    calls = []

    def boom():
        calls.append(1)
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        resume_contention.retry_resume_read(boom, sleep=lambda s: None)
    assert len(calls) == 1


def test_retry_resume_read_budget_stops_early():
    calls = []

    def always_locked():
        calls.append(1)
        raise StoreContention("database is locked")

    with pytest.raises(StoreContention):
        resume_contention.retry_resume_read(always_locked, budget_s=0.0, sleep=lambda s: None)
    assert len(calls) == 1


# ── session.resume integration tests (real temp persistence, server.handle_request) ──

def _seeded_db(tmp_path):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    db = open_persistence(profile_scope(home=home))
    seed_session(db, "resume-me", "desktop")
    seed_messages(db, "resume-me", {"role": "user", "content": "old ask", "timestamp": 100.0},
                  {"role": "assistant", "content": "old answer", "timestamp": 101.0})
    return db, home


def _mount(monkeypatch, db, home, tmp_path):
    events = []
    built = threading.Event()
    monkeypatch.setattr(server, "_profile_home", lambda p: home if p else None)
    monkeypatch.setattr(server, "_profile_configured_cwd", lambda _: str(tmp_path))
    monkeypatch.setattr(server, "_default_session_cwd", lambda: str(tmp_path))
    monkeypatch.setattr(server, "_get_db", lambda: db)
    monkeypatch.setattr(server, "_enable_gateway_prompts", lambda: None)
    monkeypatch.setattr(server, "_schedule_session_cap_enforcement", lambda: None)
    monkeypatch.setattr(server, "_maybe_schedule_auto_continue", lambda *args: None)
    monkeypatch.setattr(server, "_start_agent_build", lambda *args: built.set())
    monkeypatch.setattr(server, "_emit", lambda kind, sid, payload=None: events.append((kind, payload)))
    return events, built


def _resume(monkeypatch, db, home, tmp_path, **params):
    _mount(monkeypatch, db, home, tmp_path)
    return server.handle_request({"id": "resume", "method": "session.resume",
                                  "params": {"session_id": "resume-me", "source": "desktop", **params}})


def test_cold_resume_retries_transient_contention(tmp_path, monkeypatch):
    db, home = _seeded_db(tmp_path)
    orig_restore = server._Resume.restore
    calls = []

    def flaky(self):
        calls.append(1)
        if len(calls) < 3:
            raise StoreContention("database is locked")
        return orig_restore(self)

    monkeypatch.setattr(server._Resume, "restore", flaky)
    sid = None
    try:
        response = _resume(monkeypatch, db, home, tmp_path)
        assert response is not None and "error" not in response, response
        sid = response["result"]["session_id"]
        assert len(calls) == 3, "the transcript read must be retried, not failed on first contention"
    finally:
        if sid is not None:
            server._sessions.pop(sid, None)
        db.close()


def test_cold_resume_exhausted_contention_is_retryable(tmp_path, monkeypatch):
    db, home = _seeded_db(tmp_path)
    calls = []

    def always_locked(self):
        calls.append(1)
        raise StoreContention("database is locked")

    monkeypatch.setattr(server._Resume, "restore", always_locked)
    try:
        response = _resume(monkeypatch, db, home, tmp_path)
        assert response is not None and "error" in response, response
        error = response["error"]
        assert error["code"] == 5000
        assert error["data"] == {"code": "storage_unavailable", "cause": "locked", "retryable": True}
        assert "temporarily busy" in error["message"]
        assert "Start a new session" not in error["message"]
        assert "/new" not in error["message"]
        assert len(calls) == 3, "the retry window is bounded at three attempts"
    finally:
        db.close()


def test_cold_resume_other_failures_keep_the_permanent_error(tmp_path, monkeypatch):
    db, home = _seeded_db(tmp_path)
    calls = []

    def boom(self):
        calls.append(1)
        raise ValueError("boom")

    monkeypatch.setattr(server._Resume, "restore", boom)
    try:
        response = _resume(monkeypatch, db, home, tmp_path)
        assert response is not None and "error" in response, response
        error = response["error"]
        assert error["code"] == 5000
        assert "data" not in error
        assert "Start a new session" in error["message"]
        assert len(calls) == 1, "a non-contention failure must not be retried"
    finally:
        db.close()


def test_lazy_resume_retries_transient_contention(tmp_path, monkeypatch):
    db, home = _seeded_db(tmp_path)
    orig_child_history = server._Resume.child_history
    calls = []

    def flaky(self, repair):
        if repair:
            calls.append(1)
            if len(calls) < 3:
                raise StoreContention("database is locked")
        return orig_child_history(self, repair)

    monkeypatch.setattr(server._Resume, "child_history", flaky)
    sid = None
    try:
        response = _resume(monkeypatch, db, home, tmp_path, lazy=True)
        assert response is not None and "error" not in response, response
        sid = response["result"]["session_id"]
        assert len(calls) == 3, "the lazy transcript read must be retried, not failed on first contention"
    finally:
        if sid is not None:
            server._sessions.pop(sid, None)
        db.close()


def test_deferred_hydration_exhausted_contention_is_retryable(tmp_path, monkeypatch):
    db, home = _seeded_db(tmp_path)
    calls = []

    def always_locked(*args, **kwargs):
        calls.append(1)
        raise StoreContention("database is locked")

    monkeypatch.setattr(server, "_load_resume_transcript", always_locked)
    sid = None
    try:
        response = _resume(monkeypatch, db, home, tmp_path, defer_history=True)
        assert response is not None and "error" not in response, response
        sid = response["result"]["session_id"]
        session = server._sessions[sid]
        assert session["resume_history_ready"].wait(10), "hydration must finish even when it fails"
        assert "temporarily busy" in session["resume_history_error"]
        assert "Start a new session" not in session["resume_history_error"]
        assert "/new" not in session["resume_history_error"]
        assert len(calls) == 3, "hydration must retry the transcript load inside its bounded window"
    finally:
        if sid is not None:
            server._sessions.pop(sid, None)
        db.close()
