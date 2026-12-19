"""★ #171456 · ``hermes sessions release``: free a session that will never finish its turn.

★ The three-minute disposition for a claim stuck ``started``: the release clears the live
  execution stamp and settles the dead claim, so the session stops being named as in-flight work
  (a normal restart stops waiting for it) and the admissions queued behind it run again.

★ Fail-closed: only a session whose conversation is OVER (a deliberate boundary end) may be
  released. A live session is refused — its turn may still be running, and settling it would
  throw away a real answer.
"""

from __future__ import annotations

import json

import pytest

from tests.fixtures.storage_seed import seed_session


class _Authority:
    """The minimum ``release_session`` needs: the store, the epoch, and the live sessions."""

    profile_id = "fixture"

    def __init__(self, store, sessions=None, epoch=1):
        self._store = store
        self.persistence = store
        self.epoch = epoch
        self._sessions = sessions or {}

    @property
    def sessions(self):
        return self._sessions


def _store(tmp_path):
    """A store this test owns: it takes the epoch (the admission fence needs one)."""
    from persistence import ProfileScope
    from persistence.sqlite import SQLiteBackend
    scope = ProfileScope(profile_dir=tmp_path, name="fixture")
    store = SQLiteBackend({scope.hermes_home_key: tmp_path / "state.db"}).open(scope)
    store.ready()
    store.runtime.begin_epoch(instance_id="test-owner")
    return store


def _claim(store, session_id, epoch):
    store.admissions.admit(epoch=epoch, principal_id="p", session_id=session_id,
                           request_id="req-1", payload={"text": "hi"})
    return store.admissions.claim(epoch=epoch, session_id=session_id)


def _end(store, session_id, reason):
    store.holder()._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET ended_at = ?, end_reason = ? WHERE id = ?", (1_800_000_000.0, reason, session_id)))


def _status(store, session_id):
    with store.holder()._read_ctx() as conn:
        rows = conn.execute(
            "SELECT status, outcome FROM session_admissions WHERE target_session_id=?",
            (session_id,)).fetchall()
    return [(r[0], r[1]) for r in rows]


def test_a_released_session_loses_its_stamp_and_its_dead_claim(tmp_path, monkeypatch):
    """★ The exact scenario: an ended session's stuck claim is released."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from gateway.session_release import release_session

    store = _store(tmp_path)
    seed_session(store, "s1", "telegram")
    claimed = _claim(store, "s1", 1)
    _end(store, "s1", "session_reset")

    class _Live:
        class event_stream:
            execution = {"authority_epoch": 1, "execution_generation": claimed.generation,
                         "admission_id": claimed.admission_id}
            turn_segments = ("gen", object())
            lock = __import__("threading").RLock()

    authority = _Authority(store, sessions={"s1": _Live()})
    result = release_session(authority, "s1", actor="tester")

    # ★ The stamp is gone (the session is no longer in-flight work).
    assert result["stamp_cleared"] is True
    assert _Live.event_stream.execution == {}
    # ★ The dead claim is settled (the FIFO is free again).
    assert result["admissions_settled"] == [claimed.admission_id]
    assert _status(store, "s1") == [("terminal", "interrupted")]
    # ★ The before/after state is reported, so the caller can show what changed.
    assert result["before"]["execution_generation"] == claimed.generation
    assert result["after"]["execution_generation"] is None


def test_a_live_session_is_refused(tmp_path, monkeypatch):
    """★ Fail-closed: a session whose conversation is not over is never released."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from gateway.session_release import ReleaseRefused, release_session

    store = _store(tmp_path)
    seed_session(store, "s1", "telegram")
    _claim(store, "s1", 1)

    authority = _Authority(store)
    with pytest.raises(ReleaseRefused, match="not over"):
        release_session(authority, "s1", actor="tester")
    # ★ Nothing was settled.
    assert _status(store, "s1") == [("started", None)]


def test_a_session_ended_for_an_accidental_reason_is_refused(tmp_path, monkeypatch):
    """★ Only a deliberate BOUNDARY ends the conversation; an accidental end is still resumable."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from gateway.session_release import ReleaseRefused, release_session

    store = _store(tmp_path)
    seed_session(store, "s1", "telegram")
    _claim(store, "s1", 1)
    _end(store, "s1", "agent_close")

    authority = _Authority(store)
    with pytest.raises(ReleaseRefused, match="not over"):
        release_session(authority, "s1", actor="tester")
    assert _status(store, "s1") == [("started", None)]


def test_an_unknown_session_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from gateway.session_release import ReleaseRefused, release_session

    store = _store(tmp_path)
    with pytest.raises(ReleaseRefused, match="No session"):
        release_session(_Authority(store), "absent", actor="tester")


def test_every_release_is_audited(tmp_path, monkeypatch):
    """★ Who, when, which session, the state before and after."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from gateway.session_release import release_session

    store = _store(tmp_path)
    seed_session(store, "s1", "telegram")
    claimed = _claim(store, "s1", 1)
    _end(store, "s1", "session_reset")
    result = release_session(_Authority(store), "s1", actor="alice")
    assert result["admissions_settled"] == [claimed.admission_id]

    lines = (tmp_path / "logs" / "sessions-release.log").read_text(encoding="utf-8").splitlines()
    entry = json.loads(lines[-1])
    assert entry["event"] == "released"
    assert entry["actor"] == "alice"
    assert entry["session_id"] == "s1"
    # ★ No live entry here (no stamp), but the dead claim IS reported as settled.
    assert entry["before"]["execution_generation"] is None
    assert entry["after"]["execution_generation"] is None
    assert entry["admissions_settled"] == [claimed.admission_id]
    assert entry["ts"]


def test_a_refusal_is_audited_too(tmp_path, monkeypatch):
    """★ A refusal is an audit event as well: it records the reason."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from gateway.session_release import ReleaseRefused, release_session

    store = _store(tmp_path)
    seed_session(store, "s1", "telegram")
    _claim(store, "s1", 1)
    with pytest.raises(ReleaseRefused):
        release_session(_Authority(store), "s1", actor="bob")

    lines = (tmp_path / "logs" / "sessions-release.log").read_text(encoding="utf-8").splitlines()
    entry = json.loads(lines[-1])
    assert entry["event"] == "release_refused"
    assert entry["actor"] == "bob"
    assert entry["reason"] == "not_ended"
