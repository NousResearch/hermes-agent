"""A purged session (no ``sessions`` row) is skipped by ``restore_completion_route``, so a durable
subscription that still names the dead id does not re-attempt its retired receipt on every delivery
tick. Before the guard each tick refused at ``local_receipt`` (storage_unavailable) and logged
``receipt refused``, flooding gateway.log — the t_2cbe150f zombie loop. Delete retires the receipt
and the row together, so a missing row is the proof the receipt is gone."""
import logging

from gateway import session_local_recovery as slr

_CHAT_ID = 'local-' + 'b' * 64
_KEY = f'agent:main:local:dm:{_CHAT_ID}'


class _FakeSessions:
    def __init__(self, row):
        self._row = row

    def get(self, session_id):
        return self._row


class _FakePersistence:
    def __init__(self, row):
        self.sessions = _FakeSessions(row)


class _FakeAuthority:
    """Not live (``sessions`` empty) so the restore path is allowed to run up to the row check."""

    def __init__(self, row):
        self.sessions = {}
        self.persistence = _FakePersistence(row)


def _patch(monkeypatch, authority, restored):
    from gateway import session_authorities
    # active_authority is imported inside the function at call time; patching the module attribute
    # is what that import reads. restore_local_session is a module global the function calls.
    monkeypatch.setattr(session_authorities, 'active_authority', lambda runner: authority)
    monkeypatch.setattr(slr, 'restore_local_session', lambda auth, sid: restored.append(sid))


def test_purged_session_skips_the_restore(monkeypatch, caplog):
    """No row: the receipt was retired with the transcript, so the restore is skipped and nothing
    is refused (and therefore nothing logged) on this tick."""
    restored = []
    _patch(monkeypatch, _FakeAuthority(row=None), restored)
    with caplog.at_level(logging.DEBUG, logger='gateway.session_local_recovery'):
        slr.restore_completion_route(object(), _KEY)
    assert restored == []
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_a_session_with_a_row_is_still_restored(monkeypatch):
    """The control: an ended session keeps its row, so the restore still runs (no regression)."""
    restored = []
    _patch(monkeypatch, _FakeAuthority(row=object()), restored)
    slr.restore_completion_route(object(), _KEY)
    assert restored == [_CHAT_ID]


def test_a_live_session_is_left_to_the_existing_guard(monkeypatch):
    """Already live: the pre-existing ``chat_id in authority.sessions`` guard returns before the
    row is read, so the new check changes nothing for a live session."""
    authority = _FakeAuthority(row=None)
    authority.sessions = {_CHAT_ID: object()}
    restored = []
    _patch(monkeypatch, authority, restored)
    slr.restore_completion_route(object(), _KEY)
    assert restored == []