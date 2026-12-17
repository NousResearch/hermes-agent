"""holds_admission counts only the current epoch's rows.

An admission row left ``started``/``queued`` by a dead owner epoch (before a restart) is fenced by
``admissions.recover`` at boot.  If holds_admission counts it, startup auto-resume skips the very
session that restart interrupted.  The epoch filter keeps only the live epoch's rows.
"""

from types import SimpleNamespace

from gateway import session_authorities


class _Admissions:
    def __init__(self, rows):
        self._rows = rows  # (target_session_id, status, owner_epoch)

    def has_pending(self, *, session_ids=(), statuses=None, epoch=None):
        return any(target in session_ids
                   and (statuses is None or status in statuses)
                   and (epoch is None or owner_epoch == epoch)
                   for target, status, owner_epoch in self._rows)


class _Persistence:
    def __init__(self, rows):
        self.admissions = _Admissions(rows)
        self.bindings = SimpleNamespace(lineage_owner=lambda sid: sid)


class _Authority:
    def __init__(self, rows, epoch):
        self.persistence = _Persistence(rows)
        self.epoch = epoch
        self.retiring = False

    def logical_owner(self, session_id):
        return session_id


def test_dead_epoch_started_row_does_not_hold(monkeypatch):
    authority = _Authority([("s1", "started", 100)], epoch=101)
    monkeypatch.setattr(session_authorities, "admission_owner", lambda a, sid: sid)
    assert session_authorities.holds_admission(authority, "s1") is False


def test_current_epoch_pending_row_holds(monkeypatch):
    authority = _Authority([("s1", "started", 100), ("s1", "queued", 101)], epoch=101)
    monkeypatch.setattr(session_authorities, "admission_owner", lambda a, sid: sid)
    assert session_authorities.holds_admission(authority, "s1") is True


def test_authority_without_epoch_keeps_any_row(monkeypatch):
    authority = _Authority([("s1", "started", 100)], epoch=None)
    monkeypatch.setattr(session_authorities, "admission_owner", lambda a, sid: sid)
    assert session_authorities.holds_admission(authority, "s1") is True
