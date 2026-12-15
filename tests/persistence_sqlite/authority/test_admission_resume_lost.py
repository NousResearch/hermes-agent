"""A turn a dead process left ``unknown`` is requeued at boot in its own FIFO place (ahead of the input
queued behind it), marked ``crash_resume_v1``, for a bounded number of attempts; cron and stale turns keep
the fence."""

from __future__ import annotations

import time

from persistence.authority.vocabulary import CRON_PRINCIPAL_ID
from tests.persistence_sqlite.authority._admission_support import (
    EPOCH, BackendSeed, admit, begin_epoch, claim, get, recover,
)


def _lose(db, store, n):
    """Claim the FIFO head under the current owner, then boot owner ``n`` and fence it ``unknown``."""
    epoch = begin_epoch(db, f"owner-{n}")
    assert recover(db, epoch) >= 1
    return epoch, store.admissions.resume_lost(epoch=epoch, cutoff=time.time() - 900, max_attempts=2,
                                               skip_principals=(CRON_PRINCIPAL_ID,))


def test_lost_turn_resumes_ahead_of_its_follower_and_stops_after_max_attempts(seeded):
    def seed(db, epoch):
        db.create_session("s1", source="desktop")
        db.create_session("cron-s", source="cron")
        lost = admit(db, "s1", "r1")
        follower = admit(db, "s1", "r2")
        cron = admit(db, "cron-s", "c1", principal_id=CRON_PRINCIPAL_ID)
        claim(db, "s1")
        claim(db, "cron-s")
        db.append_message("s1", role="user", content="r1")
        return lost["admission_id"], follower["admission_id"], cron["admission_id"]

    _path, store, (lost, follower, cron) = seeded(seed)

    db = BackendSeed(store)
    epoch, resumed = _lose(db, store, 2)
    assert resumed == [lost]
    assert get(db, lost)["status"] == "queued" and get(db, lost)["payload"]["crash_resume_v1"] == {"attempt": 1}
    assert get(db, cron)["status"] == "unknown"  # cron keeps its own semantics
    # The resume runs first; the person's queued follower runs after it.
    assert claim(db, "s1", epoch=epoch)["admission_id"] == lost
    assert get(db, follower)["status"] == "queued"

    # The resumed turn dies again: one more attempt, then the fence stays (no resume loop).
    epoch, resumed = _lose(db, store, 3)
    assert resumed == [lost] and get(db, lost)["payload"]["crash_resume_v1"] == {"attempt": 2}
    claim(db, "s1", epoch=epoch)
    _epoch, resumed = _lose(db, store, 4)
    assert resumed == [] and get(db, lost)["status"] == "unknown"
    assert EPOCH < _epoch
