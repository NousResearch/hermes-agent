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
    assert get(db, lost)["status"] == "queued" and get(db, lost)["payload"]["crash_resume_v1"] == {"attempt": 1, "stored": False}
    assert get(db, cron)["status"] == "unknown"  # cron keeps its own semantics
    # The resume runs first; the person's queued follower runs after it.
    assert claim(db, "s1", epoch=epoch)["admission_id"] == lost
    assert get(db, follower)["status"] == "queued"

    # The resumed turn dies again: one more attempt, then the fence stays (no resume loop).
    epoch, resumed = _lose(db, store, 3)
    assert resumed == [lost] and get(db, lost)["payload"]["crash_resume_v1"]["attempt"] == 2
    claim(db, "s1", epoch=epoch)
    _epoch, resumed = _lose(db, store, 4)
    assert resumed == [] and get(db, lost)["status"] == "unknown"
    assert EPOCH < _epoch


def test_a_lost_turn_is_resumed_only_when_unfinished_and_never_after_its_persons_stop(seeded):
    """By the turn's own stored identity: a final reply already stored means only the commit or the
    delivery was lost (regenerating would answer twice); a turn its person stopped stays stopped."""
    def seed(db, epoch):
        ids = {}
        for sid in ("done", "midway", "noticed", "stopped"):
            db.create_session(sid, source="desktop")
            ids[sid] = admit(db, sid, "r-" + sid)["admission_id"]
            claim(db, sid)
            db.append_message(sid, role="user", content="TASK", platform_message_id=ids[sid])
        db.append_message("done", role="assistant", content="the answer")
        # A shutdown's typed failed-turn notice is not the turn's answer.
        db.append_message("noticed", role="assistant", content="Your request was not processed.",
                          display_kind="failed_turn")
        db.append_message("midway", role="assistant", content="", tool_calls=[
            {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}])
        return ids

    _path, store, ids = seeded(seed)
    db = BackendSeed(store)
    epoch = begin_epoch(db, "owner-2")
    recover(db, epoch)
    resumed = store.admissions.resume_lost(epoch=epoch, cutoff=time.time() - 900, max_attempts=2,
                                           skip_admissions=(ids["stopped"],))
    assert resumed == [ids["midway"], ids["noticed"]]
    assert get(db, ids["midway"])["payload"]["crash_resume_v1"] == {"attempt": 1, "stored": True}
    assert get(db, ids["done"])["status"] == get(db, ids["stopped"])["status"] == "unknown"


def test_an_automation_turn_is_found_by_its_identity_and_an_interrupted_reply_is_not_its_answer(seeded):
    """A local automation turn stores its request under the producer identity, not its admission id;
    the partial reply (or interrupt banner) an interrupted agent closes its turn with is marked
    ``finish_reason='interrupted'`` and is not the turn's answer, so the turn is still resumed."""
    identity = '["async_delegation","deleg_1",""]'

    def seed(db, epoch):
        ids = {}
        for sid in ("partial", "answered"):
            db.create_session(sid, source="desktop")
            ids[sid] = admit(db, sid, identity, principal_id=f"automation:agent:main:local:dm:{sid}", payload={
                "text": "RESULT", "local_automation_v1": {"identity": identity, "owner": sid}})["admission_id"]
            claim(db, sid)
            db.append_message(sid, role="user", content="RESULT", platform_message_id=identity)
        db.append_message("partial", role="assistant", content="Reviewing the res", finish_reason="interrupted")
        db.append_message("answered", role="assistant", content="All good.")
        return ids

    _path, store, ids = seeded(seed)
    db = BackendSeed(store)
    epoch = begin_epoch(db, "owner-2")
    recover(db, epoch)
    resumed = store.admissions.resume_lost(epoch=epoch, cutoff=time.time() - 900, max_attempts=2)
    assert resumed == [ids["partial"]]
    assert get(db, ids["partial"])["payload"]["crash_resume_v1"] == {"attempt": 1, "stored": True}
    assert get(db, ids["answered"])["status"] == "unknown"


def test_a_lost_batch_resumes_as_the_one_execution_it_was_or_not_at_all(seeded):
    """A grouped claim is one turn: its members are requeued on one shared attempt, and a Stop or a
    final reply recorded against its head keeps the fence of every sibling."""
    def seed(db, epoch):
        batches = {}
        for sid in ("lost", "stopped", "answered"):
            db.create_session(sid, source="desktop")
            head, sibling = (admit(db, sid, f"{sid}-{n}")["admission_id"] for n in (1, 2))
            db.store.admissions.claim(epoch=epoch, session_id=sid, head=head, batch=(sibling,))
            db.append_message(sid, role="user", content="1\n\n2", platform_message_id=head)
            batches[sid] = [head, sibling]
        db.append_message("answered", role="assistant", content="both done")
        return batches

    _path, store, batches = seeded(seed)
    db = BackendSeed(store)
    for attempt in (1, 2):
        epoch = begin_epoch(db, f"owner-{attempt + 1}")
        recover(db, epoch)
        resumed = store.admissions.resume_lost(epoch=epoch, cutoff=time.time() - 900, max_attempts=2,
                                               skip_admissions=(batches["stopped"][0],))
        assert resumed == batches["lost"]
        head, sibling = batches["lost"]
        for member in (head, sibling):
            assert get(db, member)["payload"]["crash_resume_v1"] == {"attempt": attempt, "stored": True, "batch": head}
        for fenced in (*batches["stopped"], *batches["answered"]):
            assert get(db, fenced)["status"] == "unknown"
        store.admissions.claim(epoch=epoch, session_id="lost", head=head, batch=(sibling,))


def test_a_reply_held_for_its_silence_verdict_is_the_turns_answer(seeded):
    """A local wake stores its final reply hidden until settlement decides whether it was silent."""
    def seed(db, epoch):
        db.create_session("s1", source="desktop")
        lost = admit(db, "s1", "r1")["admission_id"]
        claim(db, "s1")
        db.append_message("s1", role="user", content="r1", platform_message_id=lost)
        db.append_message("s1", role="assistant", content="All good.", display_kind="hidden",
                          display_metadata={"pending_silence_turn": "t1", "silence_admission_id": lost})
        return lost

    _path, store, lost = seeded(seed)
    db = BackendSeed(store)
    epoch = begin_epoch(db, "owner-2")
    recover(db, epoch)
    assert store.admissions.resume_lost(epoch=epoch, cutoff=time.time() - 900, max_attempts=2) == []
    assert get(db, lost)["status"] == "unknown"
