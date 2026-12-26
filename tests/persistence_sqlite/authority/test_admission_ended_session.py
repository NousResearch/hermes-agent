"""★ #171456 · a claim whose session ENDED is demoted on recovery, whatever epoch it holds.

★ The scenario, exactly: a turn is claimed, the gateway dies before the turn settles, the
  conversation is then reset (``session_reset``) so its row carries ``ended_at``, and the SAME
  owner recovers its own store — the epoch did not change, because the epoch only advances when
  a DIFFERENT owner takes the store.

★ Before this fence, ``recover_session_inputs`` demoted only a claim from ANOTHER epoch. A claim
  made and lost inside one epoch therefore kept its row ``started`` forever, which meant:
    - the dead session was named as in-flight work on every drain report, so a NORMAL restart
      waited for it indefinitely (a forced restart was the only way out), and
    - every admission queued behind it stayed blocked (the FIFO refuses to claim past a
      ``started`` head), so the conversation could never run again.
"""

from __future__ import annotations

import pytest

from persistence.core.errors import AuthorityRefusal
from tests.persistence_sqlite.authority._admission_support import admit, claim, recover

SESSION = "s1"


def _end_session(db, session_id=SESSION, reason="session_reset"):
    """End the session's row (what a /new or a daily rotation does)."""
    db._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET ended_at = ?, end_reason = ? WHERE id = ? AND ended_at IS NULL",
        (1_800_000_000.0, reason, session_id)))


def _status(store, session_id=SESSION):
    with store.holder()._read_ctx() as conn:
        rows = conn.execute(
            "SELECT status FROM session_admissions WHERE target_session_id=?", (session_id,)).fetchall()
    return [r[0] for r in rows]

def test_a_claim_of_an_ended_session_is_demoted_in_the_same_epoch(seeded):
    """★ The exact scenario: same-epoch turn death + session_reset → the claim is demoted."""
    def seed(db, epoch):
        db.create_session(SESSION, source="telegram")
        admit(db, SESSION, "req-1")
        claimed = claim(db, SESSION)
        # ★ The conversation is reset while the claim is still open.
        _end_session(db)
        return claimed

    _, store, _ = seeded(seed)
    epoch = store.runtime.current_epoch()

    # ★ The SAME owner recovers its own store: the epoch is unchanged.
    assert store.admissions.recover(epoch=epoch) == 1
    assert _status(store) == ["unknown"]


def test_a_claim_of_a_live_session_is_not_demoted(seeded):
    """★ The fence is narrow: a claim whose session is still open is left alone."""
    def seed(db, epoch):
        db.create_session(SESSION, source="telegram")
        admit(db, SESSION, "req-1")
        return claim(db, SESSION)

    _, store, _ = seeded(seed)
    epoch = store.runtime.current_epoch()

    assert store.admissions.recover(epoch=epoch) == 0
    assert _status(store) == ["started"]


def test_the_admissions_queued_behind_a_leaked_claim_are_unblocked(seeded):
    """★ The leak also blocked everything queued behind it; the fence frees the FIFO."""
    def seed(db, epoch):
        db.create_session(SESSION, source="telegram")
        admit(db, SESSION, "req-1")
        claimed = claim(db, SESSION)
        admit(db, SESSION, "req-2")
        _end_session(db)
        return claimed

    _, store, _ = seeded(seed)
    epoch = store.runtime.current_epoch()
    store.admissions.recover(epoch=epoch)

    # ★ The follower is no longer stuck behind a 'started' head: the claim now stops at the
    #   'unknown' one (which a person acknowledges with /discard) instead of a lost claim that
    #   no control could ever reach.
    with pytest.raises(AuthorityRefusal, match="unknown_execution"):
        store.admissions.claim(epoch=epoch, session_id=SESSION)


def test_a_claim_from_another_epoch_is_still_demoted(seeded):
    """★ The pre-existing fence (another epoch) still holds."""
    def seed(db, epoch):
        db.create_session(SESSION, source="telegram")
        admit(db, SESSION, "req-1")
        return claim(db, SESSION)

    _, store, _ = seeded(seed)
    # ★ A replacement owner takes the store: the epoch advances.
    epoch = store.runtime.begin_epoch(instance_id="replacement")

    assert store.admissions.recover(epoch=epoch) == 1
    assert _status(store) == ["unknown"]


@pytest.mark.parametrize("reason", ["agent_close", "ws_orphan_reap", "compression"])
def test_a_claim_of_a_session_ended_for_a_non_boundary_reason_is_not_demoted(seeded, reason):
    """★ The end REASON decides, not the mere fact of an end.

    Only a deliberate BOUNDARY (a reset, a rotation) ends the conversation, so only such a
    row's claim is dead work. A row ended for an ACCIDENTAL reason (``agent_close``,
    ``ws_orphan_reap``) is resumable: the lane's next message reopens that conversation. A
    COMPRESSION root is ended too, and it is the lineage root every turn's admission binds to
    ("compression advances the physical transcript, never the admission identity") — so its
    claim IS live work.
    """
    def seed(db, epoch):
        db.create_session(SESSION, source="telegram")
        admit(db, SESSION, "req-1")
        claimed = claim(db, SESSION)
        _end_session(db, reason=reason)
        return claimed

    _, store, _values = seeded(seed)
    epoch = store.runtime.current_epoch()

    assert store.admissions.recover(epoch=epoch) == 0
    assert _status(store) == ["started"]
