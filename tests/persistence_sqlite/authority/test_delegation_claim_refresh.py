"""Persistence regressions for the mid-turn steer claim hold (Fix A defect fix).

Covers the durable-ledger contract the gateway's steer settle pass relies on:
``refresh_delivery_claim`` renews an active claim's lease without spending a
delivery attempt, a held-and-renewed claim keeps the row out of the orphan
sweep for as long as the holder refreshes (buffers of 60 s, 300 s and 600 s
under a simulated clock), and a holder that dies stops refreshing so the
normal stale-claim recovery path re-offers the result. Uses the repo's
existing persistence fixtures (``backend``/``scope_a``/``clock``) and the
same seed/dump helpers as ``test_coordination_delegations``.
"""

from __future__ import annotations

import sqlite3

import pytest

from persistence.authority.coordination import (
    DELEGATION_CLAIM_STALE_SECONDS,
    DELEGATION_MAX_DELIVERY_ATTEMPTS,
    DELEGATION_ORPHAN_STALE_SECONDS,
    RecordedOwner,
)
from tests.persistence_sqlite.authority.conftest import NOW
from tests.persistence_sqlite.authority.test_coordination_delegations import (
    LIVE_PID,
    LIVE_STARTED,
    row,
    seed_rows,
)
from tests.persistence_sqlite.conftest import store_for

pytestmark = pytest.mark.usefixtures("clock")


def _seeded_coord(backend, scope, rows):
    """Seed the ledger rows first, then open the coordination store (matches the ``_ready`` pattern)."""
    seed_rows(store_for(scope), rows)
    return backend.open(scope).coordination


def _raw(backend, scope, delegation_id):
    path = store_for(scope)
    with sqlite3.connect(path) as conn:
        return conn.execute(
            "SELECT delivery_state, delivery_attempts, delivery_claim, delivery_claimed_at, updated_at, delivered_at "
            "FROM async_delegations WHERE delegation_id=?",
            (delegation_id,),
        ).fetchone()


def _held_pending_row(delegation_id="deleg-hold", **overrides):
    """A terminal, pending-delivery row owned by the LIVE process (gateway holds its own steers).

    Built by starting from the schema-correct ``row()`` defaults and overriding via ``dict.update`` so the
    seed stays in lock-step with the ledger schema without keyword-arg fragility.
    """
    base = row(delegation_id)
    base.update({
        "owner_pid": LIVE_PID,
        "owner_started_at": LIVE_STARTED,
        "delivery_state": "pending",
        "delivery_attempts": 0,
        "delivery_claim": None,
        "delivery_claimed_at": None,
        "updated_at": NOW - (DELEGATION_ORPHAN_STALE_SECONDS + 5),
    })
    base.update(overrides)
    return base


def test_refresh_renews_lease_without_spending_an_attempt(backend, scope_a, clock):
    """The core Fix A guarantee: refresh bumps claimed_at+updated_at, attempts unchanged, claim intact."""
    coord = _seeded_coord(backend, scope_a, [_held_pending_row()])
    assert coord.claim_delivery(delegation_id="deleg-hold", claim_id="gw:1") is True
    before = _raw(backend, scope_a, "deleg-hold")
    assert before[1] == 1  # claim spent one attempt

    clock.now += 30  # lease ages a little
    assert coord.refresh_delivery_claim(delegation_id="deleg-hold", claim_id="gw:1") is True
    after = _raw(backend, scope_a, "deleg-hold")
    assert after[1] == 1, "refresh must NOT spend a delivery attempt"
    assert after[2] == "gw:1", "refresh must keep the same claim"
    assert after[3] > before[3], "refresh must renew delivery_claimed_at"
    assert after[4] > before[4], "refresh must renew updated_at (keeps row out of orphan stale window)"
    assert after[0] == "pending"


def test_refresh_with_wrong_claim_id_is_refused(backend, scope_a, clock):
    coord = _seeded_coord(backend, scope_a, [_held_pending_row()])
    assert coord.claim_delivery(delegation_id="deleg-hold", claim_id="gw:1") is True
    before = _raw(backend, scope_a, "deleg-hold")
    assert coord.refresh_delivery_claim(delegation_id="deleg-hold", claim_id="other:999") is False
    after = _raw(backend, scope_a, "deleg-hold")
    assert after == before, "a mismatched claim must not touch the row"


def test_refresh_on_non_pending_row_is_refused(backend, scope_a, clock):
    coord = _seeded_coord(backend, scope_a, [_held_pending_row(delivery_state="delivered")])
    assert coord.refresh_delivery_claim(delegation_id="deleg-hold", claim_id="gw:1") is False


@pytest.mark.parametrize("buffer_seconds", [60, 300, 600])
def test_held_renewed_claim_is_invisible_to_orphan_sweep(backend, scope_a, clock, buffer_seconds):
    """A steer-buffered result whose claim is renewed stays pending and sweep-invisible for the whole buffer."""
    coord = _seeded_coord(backend, scope_a, [_held_pending_row()])
    assert coord.claim_delivery(delegation_id="deleg-hold", claim_id="gw:1") is True

    # The watcher's settle pass renews on every tick; simulate the buffer span by advancing the clock
    # and refreshing, exactly as _settle_steered_completions does each pass.
    elapsed = 0.0
    while elapsed < buffer_seconds:
        step = min(30.0, buffer_seconds - elapsed)
        clock.now += step
        elapsed += step
        assert coord.refresh_delivery_claim(delegation_id="deleg-hold", claim_id="gw:1") is True
        # After each renewal the row must not be an orphan candidate, however long the buffer has been.
        candidates = coord.list_orphan_completions(now=clock.now)
        assert "deleg-hold" not in {c.delegation_id for c in candidates}, (
            f"held row re-entered the orphan sweep after {elapsed:.0f}s"
        )
    state, attempts, claim, _claimed_at, _updated, _delivered = _raw(backend, scope_a, "deleg-hold")
    assert (state, attempts, claim) == ("pending", 1, "gw:1")


def test_orphan_sweep_repeatedly_does_not_touch_a_held_row(backend, scope_a, clock):
    """Many sweeps over a long buffer: the held, renewed row is never re-offered (idempotent no-op)."""
    coord = _seeded_coord(backend, scope_a, [_held_pending_row()])
    assert coord.claim_delivery(delegation_id="deleg-hold", claim_id="gw:1") is True
    dead = frozenset({RecordedOwner(pid=LIVE_PID, started_at=LIVE_STARTED)})
    for _ in range(5):
        clock.now += 120  # 600 s total
        assert coord.refresh_delivery_claim(delegation_id="deleg-hold", claim_id="gw:1") is True
        offered = coord.sweep_orphaned_completions(
            now=clock.now, dead_owners=dead, lost_ids=frozenset({"deleg-hold"}),
        )
        assert offered == (), "a held, freshly-renewed claim must never be swept even if flagged lost"
    state, attempts, claim, *_ = _raw(backend, scope_a, "deleg-hold")
    assert (state, attempts, claim) == ("pending", 1, "gw:1")


def test_dead_holder_stops_refreshing_and_sweep_recovers(backend, scope_a, clock):
    """Requirement 4: a gateway that dies stops refreshing; the stale claim lets recovery re-offer the result."""
    coord = _seeded_coord(backend, scope_a, [_held_pending_row()])
    assert coord.claim_delivery(delegation_id="deleg-hold", claim_id="gw:1") is True

    # Holder dies: no more refreshes. Age the claim past the stale threshold.
    clock.now += DELEGATION_CLAIM_STALE_SECONDS + 10
    dead = frozenset({RecordedOwner(pid=LIVE_PID, started_at=LIVE_STARTED)})
    offered = coord.sweep_orphaned_completions(now=clock.now, dead_owners=dead)
    assert [item.delegation_id for item in offered] == ["deleg-hold"], (
        "a stale held claim from a dead holder must be recoverable by the sweep"
    )
    state, attempts, claim, *_ = _raw(backend, scope_a, "deleg-hold")
    assert state == "pending", "recovery re-offers but must not mark the row delivered"


def test_complete_with_original_claim_id_settles_delivery(backend, scope_a, clock):
    """Requirement 3: consumption settles with the ORIGINAL claim id the steer was made under."""
    coord = _seeded_coord(backend, scope_a, [_held_pending_row()])
    assert coord.claim_delivery(delegation_id="deleg-hold", claim_id="gw:original") is True
    clock.now += 45
    assert coord.refresh_delivery_claim(delegation_id="deleg-hold", claim_id="gw:original") is True

    assert coord.complete_delivery(delegation_id="deleg-hold", claim_id="gw:original") is True
    state, attempts, claim, claimed_at, _updated, delivered_at = _raw(backend, scope_a, "deleg-hold")
    assert state == "delivered"
    assert claim is None and claimed_at is None, "ack clears the claim"
    assert delivered_at is not None
    assert attempts == 1, "ack does not spend an extra attempt"

    # A second complete (duplicate ack) is a no-op: the row is no longer pending.
    assert coord.complete_delivery(delegation_id="deleg-hold", claim_id="gw:original") is False


def test_complete_with_wrong_claim_id_does_not_settle(backend, scope_a, clock):
    coord = _seeded_coord(backend, scope_a, [_held_pending_row()])
    assert coord.claim_delivery(delegation_id="deleg-hold", claim_id="gw:original") is True
    assert coord.complete_delivery(delegation_id="deleg-hold", claim_id="gw:wrong") is False
    state, _attempts, claim, *_ = _raw(backend, scope_a, "deleg-hold")
    assert state == "pending" and claim == "gw:original"


def test_release_frees_claim_and_keeps_attempt_count(backend, scope_a, clock):
    """Re-offer path: release under the original claim frees the row for a clean re-claim; attempts are kept."""
    coord = _seeded_coord(backend, scope_a, [_held_pending_row()])
    assert coord.claim_delivery(delegation_id="deleg-hold", claim_id="gw:original") is True
    assert coord.release_delivery(delegation_id="deleg-hold", claim_id="gw:original") is True
    state, attempts, claim, claimed_at, *_ = _raw(backend, scope_a, "deleg-hold")
    assert state == "pending"
    assert claim is None and claimed_at is None
    assert attempts == 1, "release does not refund the attempt (claim time counts it)"

    # A fresh consumer can now claim cleanly.
    assert coord.claim_delivery(delegation_id="deleg-hold", claim_id="gw:second") is True
    state, attempts, claim, *_ = _raw(backend, scope_a, "deleg-hold")
    assert state == "pending" and claim == "gw:second" and attempts == 2


def test_attempt_budget_converges_to_dropped(backend, scope_a, clock):
    """Eight spent attempts with the last holder releasing converge the row to terminal ``dropped``."""
    coord = _seeded_coord(backend, scope_a, [_held_pending_row(delivery_attempts=DELEGATION_MAX_DELIVERY_ATTEMPTS - 1)])
    assert coord.claim_delivery(delegation_id="deleg-hold", claim_id="gw:last") is True  # now at budget (8)
    assert coord.release_delivery(delegation_id="deleg-hold", claim_id="gw:last") is True
    state, _attempts, claim, *_ = _raw(backend, scope_a, "deleg-hold")
    assert state == "dropped" and claim is None


def test_refresh_then_complete_preserves_single_delivery(backend, scope_a, clock):
    """No loss / no duplication: renew many times, ack once -> exactly one delivered settlement."""
    coord = _seeded_coord(backend, scope_a, [_held_pending_row()])
    assert coord.claim_delivery(delegation_id="deleg-hold", claim_id="gw:1") is True
    for _ in range(10):
        clock.now += 20
        assert coord.refresh_delivery_claim(delegation_id="deleg-hold", claim_id="gw:1") is True
    assert coord.complete_delivery(delegation_id="deleg-hold", claim_id="gw:1") is True
    state, attempts, _claim, _claimed, _updated, delivered_at = _raw(backend, scope_a, "deleg-hold")
    assert (state, attempts) == ("delivered", 1)
    assert delivered_at is not None
    # Replay/sweep must not resurrect a delivered row.
    assert coord.take_replayable_completions() == ()
    assert coord.sweep_orphaned_completions(
        now=clock.now + DELEGATION_ORPHAN_STALE_SECONDS + 1,
        dead_owners=frozenset({RecordedOwner(pid=LIVE_PID, started_at=LIVE_STARTED)}),
    ) == ()