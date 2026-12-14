"""Ownership leases for replaceable runtime registrations.

The plugin registries are replaceable process-global slots: the same
provider singleton is registered again on every reload, and an unload may
run in arbitrary order (a plugin unloads itself while a newer generation
from another manager is already live). ``registration_lifecycle`` models
those registrations as *generations* linked by the identity of the value
each one replaced.

What these tests pin is the class of bug the coordinator exists to
prevent: an older generation restoring over a newer one (registry-level
CAS cannot tell two generations that share one object apart), a lost
restore (the slot keeps the dead generation's value), a duplicated
finalize (double unload tears down live state twice), and a leaked slot
(the coordinator grows without bound as plugins reload).
"""

from __future__ import annotations

import threading
from collections import Counter

import pytest

from registration_lifecycle import ReplacementCoordinator, same_registration

SLOT = ("tool", "scope", "name")


@pytest.fixture
def coordinator():
    """A fresh coordinator: the module singleton is shared by the process."""
    return ReplacementCoordinator()


class RestoreLog:
    """A caller's ``restore``: record what the coordinator hands back."""

    def __init__(self):
        self.restored = []

    def __call__(self, replacement):
        self.restored.append(replacement)
        return True


class FinalizeLog:
    def __init__(self):
        self.finalized = []

    def __call__(self):
        self.finalized.append(True)


def chain(coordinator, *values, restore=None, finalize=None):
    """Acquire one generation per value, each replacing the previous."""
    restore = restore or RestoreLog()
    finalize = finalize or FinalizeLog()
    leases = []
    previous = "v0"
    for current in values:
        leases.append(coordinator.acquire(
            SLOT, current=current, previous=previous, restore=restore, finalize=finalize))
        previous = current
    return leases, restore, finalize


# --- identity, not equality -----------------------------------------------------


def test_same_registration_is_identity_not_equality():
    """Two distinct-but-equal values are two registrations: a registry keyed
    by object identity must not treat a look-alike as the live generation."""
    left, right = object(), object()

    assert same_registration(left, left)
    assert not same_registration(left, right)
    prefix, suffix = "liv", "e"
    # Runtime-built, not constant-folded: equal text, genuinely two objects.
    twin_a, twin_b = prefix + suffix, prefix + suffix
    assert twin_a == twin_b == "live"
    assert not same_registration(twin_a, twin_b)
    assert same_registration(None, None)


def test_same_registration_compares_tuples_element_wise_by_identity():
    """Registry snapshots are tuples; the same tuple CONTENT rebuilt is a new
    registration, but one shared element keeps two snapshots related."""
    a, b, c = object(), object(), object()

    assert same_registration((a, b), (a, b))
    assert not same_registration((a, b), (a, c))
    assert not same_registration((a,), (a, a))  # length counts
    assert not same_registration((a, (b, c)), (a, (b, b)))  # nested, element-wise
    assert not same_registration((a, b), a)  # a tuple is not its element


# --- acquire: linking generations -------------------------------------------------


def test_acquire_links_the_lease_it_replaces(coordinator):
    """A generation links the live lease whose value it replaced — that link
    is what dispose walks back to find the value to restore."""
    first = coordinator.acquire(SLOT, current="v1", previous="v0", restore=lambda v: None)
    second = coordinator.acquire(SLOT, current="v2", previous="v1", restore=lambda v: None)

    assert second.predecessor is first
    assert first.predecessor is None  # nothing live held "v0"


def test_acquire_without_a_matching_predecessor_restores_its_own_previous(coordinator):
    """A registration whose ``previous`` no live lease holds links nothing,
    so dispose restores the ``previous`` it was given — how a slot returns
    to its pre-registration value."""
    restore = RestoreLog()
    lease = coordinator.acquire(SLOT, current="v1", previous="v0", restore=restore)

    assert lease.predecessor is None

    lease.dispose()
    assert restore.restored == ["v0"]


def test_acquire_matches_the_most_recent_live_generation_only(coordinator):
    """Two live generations, one older holder of the same value: a new lease
    links the LAST matching active lease, so restore lands on the value the
    registry actually held just before."""
    first = coordinator.acquire(SLOT, current="v1", previous="v0", restore=lambda v: None)
    interleaved = coordinator.acquire(SLOT, current="v2", previous="v1", restore=lambda v: None)
    third = coordinator.acquire(SLOT, current="v3", previous="v1", restore=lambda v: None)

    assert third.predecessor is first  # not the newer, non-matching generation
    assert interleaved.predecessor is first


def test_a_dead_generation_is_never_a_predecessor(coordinator):
    """After a generation unloads, its value is gone: a later registration
    naming it links nothing and restores its own previous instead."""
    first = coordinator.acquire(SLOT, current="v1", previous="v0", restore=lambda v: None)
    first.dispose()

    restore = RestoreLog()
    second = coordinator.acquire(SLOT, current="v2", previous="v1", restore=restore)
    assert second.predecessor is None

    second.dispose()
    assert restore.restored == ["v1"]


# --- dispose: restore, finalize, prune --------------------------------------------


def test_lifo_dispose_restores_the_nearest_live_predecessor(coordinator):
    """The documented unload order: each generation restores the one below
    it, ending at the value that predated the whole chain."""
    leases, restore, finalize = chain(coordinator, "v1", "v2", "v3")

    leases[2].dispose()
    leases[1].dispose()
    leases[0].dispose()

    assert restore.restored == ["v2", "v1", "v0"]
    assert len(finalize.finalized) == 3


def test_disposing_a_non_latest_generation_restores_nothing(coordinator):
    """The CAS hole the module comment names: an older generation sharing the
    newer one's object identity must not mutate the slot — only the LATEST
    live generation may."""
    obj = object()
    older = coordinator.acquire(SLOT, current=obj, previous="v0", restore=lambda v: None)
    newer_restore = RestoreLog()
    newer = coordinator.acquire(SLOT, current=obj, previous=obj, restore=newer_restore)

    older.dispose()  # a reload swapped generations; the OLDER owner unloads first

    assert newer_restore.restored == []  # the slot keeps the live generation untouched
    assert older.active is False

    newer.dispose()
    assert newer_restore.restored == ["v0"]  # the chain dead-ends at the original value


def test_out_of_order_unload_walks_past_dead_predecessors(coordinator):
    """Unload order is arbitrary: disposing the latest generation walks the
    predecessor chain back to the nearest still-live one, skipping the dead
    generations in between."""
    leases, restore, _ = chain(coordinator, "v1", "v2", "v3")

    leases[1].dispose()  # the middle generation unloads first: no restore at all
    assert restore.restored == []

    leases[2].dispose()
    leases[0].dispose()

    assert restore.restored == ["v1", "v0"]  # v2 is skipped: dead; v1 is the nearest live


def test_a_fully_dead_chain_restores_the_original_value(coordinator):
    """When every predecessor has already unloaded, the walk dead-ends and
    the value predating the FIRST generation is restored — not the middle
    generation's stale value."""
    leases, restore, _ = chain(coordinator, "v1", "v2", "v3")

    leases[0].dispose()  # not latest: silent
    leases[1].dispose()  # not latest: silent
    leases[2].dispose()  # latest, but the whole chain below is dead

    assert restore.restored == ["v0"]


def test_a_rejected_restore_does_not_block_disposal(coordinator):
    """The caller's restore reports success; the coordinator ignores the
    verdict — finalize and slot pruning run regardless, or a refused CAS
    would leak the whole generation."""
    finalize = FinalizeLog()
    lease = coordinator.acquire(SLOT, current="v1", previous="v0",
                                restore=lambda v: False,  # the registry refused the CAS
                                finalize=finalize)

    lease.dispose()

    assert finalize.finalized == [True]
    assert SLOT not in coordinator._active


def test_a_raising_restore_still_finalizes_and_prunes(coordinator):
    """``restore -> finalize -> prune`` each run even when an earlier step
    raises: a failing restore must not strand the slot or skip teardown."""

    def boom(value):
        raise RuntimeError("registry down")

    finalize = FinalizeLog()
    lease = coordinator.acquire(SLOT, current="v1", previous="v0",
                                restore=boom, finalize=finalize)

    with pytest.raises(RuntimeError):
        lease.dispose()

    assert finalize.finalized == [True]
    assert lease.active is False


def test_double_dispose_is_a_noop(coordinator):
    """The same unload running twice (a release path plus an explicit
    dispose) must tear down exactly once."""
    restore = RestoreLog()
    finalize = FinalizeLog()
    lease = coordinator.acquire(SLOT, current="v1", previous="v0",
                                restore=restore, finalize=finalize)

    lease.dispose()
    lease.dispose()

    assert finalize.finalized == [True]
    assert restore.restored == ["v0"]


def test_the_slot_is_pruned_when_its_last_generation_dies(coordinator):
    """Reloads churn generations; a slot whose leases are all dead is
    removed from the bookkeeping instead of accumulating forever."""
    lease = coordinator.acquire(SLOT, current="v1", previous="v0", restore=lambda v: None)
    assert SLOT in coordinator._active

    lease.dispose()

    assert SLOT not in coordinator._active
    # A fresh registration on the same slot starts a new, unlinked chain.
    fresh = coordinator.acquire(SLOT, current="v2", previous="v1", restore=lambda v: None)
    assert fresh.predecessor is None


def test_the_same_provider_can_be_registered_again_after_its_generation_unloads(
        coordinator):
    """The module's headline contract: registration generations, not just
    value identity — the same singleton re-registers after the older
    generation unloaded, and the new one restores independently."""
    first_restore = RestoreLog()
    first = coordinator.acquire(SLOT, current="v1", previous="v0", restore=first_restore)
    provider = first.current
    first.dispose()

    second_restore = RestoreLog()
    second = coordinator.acquire(SLOT, current=provider, previous="v0", restore=second_restore)
    assert second.predecessor is None
    second.dispose()

    assert first_restore.restored == ["v0"]
    assert second_restore.restored == ["v0"]


def test_a_restore_that_registers_a_replacement_keeps_that_generation(coordinator):
    """Reload-on-restore: the restore callback itself acquires the next
    generation. Disposal prunes only the DEAD leases, so the newly
    registered generation survives its parent's teardown."""
    restore = RestoreLog()
    holder = {}

    def registering_restore(value):
        restore(value)
        holder["next"] = coordinator.acquire(
            SLOT, current="v2", previous="v1", restore=restore)
        return True

    coordinator.acquire(SLOT, current="v1", previous="v0",
                        restore=registering_restore).dispose()

    holder["next"].dispose()

    # MEASURED: the replacement restores "v1", its OWN previous — by the time
    # it links, the parent generation is already marked dead, and only ACTIVE
    # generations are predecessors. The parent was the one that restored v0.
    assert restore.restored == ["v0", "v1"]
    assert SLOT not in coordinator._active


# --- transaction --------------------------------------------------------------------


def test_a_transaction_wraps_snapshot_write_and_attach(coordinator):
    """The loader's ``_serialized_replacement``: snapshot -> write -> acquire
    is one transaction, and disposing inside it is the same atomic scope."""
    restore = RestoreLog()
    with coordinator.transaction():
        first = coordinator.acquire(SLOT, current="v1", previous="v0", restore=restore)
        second = coordinator.acquire(SLOT, current="v2", previous="v1", restore=restore)
        second.dispose()

    assert restore.restored == ["v1"]

    first.dispose()
    assert restore.restored == ["v1", "v0"]


def test_transactions_nest(coordinator):
    """The lock is reentrant: a transaction body may dispose a lease whose
    restore callback runs its own transaction (the documented nested
    snapshot path)."""
    inner_done = []

    def restore(value):
        with coordinator.transaction():
            inner_done.append(value)
        return True

    with coordinator.transaction():
        coordinator.acquire(SLOT, current="v1", previous="v0", restore=restore).dispose()

    assert inner_done == ["v0"]


# --- concurrency ---------------------------------------------------------------------


def _run_workers(coordinator, workers, body):
    threads = [threading.Thread(target=body, args=(i,)) for i in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def test_concurrent_acquire_then_reverse_dispose_is_lossless(coordinator):
    """Plugins reload on worker threads: the ACQUIRE phase races, then the
    releases run in strict REVERSE arrival order (the only order in which
    every generation is the latest at its own disposal). Each generation
    restores exactly the value it replaced — nothing is inherited from a
    neighbour through the race."""
    workers = 8
    acquired = threading.Barrier(workers)
    disposing = threading.Barrier(workers)
    order_lock = threading.Lock()
    ranks = {}  # thread index -> acquisition-arrival rank
    taken = [False] * workers
    turn = threading.Condition()
    finalized = []
    restored = []
    guard = threading.Lock()

    def work(index):
        acquired.wait()

        def rec(replacement):
            with guard:
                restored.append((index, replacement))
            return True

        lease = coordinator.acquire(
            SLOT, current=object(), previous=f"prev-{index}",
            restore=rec, finalize=lambda: finalized.append(index))
        with order_lock:
            ranks[index] = len(ranks)
        disposing.wait()
        # The coordinator's "latest live" is the last ARRIVED generation, so
        # the full chain of restores only unwinds in reverse arrival order.
        with turn:
            while not all(taken[r] for r in range(ranks[index] + 1, workers)):
                turn.wait()
            lease.dispose()
            taken[ranks[index]] = True
            turn.notify_all()

    _run_workers(coordinator, workers, work)

    # Every generation is torn down exactly once...
    assert Counter(finalized) == Counter(range(workers))
    # ...and every one restored its OWN previous — identity-linked, never a
    # neighbour's value.
    assert sorted(restored) == sorted((i, f"prev-{i}") for i in range(workers))
    # No slot leaks behind the churn.
    assert SLOT not in coordinator._active


def test_concurrent_acquire_and_dispose_never_loses_or_duplicates_teardown(coordinator):
    """The unordered race: generations acquire and release with no ordering
    guarantee. The invariants that must hold regardless of arrival order:
    each generation finalizes exactly once, each generation restores at most
    once and only its OWN previous, and the slot is empty afterwards."""
    workers = 8
    acquired = threading.Barrier(workers)
    released = threading.Barrier(workers)
    finalized = []
    restored = []
    guard = threading.Lock()

    def work(index):
        acquired.wait()

        def rec(replacement):
            with guard:
                restored.append((index, replacement))
            return True

        lease = coordinator.acquire(
            SLOT, current=object(), previous=f"prev-{index}",
            restore=rec,
            finalize=lambda: (guard.acquire(), finalized.append(index), guard.release()))
        released.wait()
        lease.dispose()

    _run_workers(coordinator, workers, work)

    assert Counter(finalized) == Counter(range(workers))
    # No generation restores twice, and no generation restores a value it did
    # not itself replace: every restored pair carries its own index.
    assert len(restored) == len(set(restored))
    assert all(str(index) == value.removeprefix("prev-") for index, value in restored)
    assert SLOT not in coordinator._active