"""Property tests for the persistence and locking invariants ``agent.compaction.persistence`` owns.

Real objects only (no mocks): the commit fence on a hand-driven clock, the process attestation table,
the held-row coverage math an in-place archive trusts and the checkpoint gate's warn-once record.
"""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace

from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

from agent.compaction.persistence import locks, store
from agent.compaction.persistence.locks import CompressionCommitFence
from agent.compaction.persistence.store import ABSORBED_ROW_IDS, held_archive_coverage, newest_exact_held_id


class CommitFenceMachine(RuleBasedStateMachine):
    """Cancellation and commit admission exclude each other; the deadline never passes its cap, never moves
    back on an extension, and stays final once passed or cancelled."""

    def __init__(self) -> None:
        super().__init__()
        self.now = 1000.0
        self.fence = CompressionCommitFence(monotonic=lambda: self.now)
        self.hard: float | None = None
        self.cancel_won = False
        self.committed = False
        self.was_cancelled = False

    @initialize(total=st.floats(1.0, 600.0))
    def arm(self, total: float) -> None:
        self.fence.set_total_ceiling_seconds(total)

    @rule(dt=st.one_of(st.just(0.0), st.floats(0.0, 400.0)))
    def advance(self, dt: float) -> None:
        self.now += dt

    @rule(seconds=st.one_of(st.floats(-5.0, 0.0), st.floats(0.001, 300.0)))
    def extend(self, seconds: float) -> None:
        before = self.fence.deadline_monotonic
        alive = before is not None and not self.fence.deadline_exceeded and not self.fence.is_cancelled
        extended = self.fence.extend_deadline(seconds)
        after = self.fence.deadline_monotonic
        assert extended == (seconds > 0 and alive)
        if extended:
            assert before is not None and after is not None and after >= before
        else:
            assert after == before

    @rule(offset=st.floats(-50.0, 900.0))
    def cap(self, offset: float) -> None:
        self.hard = self.now + offset
        self.fence.cap_deadline_monotonic(self.hard)

    @rule()
    def cancel(self) -> None:
        won = self.fence.cancel_before_commit()
        assert won == (not self.committed)
        self.cancel_won = self.cancel_won or won

    @rule()
    def commit(self) -> None:
        expect = not (self.cancel_won or self.fence.is_cancelled)
        admitted = self.fence.begin_commit()
        assert admitted == expect
        if admitted:
            assert self.fence.commit_in_flight
            self.fence.finish_commit()
            assert not self.fence.commit_in_flight
            self.committed = True

    @rule()
    def revoke(self) -> None:
        self.fence.revoke_commit_admission()

    @invariant()
    def admission_and_cancellation_exclude_each_other(self) -> None:
        assert not (self.cancel_won and self.committed)

    @invariant()
    def deadline_never_passes_the_cap(self) -> None:
        deadline = self.fence.deadline_monotonic
        if self.hard is not None and deadline is not None:
            assert deadline <= self.hard

    @invariant()
    def cancellation_is_final(self) -> None:
        cancelled = self.fence.is_cancelled
        assert cancelled or not self.was_cancelled
        self.was_cancelled = cancelled


TestCommitFence = CommitFenceMachine.TestCase
TestCommitFence.settings = settings(max_examples=150, stateful_step_count=30, deadline=None)

_HOLDERS = tuple(f"property-holder-{i}" for i in range(4))


class AttestationMachine(RuleBasedStateMachine):
    """A holder reads as fenced exactly while its latest attestation is unwithdrawn and unlapsed."""

    def __init__(self) -> None:
        super().__init__()
        self.model: dict[str, bool] = {}

    @rule(holder=st.sampled_from(_HOLDERS), live=st.booleans())
    def attest(self, holder: str, live: bool) -> None:
        # An hour either way keeps the lapse decision clear of the time the step itself takes.
        locks.attest_in_place_fenced(holder, locks.lease_bound(3600.0 if live else -3600.0))
        self.model[holder] = live

    @rule(holder=st.sampled_from(_HOLDERS))
    def withdraw(self, holder: str) -> None:
        locks.withdraw(holder)
        self.model.pop(holder, None)

    @invariant()
    def fenced_matches_the_model(self) -> None:
        for holder in _HOLDERS:
            assert locks.is_in_place_fenced(holder) == self.model.get(holder, False), holder

    def teardown(self) -> None:
        for holder in _HOLDERS:
            locks.withdraw(holder)


TestAttestation = AttestationMachine.TestCase
TestAttestation.settings = settings(max_examples=100, stateful_step_count=25, deadline=None)


@given(st.one_of(st.none(), st.integers(), st.binary(), st.tuples(st.text())))
def test_only_a_string_holder_can_read_as_fenced(holder: object) -> None:
    locks.attest_in_place_fenced("property-string-holder", locks.lease_bound(3600.0))
    try:
        assert not locks.is_in_place_fenced(holder)
    finally:
        locks.withdraw("property-string-holder")


@given(st.floats(-3600.0, 3600.0))
def test_lease_bound_lapses_on_both_clocks_at_the_same_offset(ttl: float) -> None:
    wall, mono = time.time(), time.monotonic()
    bound = locks.lease_bound(ttl)
    assert abs((bound.wall - wall) - ttl) < 5.0
    assert abs((bound.monotonic - mono) - ttl) < 5.0


_ID = st.one_of(st.integers(1, 40), st.integers(1, 40), st.sampled_from([0, -3, True, False, None, "7", 2.0]))


@st.composite
def _held_rows(draw: st.DrawFn) -> list:
    """Transcript rows biased toward durable ids, with repairs, orphans, markers and stray non-dicts."""
    rows: list = []
    for _ in range(draw(st.integers(0, 12))):
        if draw(st.integers(0, 9)) == 0:
            rows.append(draw(st.sampled_from(["text", 3, None])))
            continue
        row: dict = {"role": draw(st.sampled_from(["user", "assistant", "tool"])), "content": "x"}
        if draw(st.booleans()):
            row["_row_id"] = draw(_ID)
        if draw(st.integers(0, 3)) == 0:
            row[ABSORBED_ROW_IDS] = draw(st.lists(_ID, max_size=3))
        if draw(st.integers(0, 6)) == 0:
            row["_projected_orphan"] = True
        if draw(st.booleans()):
            row["_db_persisted"] = True
        rows.append(row)
    return rows


def _positive(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


@given(_held_rows(), st.one_of(st.none(), _held_rows()))
def test_held_coverage_names_each_durable_row_once_and_leaves_the_rest_unresolved(messages, tail) -> None:
    covered, unresolved = held_archive_coverage(messages, tail)
    rows = [row for batch in (messages, tail or []) for row in batch
            if isinstance(row, dict) and not row.get("_projected_orphan")]
    named = [value for row in rows for value in (row.get("_row_id"), *(row.get(ABSORBED_ROW_IDS) or ()))
             if _positive(value)]
    assert len(covered) == len(set(covered))
    assert all(_positive(value) for value in covered)
    assert set(covered) == set(named)
    assert covered == sorted(covered, key=named.index)  # first-seen order: the commit keeps transcript order
    expected_unresolved = [row for row in rows if not _positive(row.get("_row_id"))]
    assert len(unresolved) == len(expected_unresolved)
    assert all(a is b for a, b in zip(unresolved, expected_unresolved))


@given(_held_rows(), st.one_of(st.none(), _held_rows()))
def test_newest_exact_held_id_is_the_highest_id_that_still_names_its_row(messages, tail) -> None:
    exact = [row["_row_id"] for row in messages
             if isinstance(row, dict) and row.get("_db_persisted") and _positive(row.get("_row_id"))]
    exact += [row["_row_id"] for row in tail or () if isinstance(row, dict) and _positive(row.get("_row_id"))]
    newest = newest_exact_held_id(messages, tail)
    assert newest == (max(exact) if exact else None)
    if newest is not None:
        assert newest in exact and all(newest >= value for value in exact)


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.authorities: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        args = record.args if isinstance(record.args, tuple) else ()
        self.authorities.append(str(args[0]) if args else "")


@given(st.lists(st.sampled_from(["prune", "micro", "native", "summary"]), max_size=12))
def test_checkpoint_gate_counts_every_suppression_and_warns_once_per_authority(calls: list[str]) -> None:
    authorities = [f"property-authority-{name}" for name in calls]
    agent = SimpleNamespace(_checkpoint_gate_suppression_count=0)
    handler = _Records()
    logger = logging.getLogger("agent.compaction.conversation_compression")
    logger.addHandler(handler)
    try:
        for authority in authorities:
            store._record_checkpoint_gate_suppression(agent, authority)
    finally:
        logger.removeHandler(handler)
        store._checkpoint_gate_warned.difference_update(authorities)
    assert getattr(agent, "_checkpoint_gate_suppression_count", 0) == len(authorities)
    assert handler.authorities == list(dict.fromkeys(authorities))
