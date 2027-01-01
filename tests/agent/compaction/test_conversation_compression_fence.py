"""Hypothesis property and stateful tests for ``CompressionCommitFence`` (no mocks)."""

from __future__ import annotations

import time

from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

from agent.compaction.conversation_compression_fence import CompressionCommitFence


@given(
    ceiling=st.floats(min_value=1.0, max_value=3600.0, allow_nan=False, allow_infinity=False),
    hard_cap_delta=st.floats(min_value=0.5, max_value=7200.0, allow_nan=False, allow_infinity=False),
    ext=st.floats(min_value=0.1, max_value=10_000.0, allow_nan=False, allow_infinity=False),
)
def test_extend_deadline_never_exceeds_hard_cap(ceiling: float, hard_cap_delta: float, ext: float):
    fence = CompressionCommitFence(total_ceiling_seconds=ceiling)
    hard_cap = time.monotonic() + hard_cap_delta
    fence.cap_deadline_monotonic(hard_cap)
    fence.extend_deadline(ext)
    dl = fence.deadline_monotonic
    assert dl is not None
    assert dl <= hard_cap + 1e-6


class CommitFenceStateMachine(RuleBasedStateMachine):
    """Stateful Hypothesis model verifying commit-vs-cancel mutual exclusion & deferred lock release."""

    def __init__(self) -> None:
        super().__init__()
        self.fence = CompressionCommitFence(total_ceiling_seconds=3600.0)
        self.in_commit = False
        self.committed = False
        self.cancelled_won = False
        self.release_calls = 0

        def _release() -> None:
            self.release_calls += 1

        self._release = _release
        self.registered = False

    def teardown(self) -> None:
        if self.in_commit:
            self.fence.finish_commit()
            self.in_commit = False

    @rule()
    @precondition(lambda self: not self.in_commit)
    def begin_commit(self) -> None:
        admitted = self.fence.begin_commit()
        if admitted:
            assert not self.cancelled_won
            self.in_commit = True
            self.committed = True
        else:
            assert self.fence.is_cancelled

    @rule()
    @precondition(lambda self: self.in_commit)
    def finish_commit(self) -> None:
        self.fence.finish_commit()
        self.in_commit = False

    @rule()
    def try_cancel(self) -> None:
        res = self.fence.try_cancel_before_commit()
        if self.in_commit:
            assert res is None
        elif self.committed:
            assert res is False
        else:
            assert res is True
            self.cancelled_won = True

    @rule()
    def revoke_admission(self) -> None:
        releases_before = self.release_calls
        self.fence.revoke_commit_admission()
        if self.in_commit:
            # Must never free the durable lock mid-commit.
            assert self.release_calls == releases_before
        else:
            self.cancelled_won = not self.committed

    @rule()
    @precondition(lambda self: not self.registered)
    def register_release(self) -> None:
        self.registered = True
        self.fence.register_cancelled_lock_release(self._release)

    @rule()
    def touch_progress(self) -> None:
        self.fence.touch_progress()
        assert self.fence.progress_observed

    @invariant()
    def mutual_exclusion_and_lock_free_visibility(self) -> None:
        assert not (self.committed and self.cancelled_won)
        assert self.fence.commit_in_flight == self.in_commit


TestCommitFenceStateMachine = CommitFenceStateMachine.TestCase
TestCommitFenceStateMachine.settings = settings(max_examples=100, stateful_step_count=25)
