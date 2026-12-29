"""Queue cleanup authority: provenance, not text; and no wildcard round.

Independent review finding HGA-04 on PR #149859.

The extracted cleanup helper authorized deletion when ``event_round is None`` — a wildcard that
made any untagged queue entry removable by any round. Combined with a text-prefix recognition
check, an ordinary user message whose text merely began with the continuation prefix could be
deleted.

Invariant under test:

    Deletion requires the exact round the command committed against, carried as provenance the
    enqueue path set. Recognition by text alone never authorizes removal, and a missing round
    blocks nothing at enqueue time (or a legacy event would suppress the new goal's continuation).
"""

from __future__ import annotations

class _Event:
    """A queue entry as the runner stores it."""

    def __init__(self, text: str = "", round_key: object = None, internal: bool = False) -> None:
        self.text = text
        self._goal_round = round_key
        self.internal = internal


class _Adapter:
    def __init__(self, pending=None) -> None:
        self._pending_messages = pending if pending is not None else {}


class _Conversation:
    def __init__(self, events) -> None:
        self.queued_events = events


class _SessionState:
    def __init__(self, events) -> None:
        self.conversation = _Conversation(events)


def _cleanup(overflow, adapter=None, round_key: object = "A"):
    from gateway.run_goal_queue import clear_pending_continuations

    events = list(overflow)
    state = _SessionState(events)
    removed = clear_pending_continuations(
        "k", adapter or _Adapter(), lambda _k: events, lambda _k: state, round_key)
    return removed, state.conversation.queued_events


class TestDeletionRequiresExactProvenance:
    def test_untagged_event_survives_scoped_cleanup(self):
        untagged = _Event("[Continuing toward your standing goal]\nGoal: legacy")
        removed, kept = _cleanup([untagged])

        assert removed == 0
        assert kept == [untagged]

    def test_user_message_with_goal_prefix_survives_cleanup(self):
        """The review's exact probe: ordinary text, no round, still a user's message."""
        ordinary = _Event("[Continuing toward your standing goal]\nGoal: my ordinary message",
                          internal=False)
        removed, kept = _cleanup([ordinary])

        assert removed == 0, "an ordinary message was deleted for its text"
        assert kept == [ordinary]

    def test_empty_round_does_not_authorize_cleanup(self):
        tagged = _Event("goal continuation", round_key="")
        removed, kept = _cleanup([tagged], round_key="A")

        assert removed == 0
        assert kept == [tagged]

    def test_malformed_round_does_not_authorize_cleanup(self):
        for bad in (123, b"A", ["A"], object()):
            tagged = _Event("goal continuation", round_key=bad)
            removed, kept = _cleanup([tagged], round_key="A")
            assert removed == 0, f"round {bad!r} authorized a deletion"
            assert kept == [tagged]

    def test_no_round_key_authorizes_nothing(self):
        tagged = _Event("goal continuation", round_key="A")
        removed, kept = _cleanup([tagged], round_key=None)

        assert removed == 0
        assert kept == [tagged]

    def test_exact_round_cleanup_preserves_other_rounds(self):
        mine = _Event("goal continuation", round_key="A")
        theirs = _Event("goal continuation", round_key="B")
        removed, kept = _cleanup([mine, theirs], round_key="A")

        assert removed == 1
        assert kept == [theirs]

    def test_duplicate_cleanup_preserves_fifo_order(self):
        a1 = _Event("goal continuation", round_key="A")
        other = _Event("user message")
        a2 = _Event("goal continuation", round_key="A")

        removed, kept = _cleanup([a1, other, a2], round_key="A")
        assert removed == 2
        assert kept == [other]

        # Idempotent: nothing left to remove, and the survivor is untouched.
        removed_again, kept_again = _cleanup(kept, round_key="A")
        assert removed_again == 0
        assert kept_again == [other]

    def test_pending_and_overflow_use_identical_authority_rules(self):
        """The adapter slot and the overflow queue must not disagree about who may be deleted."""
        from gateway.run_goal_queue import clear_pending_continuations

        pending_untagged = _Event("[Continuing toward your standing goal]\nGoal: legacy")
        adapter = _Adapter({"k": pending_untagged})
        events: list = []
        state = _SessionState(events)

        removed = clear_pending_continuations("k", adapter, lambda _k: events, lambda _k: state, "A")

        assert removed == 0
        assert adapter._pending_messages == {"k": pending_untagged}

    def test_a_tagged_pending_slot_is_still_cleared(self):
        from gateway.run_goal_queue import clear_pending_continuations

        tagged = _Event("goal continuation", round_key="A")
        adapter = _Adapter({"k": tagged})
        events: list = []
        state = _SessionState(events)

        removed = clear_pending_continuations("k", adapter, lambda _k: events, lambda _k: state, "A")

        assert removed == 1
        assert adapter._pending_messages == {}


class TestEnqueueDedupIsNotSuppressedByLegacyEvents:
    def test_legacy_event_does_not_suppress_new_round(self):
        """An untagged event is not this round's wake, so the new round must still enqueue."""
        from gateway.run_goal_queue import is_authorized_goal_round

        legacy = _Event("goal continuation", round_key=None)
        assert is_authorized_goal_round(legacy, "B") is False

    def test_recognition_and_authority_are_separate(self):
        """Text recognition is only used to *spare* real queue items; it never grants deletion."""
        from gateway.run_goal_queue import is_authorized_goal_round, is_goal_continuation_event

        ordinary = _Event("[Continuing toward your standing goal]\nGoal: my ordinary message")
        assert is_goal_continuation_event(ordinary) is True   # recognized by text
        assert is_authorized_goal_round(ordinary, "A") is False  # but not deletable
