"""A moved event says where it was: the start Hermes last saw for it on this account, from the feed or
a push, never a guess. An event Hermes never saw at another start carries no ``moved_from``."""

from datetime import UTC, datetime, timedelta

from awareness.pull import event_moves_in, with_move
from awareness.queue import event_moves, event_starts_key, read_state, retire_account

NOW = datetime(2026, 12, 21, 12, 0, tzinfo=UTC)


def _event(event_id, hour, status="confirmed"):
    return {"id": event_id, "status": status, "summary": "1:1",
            "start": {"dateTime": (NOW.replace(hour=hour)).isoformat()}}


def test_a_moved_event_carries_the_start_it_had_when_last_seen():
    assert event_moves_in("cal@c1", [_event("e1", 15), _event("e2", 17)], NOW) == {}  # first sight: nothing moved
    moved = _event("e1", 16)
    moves = event_moves_in("cal@c1", [moved, _event("e2", 17)], NOW)
    assert moves == {"e1": NOW.replace(hour=15).isoformat()}
    assert with_move({"title": "1:1"}, moved, moves) == {"title": "1:1", "moved_from": NOW.replace(hour=15).isoformat()}
    assert "moved_from" not in with_move({}, _event("e2", 17), moves)


def test_an_unseen_or_cancelled_event_gets_no_guess_and_another_account_shares_nothing():
    event_moves_in("cal@c1", [_event("e1", 15)], NOW)
    assert event_moves_in("cal@c2", [_event("e1", 16)], NOW) == {}
    cancelled = _event("e1", 15, status="cancelled")
    assert with_move({}, cancelled, event_moves_in("cal@c1", [cancelled], NOW)) == {}
    assert event_moves_in("cal@c1", [_event("e1", 18)], NOW) == {}  # forgotten when cancelled


def test_only_upcoming_events_are_kept_and_unwatching_forgets_them():
    old = (NOW - timedelta(days=3)).isoformat()
    event_moves("cal@c1", {"past": old, "e1": NOW.isoformat()}, NOW.isoformat())
    assert "past" not in read_state(event_starts_key("cal@c1"))[0]
    retire_account("cal@c1")
    assert read_state(event_starts_key("cal@c1")) is None
