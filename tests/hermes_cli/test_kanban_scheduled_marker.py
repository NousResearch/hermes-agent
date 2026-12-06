"""``kanban_schedule`` parks a card; the ``SCHEDULED_UNTIL`` marker must wake it.

Regression scope (t_64368b6a / t_ddceaa65): the tool documented a wake-up marker
(``SCHEDULED_UNTIL=<ISO8601>`` in ``reason``) that no code honoured, so a parked
card sat in ``scheduled`` forever, its children gated behind it, and the board
reported healthy because ``scheduled`` is not a stalled state. These tests pin
the contract the dispatcher now implements:

* a marker in the past is promoted on the dispatcher's normal pass, with a
  ``scheduled_marker_passed`` event;
* a marker in the future, or no marker at all, keeps the card parked
  (``scheduled`` without a marker stays an explicit-``unblock`` state);
* an unparseable marker fails loud (``scheduled_marker_invalid`` + a
  diagnostic) instead of being silently trusted;
* a marker elapsed by more than ``SCHEDULED_MARKER_STALE_AFTER_SECONDS`` is NOT
  promoted (a window that has closed must never fire late) and is reported
  instead — ``scheduled_marker_stale`` + the overdue surfaces;
* the overdue state is visible in ``board_stats`` so ``hermes kanban stats``
  cannot hide a parked card again;
* ``blocked`` / ``needs_input`` semantics are untouched.
"""
from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_scheduled as kbs
from hermes_cli import kanban_diagnostics as kd


def _isolated_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def home(tmp_path, monkeypatch):
    _isolated_home(tmp_path, monkeypatch)
    from hermes_cli import profiles

    monkeypatch.setattr(profiles, "profile_exists", lambda name: True)
    return tmp_path


def _spawn_recorder():
    calls: list[str] = []

    def _spawn(task, workspace, board=None):
        calls.append(task.id)  # no PID returned: the claim still moved the card to running

    return _spawn, calls


def _kinds(conn, tid):
    return [e.kind for e in kb.list_events(conn, tid)]


def _event_payloads(conn, tid, kind):
    return [e.payload for e in kb.list_events(conn, tid) if e.kind == kind]


# ---------------------------------------------------------------------------
# Marker parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "reason",
    [
        "SCHEDULED_UNTIL=2026-10-20T14:20:00+01:00",
        # Real marker forms living on the fleet board (t_0e8cdcdf / t_5c92e3a3).
        "SCHEDULED_UNTIL=2026-10-24T12:30:00+01:00 - the 24h window has not started",
        "SCHEDULED_UNTIL=2026-10-26T04:10:00+01:00 \u2014 the W44 row cannot exist yet",
        "SCHEDULED_UNTIL=2026-10-20T13:20:00Z",
        "marker: scheduled_until =2026-10-20T14:20:00+01:00",
    ],
)
def test_parse_scheduled_marker_accepts_real_forms(reason):
    raw, epoch = kbs.parse_scheduled_marker(reason)
    assert raw, f"no marker found in {reason!r}"
    assert epoch is not None, f"marker not parsed in {reason!r}"
    assert epoch > 1_700_000_000, f"epoch looks wrong for {reason!r}: {epoch}"


def test_parse_scheduled_marker_distinguishes_absent_from_invalid():
    assert kbs.parse_scheduled_marker(None) == (None, None)
    assert kbs.parse_scheduled_marker("waiting for a human to unblock") == (None, None)
    raw, epoch = kbs.parse_scheduled_marker("SCHEDULED_UNTIL=soon-ish")
    assert raw == "soon-ish" and epoch is None


def test_date_only_marker_means_local_midnight():
    """A date-only value drops no information, so it stays accepted — at local
    midnight. (A value that *states* a time is never reduced to its date.)"""
    raw, epoch = kbs.parse_scheduled_marker("SCHEDULED_UNTIL=2026-10-20")
    assert raw == "2026-10-20"
    assert epoch == int(time.mktime(time.strptime("2026-10-20", "%Y-%m-%d")))


# ---------------------------------------------------------------------------
# Dispatcher pass: the marker wakes the card
# ---------------------------------------------------------------------------


def test_past_marker_is_promoted_on_dispatch_pass(home):
    """RED before the fix: a card with an elapsed marker stayed ``scheduled``
    forever because no code read the marker."""
    spawn, calls = _spawn_recorder()
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="H2.3 re-acceptance", assignee="default")
        # One hour past: inside the staleness window, so the normal wake path
        # applies. (This fixture was 3 days until the staleness guard landed —
        # that case is `test_stale_marker_beyond_the_window_is_not_promoted`.)
        past = time.strftime("%Y-%m-%dT%H:%M:%S+01:00", time.localtime(time.time() - 3600))
        assert kb.schedule_task(conn, tid, reason=f"SCHEDULED_UNTIL={past} recheck after deploy")
        assert kb.get_task(conn, tid).status == "scheduled"

        res = kbd.dispatch_once(conn, spawn_fn=spawn)

        task = kb.get_task(conn, tid)
        kinds = _kinds(conn, tid)
        payloads = _event_payloads(conn, tid, "scheduled_marker_passed")
    # Behaviour first: this is the acceptance claim (red before the fix).
    assert task.status in ("ready", "running"), f"still parked: {task.status}"
    assert "scheduled_marker_passed" in kinds, kinds
    assert res.scheduled.promoted == [tid], res
    assert payloads and payloads[-1].get("marker"), payloads
    assert tid in calls or task.status == "ready"


def test_future_marker_stays_parked(home):
    spawn, calls = _spawn_recorder()
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="measure next window", assignee="default")
        future = time.strftime("%Y-%m-%dT%H:%M:%S+01:00", time.localtime(time.time() + 7200))
        assert kb.schedule_task(conn, tid, reason=f"SCHEDULED_UNTIL={future} not yet")
        res = kbd.dispatch_once(conn, spawn_fn=spawn)
        task = kb.get_task(conn, tid)
        kinds = _kinds(conn, tid)
    assert task.status == "scheduled"
    assert res.scheduled.promoted == []
    assert calls == []
    assert "scheduled_marker_passed" not in kinds


def test_no_marker_stays_parked_for_explicit_unblock(home):
    """A human-parked card (no marker) is still only woken by ``kanban_unblock``."""
    spawn, calls = _spawn_recorder()
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="parked by hand", assignee="default")
        assert kb.schedule_task(conn, tid, reason="waiting on the owner's decision")
        for _ in range(2):
            kbd.dispatch_once(conn, spawn_fn=spawn)
        task = kb.get_task(conn, tid)
        kinds = _kinds(conn, tid)
        assert kb.unblock_task(conn, tid) is True
        assert kb.get_task(conn, tid).status == "ready"
    assert task.status == "scheduled"
    assert calls == []
    assert "scheduled_marker_passed" not in kinds


def test_unparseable_marker_fails_loud_once(home):
    spawn, calls = _spawn_recorder()
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="typo marker", assignee="default")
        assert kb.schedule_task(conn, tid, reason="SCHEDULED_UNTIL=next-tuesday-ish")
        for _ in range(3):
            kbd.dispatch_once(conn, spawn_fn=spawn)
        task = kb.get_task(conn, tid)
        kinds = _kinds(conn, tid)
        payloads = _event_payloads(conn, tid, "scheduled_marker_invalid")
        diags = kd.compute_task_diagnostics(
            task, kb.list_events(conn, tid), kb.list_runs(conn, tid), config={},
        )
    assert task.status == "scheduled"
    assert calls == []
    assert kinds.count("scheduled_marker_invalid") == 1, kinds
    assert payloads[0].get("marker") == "next-tuesday-ish"
    assert any(d.kind == "scheduled_marker_invalid" for d in diags), [d.kind for d in diags]


def test_past_marker_with_unfinished_parent_lands_in_todo(home):
    spawn, calls = _spawn_recorder()
    with kbc.connect() as conn:
        parent = kb.create_task(conn, title="gate", assignee="default")
        child = kb.create_task(conn, title="gated recheck", assignee="default", parents=[parent])
        past = time.strftime("%Y-%m-%dT%H:%M:%S+01:00", time.localtime(time.time() - 60))
        assert kb.schedule_task(conn, child, reason=f"SCHEDULED_UNTIL={past}")
        res = kbd.dispatch_once(conn, spawn_fn=spawn)
        task = kb.get_task(conn, child)
        payloads = _event_payloads(conn, child, "scheduled_marker_passed")
    assert res.scheduled.promoted == [child]
    assert task.status == "todo", f"a woken card must not bypass its parents: {task.status}"
    assert payloads and payloads[-1].get("status") == "todo"
    assert child not in calls, f"a woken card was spawned despite its open parent: {calls}"


def test_blocked_semantics_untouched_by_a_past_marker(home):
    """A ``blocked`` card that mentions a past marker in its reason is NOT
    woken: ``blocked``/``needs_input`` stay a human-intervention state."""
    spawn, calls = _spawn_recorder()
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="blocked card", assignee="default")
        past = time.strftime("%Y-%m-%dT%H:%M:%S+01:00", time.localtime(time.time() - 86400))
        assert kb.block_task(conn, tid, reason=f"SCHEDULED_UNTIL={past} needs input", kind="needs_input")
        res = kbd.dispatch_once(conn, spawn_fn=spawn)
        task = kb.get_task(conn, tid)
        kinds = _kinds(conn, tid)
    assert task.status == "blocked"
    assert res.scheduled.promoted == []
    assert calls == []
    assert "scheduled_marker_passed" not in kinds


def test_marker_in_the_card_body_is_reported_not_trusted(home):
    """A marker written in the BODY is read by no sweep; the card must stay
    parked and say so instead of silently waiting forever."""
    spawn, calls = _spawn_recorder()
    past = time.strftime("%Y-%m-%dT%H:%M:%S+01:00", time.localtime(time.time() - 86400))
    with kbc.connect() as conn:
        tid = kb.create_task(
            conn, title="body marker", assignee="default",
            body=f"Recheck after deploy.\nSCHEDULED_UNTIL={past}\n",
        )
        assert kb.schedule_task(conn, tid, reason="parked until the deploy lands")
        for _ in range(2):
            kbd.dispatch_once(conn, spawn_fn=spawn)
        task = kb.get_task(conn, tid)
        kinds = _kinds(conn, tid)
        payloads = _event_payloads(conn, tid, "scheduled_marker_invalid")
        diags = kd.compute_task_diagnostics(
            task, kb.list_events(conn, tid), kb.list_runs(conn, tid), config={},
        )
        stats = kb.board_stats(conn)
    assert task.status == "scheduled"
    assert calls == []
    assert kinds.count("scheduled_marker_invalid") == 1, kinds
    assert payloads[0].get("source") == "body", payloads
    assert any(d.kind == "scheduled_marker_invalid" for d in diags), [d.kind for d in diags]
    assert [row["id"] for row in stats["scheduled_overdue"]] == [tid]


def test_whitespace_separator_marker_fails_loud_not_silent(home):
    """Near-miss spelling (review round 1): ``SCHEDULED_UNTIL 2026-..`` with a
    space instead of ``=`` used to parse as NO marker — the card stayed parked
    with no event, no diagnostic and no stats warning, i.e. the silent
    permanent park this card exists to kill. It must be loudly invalid."""
    spawn, calls = _spawn_recorder()
    past = time.strftime("%Y-%m-%dT%H:%M:%S+01:00", time.localtime(time.time() - 86400))
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="space-separated marker", assignee="default")
        assert kb.schedule_task(conn, tid, reason=f"SCHEDULED_UNTIL {past} wake me")
        for _ in range(2):
            kbd.dispatch_once(conn, spawn_fn=spawn)
        task = kb.get_task(conn, tid)
        kinds = _kinds(conn, tid)
        payloads = _event_payloads(conn, tid, "scheduled_marker_invalid")
        diags = kd.compute_task_diagnostics(
            task, kb.list_events(conn, tid), kb.list_runs(conn, tid), config={},
        )
        stats = kb.board_stats(conn)
    assert task.status == "scheduled", f"an unreadable marker must not be promoted: {task.status}"
    assert calls == []
    assert kinds.count("scheduled_marker_invalid") == 1, kinds
    assert payloads[0].get("marker") == past, payloads
    assert payloads[0].get("source") == "reason", payloads
    assert any(d.kind == "scheduled_marker_invalid" for d in diags), [d.kind for d in diags]
    assert [row["id"] for row in stats["scheduled_overdue"]] == [tid], stats


def test_space_separated_time_is_not_truncated_to_midnight(home):
    """Near-miss spelling (review round 1): ``SCHEDULED_UNTIL=<date> <HH:MM>``
    used to stop at the space, so the card woke at 00:00 — hours early — and
    recorded the bare date as the honoured deadline. The stated time must be
    honoured, never dropped."""
    spawn, _calls = _spawn_recorder()
    day = time.strftime("%Y-%m-%d", time.localtime(time.time() - 86400))
    marker = f"{day} 23:59"
    expected_due = int(time.mktime(time.strptime(marker, "%Y-%m-%d %H:%M")))
    midnight = int(time.mktime(time.strptime(day, "%Y-%m-%d")))
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="space-separated time", assignee="default")
        assert kb.schedule_task(conn, tid, reason=f"SCHEDULED_UNTIL={marker} wake me")
        res = kbd.dispatch_once(conn, spawn_fn=spawn)
        payloads = _event_payloads(conn, tid, "scheduled_marker_passed")
    assert res.scheduled.promoted == [tid]
    assert payloads, "the elapsed marker was not honoured at all"
    assert payloads[-1].get("marker") == marker, payloads
    assert payloads[-1].get("due_at") == expected_due, payloads
    assert payloads[-1].get("due_at") - midnight == 23 * 3600 + 59 * 60, payloads
    # Same value read directly, so the deadline is the stated time, not the date.
    assert kbs.parse_scheduled_marker(f"SCHEDULED_UNTIL={marker}") == (marker, expected_due)


# ---------------------------------------------------------------------------
# The estate self-reports an overdue park
# ---------------------------------------------------------------------------


def test_stats_and_diagnostics_surface_overdue_scheduled_card(home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="stale park", assignee="default")
        # Two hours past: still inside the staleness window, so this exercises
        # the plain "overdue but not yet promoted" reporting surface.
        past = time.strftime("%Y-%m-%dT%H:%M:%S+01:00", time.localtime(time.time() - 2 * 3600))
        assert kb.schedule_task(conn, tid, reason=f"SCHEDULED_UNTIL={past} wake me")
        # Bypass the dispatcher: the reporting surface must not depend on a tick.
        stats = kb.board_stats(conn)
        task = kb.get_task(conn, tid)
        diags = kd.compute_task_diagnostics(
            task, kb.list_events(conn, tid), kb.list_runs(conn, tid), config={},
        )
    overdue = stats.get("scheduled_overdue") or []
    assert [row["id"] for row in overdue] == [tid], stats
    assert overdue[0]["overdue_seconds"] > 0
    assert any(d.kind == "scheduled_marker_overdue" for d in diags), [d.kind for d in diags]


def test_stats_do_not_flag_a_legitimately_parked_card(home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="future park", assignee="default")
        future = time.strftime("%Y-%m-%dT%H:%M:%S+01:00", time.localtime(time.time() + 86400))
        assert kb.schedule_task(conn, tid, reason=f"SCHEDULED_UNTIL={future}")
        stats = kb.board_stats(conn)
        task = kb.get_task(conn, tid)
        diags = kd.compute_task_diagnostics(
            task, kb.list_events(conn, tid), kb.list_runs(conn, tid), config={},
        )
    assert stats.get("scheduled_overdue") == []
    assert not [d for d in diags if d.kind.startswith("scheduled_marker")]


# ---------------------------------------------------------------------------
# A stale window must never fire late
# ---------------------------------------------------------------------------


def _marker_at(offset_seconds: float) -> str:
    """An ISO-8601 marker at ``now + offset`` (negative = in the past).

    Emitted in UTC with a ``Z`` suffix: the offset is then exact on any host,
    which a ``+01:00``-labelled local timestamp is not (this host runs UTC, so
    the label alone shifts the deadline by an hour and a minute-scale boundary
    case silently lands on the wrong side of the window).
    """
    due = datetime.now(UTC).replace(microsecond=0) + timedelta(seconds=offset_seconds)
    return due.strftime("%Y-%m-%dT%H:%M:%SZ")


def test_stale_marker_beyond_the_window_is_not_promoted(home):
    """A marker elapsed by MORE than the staleness window must not be promoted:
    t_cc7e5589 missed its 02:00Z window, and waking that card a day later would
    run it against a world that moved on. It stays parked and is reported."""
    spawn, calls = _spawn_recorder()
    stale_marker = _marker_at(-kbs.SCHEDULED_MARKER_STALE_AFTER_SECONDS - 6 * 3600)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="missed window", assignee="default")
        assert kb.schedule_task(conn, tid, reason=f"SCHEDULED_UNTIL={stale_marker} missed the window")
        res = kbd.dispatch_once(conn, spawn_fn=spawn)
        task = kb.get_task(conn, tid)
        kinds = _kinds(conn, tid)
        payloads = _event_payloads(conn, tid, "scheduled_marker_stale")
        stats = kb.board_stats(conn)
        diags = kd.compute_task_diagnostics(
            task, kb.list_events(conn, tid), kb.list_runs(conn, tid), config={},
        )
        # A second tick must neither promote it nor re-report the same marker.
        again = kbd.dispatch_once(conn, spawn_fn=spawn)
        kinds_after = _kinds(conn, tid)
        task_after = kb.get_task(conn, tid)
    assert task.status == "scheduled", f"a stale window fired late: {task.status}"
    assert task_after.status == "scheduled"
    assert res.scheduled.promoted == [] and again.scheduled.promoted == []
    assert res.scheduled.stale_marker == [tid], res
    assert again.scheduled.stale_marker == [tid], again
    assert calls == []
    assert "scheduled_marker_passed" not in kinds, kinds
    assert kinds.count("scheduled_marker_stale") == 1, kinds
    assert kinds_after.count("scheduled_marker_stale") == 1, kinds_after
    assert payloads and payloads[0]["marker"] == stale_marker, payloads
    assert payloads[0]["overdue_seconds"] > kbs.SCHEDULED_MARKER_STALE_AFTER_SECONDS, payloads
    overdue = [row for row in stats["scheduled_overdue"] if row["id"] == tid]
    assert overdue and overdue[0]["state"] == "stale", stats["scheduled_overdue"]
    assert any(d.kind == "scheduled_marker_overdue" and (d.data or {}).get("state") == "stale"
               for d in diags), [(d.kind, d.data) for d in diags]


def test_window_boundary_promotes_inside_and_not_beyond_it(home):
    """One minute inside the window still wakes the card; one minute beyond it
    does not. Without that boundary 'stale' would be a refusal to wake anything."""
    spawn, calls = _spawn_recorder()
    inside = _marker_at(-kbs.SCHEDULED_MARKER_STALE_AFTER_SECONDS + 60)
    beyond = _marker_at(-kbs.SCHEDULED_MARKER_STALE_AFTER_SECONDS - 60)
    with kbc.connect() as conn:
        near = kb.create_task(conn, title="one minute inside", assignee="default")
        far = kb.create_task(conn, title="one minute beyond", assignee="default")
        assert kb.schedule_task(conn, near, reason=f"SCHEDULED_UNTIL={inside} inside")
        assert kb.schedule_task(conn, far, reason=f"SCHEDULED_UNTIL={beyond} beyond")
        res = kbd.dispatch_once(conn, spawn_fn=spawn)
        near_status = kb.get_task(conn, near).status
        far_status = kb.get_task(conn, far).status
    assert res.scheduled.promoted == [near], res
    assert res.scheduled.stale_marker == [far], res
    assert near_status in ("ready", "running"), near_status
    assert far_status == "scheduled", far_status
    assert far not in calls, calls
