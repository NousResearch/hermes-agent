"""The ``scheduled`` park's deadline timer: ``schedule_task`` records
``scheduled_until`` and the dispatcher tick (``recompute_ready``) wakes due
parks without any external unblock."""

from __future__ import annotations

import datetime
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_schedule as kbs

PAST = "2000-01-01T00:00:00Z"
FUTURE = "2999-01-01T00:00:00+00:00"


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _woken_events(conn, tid):
    return [e for e in kb.list_events(conn, tid)
            if e.kind == "unblocked" and (e.payload or {}).get("reason") == "scheduled deadline elapsed"]


def test_reason_marker_sets_deadline(kanban_home):
    with kbc.connect() as conn:
        t = kb.create_task(conn, title="wait", assignee="ops")
        assert kb.schedule_task(conn, t, reason="SCHEDULED_UNTIL=2026-10-14T09:30:00Z retry")
        expected = int(datetime.datetime(2026, 10, 14, 9, 30, tzinfo=datetime.UTC).timestamp())
        assert kb.get_task(conn, t).scheduled_until == expected
        assert any(e.kind == "scheduled" and e.payload["scheduled_until"] == expected
                   for e in kb.list_events(conn, t))


def test_naive_stamp_is_machine_local(kanban_home):
    stamp = "2026-10-14T09:30:00"
    with kbc.connect() as conn:
        t = kb.create_task(conn, title="wait", assignee="ops")
        assert kb.schedule_task(conn, t, until=stamp)
        expected = int(datetime.datetime.fromisoformat(stamp).astimezone().timestamp())
        assert kb.get_task(conn, t).scheduled_until == expected


def test_explicit_until_beats_reason_marker(kanban_home):
    with kbc.connect() as conn:
        t = kb.create_task(conn, title="wait", assignee="ops")
        assert kb.schedule_task(conn, t, reason=f"SCHEDULED_UNTIL={PAST}", until=FUTURE)
        assert kb.get_task(conn, t).scheduled_until == int(
            datetime.datetime.fromisoformat(FUTURE).timestamp())


def test_garbage_until_raises_without_parking(kanban_home):
    with kbc.connect() as conn:
        t = kb.create_task(conn, title="wait", assignee="ops")
        with pytest.raises(ValueError, match="unparseable until"):
            kb.schedule_task(conn, t, until="next tuesday")
        assert kb.get_task(conn, t).status == "ready"


@pytest.mark.parametrize("reason", [
    "SCHEDULED_UNTIL=9999-99-99T99",
    "SCHEDULED_UNTIL soon",
    # A stated time that is not read must never collapse to midnight.
    "SCHEDULED_UNTIL=2026-10-20 9:20 recheck",
])
def test_unreadable_reason_marker_refuses_the_park(kanban_home, reason):
    """A marker the caller wrote but the kernel cannot read is refused, not
    silently turned into an event-park nobody wakes."""
    with kbc.connect() as conn:
        t = kb.create_task(conn, title="wait", assignee="ops")
        with pytest.raises(ValueError, match="unreadable SCHEDULED_UNTIL marker"):
            kb.schedule_task(conn, t, reason=reason)
        assert kb.get_task(conn, t).status == "ready"


@pytest.mark.parametrize(("reason", "stamp"), [
    ("SCHEDULED_UNTIL=2026-10-20 14:20:00+00:00 - vendor window", "2026-10-20T14:20:00+00:00"),
    ("next try SCHEDULED_UNTIL: `2026-10-20T14:20Z`.", "2026-10-20T14:20:00+00:00"),
    ("SCHEDULED_UNTIL=2026-10-20", "2026-10-20T00:00:00"),
    ("SCHEDULED_UNTIL=2026-10-20T14:20:00Z try again", "2026-10-20T14:20:00+00:00"),
    ("SCHEDULED_UNTIL=2026-10-20T14:20:00,123456-08:00", "2026-10-20T14:20:00.123456-08:00"),
])
def test_marker_forms_keep_their_time(reason, stamp):
    expected = int(datetime.datetime.fromisoformat(stamp).timestamp())
    assert kbs.parse_scheduled_marker(reason)[1] == expected


def test_parks_from_before_the_timer_are_armed_on_upgrade(kanban_home):
    """A board parked by an older release (marker in the reason, no column)
    gets its deadline armed when the column is first added."""
    with kbc.connect() as conn:
        due = kb.create_task(conn, title="due", assignee="ops")
        bare = kb.create_task(conn, title="bare", assignee="ops")
        assert kb.schedule_task(conn, due, reason=f"SCHEDULED_UNTIL={PAST} recheck")
        assert kb.schedule_task(conn, bare, reason="waiting on vendor")
        conn.execute("ALTER TABLE tasks DROP COLUMN scheduled_until")
        kbc._migrate_add_optional_columns(conn)
        assert kb.get_task(conn, due).scheduled_until == int(
            datetime.datetime.fromisoformat(PAST).timestamp())
        assert kb.get_task(conn, bare).scheduled_until is None
        kb.recompute_ready(conn)
        assert kb.get_task(conn, due).status == "ready"
        assert kb.get_task(conn, bare).status == "scheduled"


def test_future_deadline_stays_parked(kanban_home):
    with kbc.connect() as conn:
        t = kb.create_task(conn, title="wait", assignee="ops")
        assert kb.schedule_task(conn, t, until=FUTURE)
        kb.recompute_ready(conn)
        assert kb.get_task(conn, t).status == "scheduled"
        assert kb.claim_task(conn, t) is None


def test_wake_fires_at_deadline_not_before(kanban_home):
    stamp = "2030-06-01T12:00:00+00:00"
    deadline = int(datetime.datetime.fromisoformat(stamp).timestamp())
    with kbc.connect() as conn:
        t = kb.create_task(conn, title="wait", assignee="ops")
        assert kb.schedule_task(conn, t, until=stamp)
        with kb.write_txn(conn):
            assert kbs.wake_due_scheduled(conn, deadline - 1) == 0
        assert kb.get_task(conn, t).status == "scheduled"
        assert not _woken_events(conn, t)
        with kb.write_txn(conn):
            assert kbs.wake_due_scheduled(conn, deadline) == 1
        task = kb.get_task(conn, t)
        assert (task.status, task.scheduled_until) == ("ready", None)
        assert _woken_events(conn, t)


def test_markerless_park_is_not_woken(kanban_home):
    with kbc.connect() as conn:
        t = kb.create_task(conn, title="wait", assignee="ops")
        assert kb.schedule_task(conn, t, reason="waiting on vendor")
        assert kb.recompute_ready(conn) == 0
        assert kb.get_task(conn, t).status == "scheduled"
        assert not _woken_events(conn, t)


def test_wake_with_open_parent_lands_todo_then_promotes(kanban_home):
    with kbc.connect() as conn:
        parent = kb.create_task(conn, title="upstream", assignee="ops")
        child = kb.create_task(conn, title="downstream", assignee="ops", parents=[parent])
        assert kb.schedule_task(conn, child, until=PAST)
        kb.recompute_ready(conn)
        assert kb.get_task(conn, child).status == "todo"
        assert kb.complete_task(conn, parent, result="done")
        kb.recompute_ready(conn)
        assert kb.get_task(conn, child).status == "ready"


def test_unblock_then_markerless_repark_clears_deadline(kanban_home):
    with kbc.connect() as conn:
        t = kb.create_task(conn, title="wait", assignee="ops")
        assert kb.schedule_task(conn, t, until=FUTURE)
        assert kb.unblock_task(conn, t)
        assert kb.get_task(conn, t).scheduled_until is None
        assert kb.schedule_task(conn, t, reason="event park")
        assert kb.get_task(conn, t).scheduled_until is None
        assert kb.recompute_ready(conn) == 0
        assert kb.get_task(conn, t).status == "scheduled"


def test_dispatcher_tick_wakes_due_park(kanban_home):
    """No unblock anywhere: one ``dispatch_once`` tick is the only actor."""
    with kbc.connect() as conn:
        t = kb.create_task(conn, title="wait", assignee="ops")
        assert kb.schedule_task(conn, t, until=PAST)
        res = kbd.dispatch_once(conn, dry_run=True)
        assert res.promoted >= 1
        task = kb.get_task(conn, t)
        assert (task.status, task.scheduled_until) == ("ready", None)
        assert _woken_events(conn, t)


def test_wake_reclaims_dangling_open_run(kanban_home):
    """Invariant ``current_run_id IS NULL <=> run row terminal``: a leaked open
    run under a due park is reclaimed before the wake UPDATE NULLs the pointer
    (mirrors ``unblock_task``; red without the ``_reclaim_dangling_run`` guard)."""
    with kbc.connect() as conn:
        t = kb.create_task(conn, title="wait", assignee="ops")
        run = kb.claim_task(conn, t)
        assert run is not None
        run_id = run.current_run_id
        assert kb.schedule_task(conn, t, until=PAST)
        # Forge the leak: park normally closes the run; put it back open and
        # re-point the task at it, as a crash between flip and closure would.
        conn.execute(
            "UPDATE task_runs SET status = 'running', outcome = NULL, ended_at = NULL "
            "WHERE id = ?", (run_id,),
        )
        conn.execute("UPDATE tasks SET current_run_id = ? WHERE id = ?", (run_id, t))
        with kb.write_txn(conn):
            assert kbs.wake_due_scheduled(conn, int(time.time())) == 1
        row = conn.execute(
            "SELECT status, outcome, ended_at FROM task_runs WHERE id = ?", (run_id,),
        ).fetchone()
        assert row["status"] == "reclaimed"
        assert row["outcome"] == "reclaimed"
        assert row["ended_at"] is not None
        task = kb.get_task(conn, t)
        assert (task.status, task.current_run_id, task.scheduled_until) == ("ready", None, None)
        assert _woken_events(conn, t)


def test_upgrade_backfill_reads_the_latest_park_on_text_event_ids(kanban_home):
    """A drifted legacy board keeps TEXT event ids until the rebuild later in
    the migration; the backfill must still take the newest park's marker."""
    with kbc.connect() as conn:
        t = kb.create_task(conn, title="wait", assignee="ops")
        assert kb.schedule_task(conn, t, reason=f"SCHEDULED_UNTIL={FUTURE}")
        conn.execute("ALTER TABLE tasks DROP COLUMN scheduled_until")
        conn.execute("DROP TABLE task_events")
        conn.execute(
            "CREATE TABLE task_events (id TEXT PRIMARY KEY, task_id TEXT NOT NULL, run_id INTEGER, "
            "kind TEXT NOT NULL, payload TEXT, created_at INTEGER NOT NULL)")
        for eid, until in (("e-9", PAST), ("e-10", FUTURE)):
            conn.execute(
                "INSERT INTO task_events (id, task_id, kind, payload, created_at) VALUES (?, ?, 'scheduled', ?, 0)",
                (eid, t, f'{{"reason": "SCHEDULED_UNTIL={until}"}}'))
        conn.execute("ALTER TABLE tasks ADD COLUMN scheduled_until INTEGER")
        kbs.backfill_scheduled_deadlines(conn)
        assert kb.get_task(conn, t).scheduled_until == int(
            datetime.datetime.fromisoformat(FUTURE).timestamp())


@pytest.mark.platforms("posix")
def test_naive_deadline_uses_the_configured_hermes_timezone(kanban_home, monkeypatch):
    """Workers see times in the configured Hermes zone (the one cron uses), so a
    naive deadline means that zone, not the host's."""
    import hermes_time

    (kanban_home / "config.yaml").write_text("timezone: Asia/Hong_Kong\n", encoding="utf-8")
    with monkeypatch.context() as m:
        m.delenv("HERMES_TIMEZONE", raising=False)
        m.setenv("TZ", "America/Los_Angeles")
        time.tzset()
        hermes_time.reset_cache()
        try:
            with kbc.connect() as conn:
                t = kb.create_task(conn, title="wait", assignee="ops")
                assert kb.schedule_task(conn, t, reason="SCHEDULED_UNTIL=2026-10-20T09:00:00")
                assert kb.get_task(conn, t).scheduled_until == int(
                    datetime.datetime.fromisoformat("2026-10-20T09:00:00+08:00").timestamp())
        finally:
            m.undo()
            time.tzset()
            hermes_time.reset_cache()


def test_interrupted_upgrade_backfill_retries_on_next_open(kanban_home, monkeypatch):
    """The column and its backfill land together: an upgrade that dies mid-
    backfill must not leave the column behind with the parks unarmed."""
    with kbc.connect() as conn:
        t = kb.create_task(conn, title="due", assignee="ops")
        assert kb.schedule_task(conn, t, reason=f"SCHEDULED_UNTIL={PAST} recheck")
        conn.execute("ALTER TABLE tasks DROP COLUMN scheduled_until")

        def _die(_conn):
            raise RuntimeError("killed mid-upgrade")

        with monkeypatch.context() as m, pytest.raises(RuntimeError):
            m.setattr(kbc, "backfill_scheduled_deadlines", _die)
            kbc._migrate_add_optional_columns(conn)
        kbc._migrate_add_optional_columns(conn)
        assert kb.get_task(conn, t).scheduled_until == int(
            datetime.datetime.fromisoformat(PAST).timestamp())


# --- t_e5791789: naive UTC wall-clock read as Hermes tz (+8h drift) ---

def test_require_offset_rejects_naive_until_without_parking(kanban_home):
    """A time-bearing stamp with no offset is refused on agent paths: the
    worker who converts 18:06 PT to 02:06 UTC and drops the Z silently gets
    02:06 PT next day (8h late) under the legacy naive-as-local rule."""
    with kbc.connect() as conn:
        t = kb.create_task(conn, title="wait", assignee="ops")
        with pytest.raises(ValueError, match="naive.*offset"):
            kbs.resolve_deadline(None, "2026-12-30T02:06:00", require_offset=True)
        assert kb.get_task(conn, t).status == "ready"


def test_require_offset_accepts_offset_and_zulu(kanban_home):
    assert kbs.resolve_deadline(None, "2026-12-30T02:06:00Z", require_offset=True) == \
        int(datetime.datetime(2026, 12, 30, 2, 6, tzinfo=datetime.UTC).timestamp())
    assert kbs.resolve_deadline(None, "2026-12-29T18:06:00-08:00", require_offset=True) == \
        int(datetime.datetime(2026, 12, 30, 2, 6, tzinfo=datetime.UTC).timestamp())


def test_require_offset_rejects_naive_midnight(kanban_home):
    # Codex round 1: T00:00:00 is a written time-of-day, not a date — the
    # old value-based check let a dropped-Z UTC midnight land 8h late.
    with pytest.raises(ValueError, match="naive.*offset"):
        kbs.resolve_deadline(None, "2026-12-30T00:00:00", require_offset=True)
    assert kbs.resolve_deadline(None, "2026-12-30", require_offset=True) is not None
    # Codex round 2: lowercase t, basic format and hour-only forms also parse
    # as datetimes — all are time-bearing and must be rejected too.
    for form in ("2026-12-30t02:06:00", "20261230T000000", "2026-12-30T02"):
        with pytest.raises(ValueError, match="naive.*offset"):
            kbs.resolve_deadline(None, form, require_offset=True)


def test_require_offset_rejects_naive_reason_marker(kanban_home):
    with pytest.raises(ValueError, match="naive.*offset"):
        kbs.resolve_deadline("SCHEDULED_UNTIL=2026-12-30T02:06:00 retry", None,
                             require_offset=True)
    # Date-only markers carry no time-of-day ambiguity: still allowed.
    assert kbs.resolve_deadline("SCHEDULED_UNTIL=2026-12-30", None, require_offset=True) is not None


def test_naive_still_allowed_without_require_offset(kanban_home):
    # Kernel default unchanged for internal/backfill callers.
    assert kbs.resolve_deadline(None, "2026-10-14T09:30:00") is not None


def test_format_deadline_renders_hermes_timezone(kanban_home, monkeypatch):
    import hermes_time
    (kanban_home / "config.yaml").write_text("timezone: America/Los_Angeles\n", encoding="utf-8")
    with monkeypatch.context() as m:
        m.delenv("HERMES_TIMEZONE", raising=False)
        hermes_time.reset_cache()
        try:
            epoch = int(datetime.datetime(2026, 12, 30, 2, 6, tzinfo=datetime.UTC).timestamp())
            rendered = kbs.format_deadline(epoch)
            assert rendered.startswith("2026-12-29T18:06:00"), rendered
            assert "-08:00" in rendered
        finally:
            hermes_time.reset_cache()


def test_reason_time_drift_flags_eight_hour_misread():
    # Live incident shape: reason says 18:06 PT, stored deadline is 02:06 PT next day.
    stored = int(datetime.datetime(2026, 12, 30, 2, 6, tzinfo=datetime.UTC).timestamp())  # 18:06 PT Dec 29 intended
    drifted = stored + 8 * 3600  # 10:06Z = 02:06 PT Dec 30
    hits = kbs.check_reason_time_drift("Retry ONLY adv at 18:06 PT", drifted)
    assert len(hits) == 1
    assert hits[0]["stated"] == "18:06"
    assert hits[0]["drift_seconds"] >= 30 * 60
    # Correct deadline: no flag. Within 30m: no flag.
    assert kbs.check_reason_time_drift("Retry ONLY adv at 18:06 PT", stored) == []
    assert kbs.check_reason_time_drift("Retry at 18:06 PT", stored + 29 * 60) == []
    # No explicit zone in the prose: never guess.
    assert kbs.check_reason_time_drift("Retry at 18:06", drifted) == []


def test_reason_time_drift_offset_and_utc_forms():
    stored = int(datetime.datetime(2026, 12, 30, 2, 6, tzinfo=datetime.UTC).timestamp())
    assert kbs.check_reason_time_drift("Retry at 18:06-08:00", stored) == []
    assert kbs.check_reason_time_drift("Retry at 02:06 UTC", stored) == []
    assert len(kbs.check_reason_time_drift("Retry at 02:06 UTC", stored + 3600)) == 1
    # Zulu suffix form (Codex round 1: regex omitted Z despite _ZONE_ALIASES).
    assert kbs.check_reason_time_drift("Retry at 02:06 Z", stored) == []
    assert len(kbs.check_reason_time_drift("Retry at 02:06 Z", stored + 3600)) == 1


def test_reason_time_drift_same_time_two_zones_both_checked():
    # Same hh:mm in two zones are different instants: the second must not be
    # swallowed by hh:mm-only dedup. Stored = 18:06 UTC, which agrees with
    # "18:06 UTC" but is 8h from "18:06 PT".
    stored = int(datetime.datetime(2026, 12, 29, 18, 6, tzinfo=datetime.UTC).timestamp())
    hits = kbs.check_reason_time_drift("Retry at 18:06 UTC or 18:06 PT", stored)
    assert len(hits) == 1
    assert hits[0]["stated"] == "18:06"
    assert hits[0]["drift_seconds"] == 8 * 3600
    # Exact duplicate spec still dedupes to one hit.
    assert len(kbs.check_reason_time_drift("Retry at 18:06 PT, again 18:06 PT",
                                           stored)) == 1


def test_scheduled_drift_report_scans_parked_tasks(kanban_home):
    with kbc.connect() as conn:
        t = kb.create_task(conn, title="wait", assignee="ops")
        assert kb.schedule_task(conn, t, reason="Retry ONLY adv at 18:06 PT",
                                until="2026-12-30T10:06:00Z")  # 02:06 PT next day
        report = kbs.scheduled_drift_report(conn)
        assert [r["task_id"] for r in report] == [t]
        assert report[0]["stated"] == "18:06"


def test_reason_time_drift_fresh_codex_c7dc508d_findings():
    # PST is fixed UTC-8, even on the ambiguous 2026-11-01 fall-back date:
    # 01:30 PST == 09:30Z, not the fold=0 PDT reading 08:30Z.
    pst = int(datetime.datetime(2026, 11, 1, 9, 30, tzinfo=datetime.UTC).timestamp())
    assert kbs.check_reason_time_drift("Retry at 01:30 PST", pst) == []
    assert len(kbs.check_reason_time_drift("Retry at 01:30 PST", pst - 3600)) == 1
    # Zone-prefixed offset: "18:06 UTC+02:00" is 16:06Z, not 18:06Z.
    off = int(datetime.datetime(2026, 12, 29, 16, 6, tzinfo=datetime.UTC).timestamp())
    assert kbs.check_reason_time_drift("Retry at 18:06 UTC+02:00", off) == []
    assert len(kbs.check_reason_time_drift("Retry at 18:06 UTC+02:00", off + 2 * 3600)) == 1
    # Explicit date is preserved: a next-day deadline drifts from a dated time.
    dated = int(datetime.datetime(2026, 12, 29, 18, 6, tzinfo=datetime.UTC).timestamp())
    assert kbs.check_reason_time_drift("Retry at 2026-12-29T18:06:00Z", dated) == []
    hits = kbs.check_reason_time_drift("Retry at 2026-12-29T18:06:00Z", dated + 24 * 3600)
    assert len(hits) == 1 and hits[0]["drift_seconds"] == 24 * 3600
    # Seconds participate in dedup: both :00 and :59 drift from an 11:59 deadline.
    before_noon = int(datetime.datetime(2026, 12, 29, 11, 59, tzinfo=datetime.UTC).timestamp())
    assert len(kbs.check_reason_time_drift(
        "Retry at 12:30:00 UTC then 12:30:59 UTC", before_noon)) == 2
