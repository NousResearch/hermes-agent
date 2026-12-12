"""A one-shot's wall clock wins: the stored UTC offset never moves the fire (#51021 follow-up).

A one-shot's ``run_at`` is human intent ("09:00 on the 27th"), but it is persisted with the UTC
offset the configured zone had when the string was written. That offset goes stale the moment a DST
switch happens: 09:00+02:00 written in summer became 09:00+01:00 in winter, same wall clock,
different instant. Every comparison read the value as an absolute instant, so the job fired an hour
early (08:00 local). ``_repair_timezone_shifted_cron`` only covers ``kind == "cron"`` jobs.

The policy is aggressive and has no offset heuristic: the calendar fields are kept verbatim and the
configured zone is re-attached as it is NOW. So an obsolete offset is ignored, a foreign offset the
user typed is ignored too (09:00 means 09:00 on the scheduler's clock), and a naive timestamp keeps
meaning the configured zone's wall clock.

Pinned at three places: parse time, the grace check in ``compute_next_run`` and the due-scan, which
is where the fire decision is made.
"""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from cron.jobs import (
    _oneshot_wall_clock,
    compute_next_run,
    create_job,
    get_due_jobs,
    load_jobs,
    parse_schedule,
    save_jobs,
)

MADRID = ZoneInfo("Europe/Madrid")
# 09:00 on 27 Oct 2026 is CET (+01:00) in Europe/Madrid; +02:00 is the summer offset that a
# fall-back has since made obsolete.
STALE_RUN_AT = "2026-10-27T09:00:00+02:00"
FOREIGN_RUN_AT = "2026-10-27T09:00:00+09:00"
NAIVE_RUN_AT = "2026-10-27T09:00:00"
WALL_CLOCK_ISO = "2026-10-27T09:00:00+01:00"


@pytest.fixture()
def madrid(hermes_home):
    """Configure the active profile's zone and drop the cached resolution."""
    import hermes_time

    hermes_home.set_timezone("Europe/Madrid")
    hermes_time.reset_cache()
    yield MADRID
    hermes_time.reset_cache()


def _pin(hermes_home, fake_clock, when: datetime):
    hermes_home.set_timezone("Europe/Madrid")
    return fake_clock.freeze(when)


def _oneshot(job_id: str, run_at: str) -> dict:
    return {
        "id": job_id,
        "name": job_id,
        "prompt": "x",
        "schedule": {"kind": "once", "run_at": run_at},
        "next_run_at": run_at,
        "last_run_at": None,
        "enabled": True,
        "state": "scheduled",
        "repeat": {"times": 1, "completed": 0},
        "deliver": "local",
    }


class TestParseScheduleKeepsWallClock:
    @pytest.mark.parametrize("schedule", [STALE_RUN_AT, FOREIGN_RUN_AT, NAIVE_RUN_AT])
    def test_stored_run_at_uses_the_current_configured_offset(self, madrid, schedule):
        parsed = parse_schedule(schedule)
        assert parsed["kind"] == "once"
        assert parsed["run_at"] == WALL_CLOCK_ISO
        # Display stays the wall clock the user typed.
        assert parsed["display"] == "once at 2026-10-27 09:00"

    def test_parse_is_not_the_absolute_instant(self, madrid):
        """The obsolete +02:00 instant is 08:00 local; the stored value must NOT be it."""
        parsed = parse_schedule(STALE_RUN_AT)
        assert datetime.fromisoformat(parsed["run_at"]).hour == 9
        assert datetime.fromisoformat(STALE_RUN_AT).astimezone(MADRID).hour == 8


class TestWallClockHelper:
    def test_wall_clock_ignores_the_stored_offset(self, madrid):
        assert _oneshot_wall_clock(STALE_RUN_AT) == datetime(2026, 10, 27, 9, 0, tzinfo=MADRID)

    def test_wall_clock_reads_a_naive_value_as_the_configured_zone(self, madrid):
        assert _oneshot_wall_clock(NAIVE_RUN_AT) == datetime(2026, 10, 27, 9, 0, tzinfo=MADRID)

    def test_wall_clock_unparseable_is_none(self, madrid):
        assert _oneshot_wall_clock("not-a-timestamp") is None


class TestRecoverableOneshotRunAt:
    def test_grace_check_reads_wall_clock_not_offset(self, hermes_home, fake_clock):
        # 09:00:15 local is 15s after the 09:00 wall clock, so still inside the grace window. Read
        # as an absolute instant, the stale +02:00 value is 3615s late and the old code dropped it.
        _pin(hermes_home, fake_clock, datetime(2026, 10, 27, 9, 0, 15, tzinfo=MADRID))
        assert compute_next_run({"kind": "once", "run_at": STALE_RUN_AT}) == STALE_RUN_AT

    def test_beyond_grace_in_wall_clock_terms_is_not_eligible(self, hermes_home, fake_clock):
        _pin(hermes_home, fake_clock, datetime(2026, 10, 27, 9, 5, 0, tzinfo=MADRID))
        assert compute_next_run({"kind": "once", "run_at": STALE_RUN_AT}) is None

    def test_future_wall_clock_is_eligible(self, hermes_home, fake_clock):
        _pin(hermes_home, fake_clock, datetime(2026, 10, 27, 8, 0, 30, tzinfo=MADRID))
        assert compute_next_run({"kind": "once", "run_at": STALE_RUN_AT}) == STALE_RUN_AT


class TestDueScanWallClock:
    """The due scan is the fire decision: a stale or foreign offset must not pull it forward."""

    @pytest.mark.parametrize("run_at", [STALE_RUN_AT, FOREIGN_RUN_AT, NAIVE_RUN_AT])
    def test_not_due_before_the_wall_clock(self, hermes_home, fake_clock, run_at):
        # 08:00:30 local. Read as an instant, +02:00 is 30s past and +09:00 is 7h past, so the old
        # code fired an hour early; the wall clock says one hour to go.
        _pin(hermes_home, fake_clock, datetime(2026, 10, 27, 8, 0, 30, tzinfo=MADRID))
        save_jobs([_oneshot("wall", run_at)])

        assert [d["id"] for d in get_due_jobs()] == []
        # Skipped, not retired: the job must survive to fire at 09:00.
        assert [j["id"] for j in load_jobs()] == ["wall"]

    @pytest.mark.parametrize("run_at", [STALE_RUN_AT, FOREIGN_RUN_AT, NAIVE_RUN_AT])
    def test_due_at_the_wall_clock(self, hermes_home, fake_clock, run_at):
        # 09:00:15 local: 15s late by the wall clock (inside the 120s grace). Read as an instant,
        # the stale offset is 3615s late and the old code retired it without firing.
        _pin(hermes_home, fake_clock, datetime(2026, 10, 27, 9, 0, 15, tzinfo=MADRID))
        save_jobs([_oneshot("wall", run_at)])

        assert [d["id"] for d in get_due_jobs()] == ["wall"]


class TestCreateJobKeepsWallClock:
    def test_a_job_created_across_the_fall_back_fires_at_the_typed_hour(self, hermes_home, fake_clock):
        """The reported case: create at 09:00 the day before, fire the day after the switch."""
        _pin(hermes_home, fake_clock, datetime(2026, 10, 24, 9, 0, 0, tzinfo=MADRID))
        job = create_job("dst", "2026-10-27T09:00:00", deliver="local")
        # Stored on the wall clock, with the zone as it is when written.
        assert datetime.fromisoformat(job["next_run_at"]).replace(tzinfo=None) == datetime(2026, 10, 27, 9, 0)

        # The fall-back lands between write and fire; 08:00:30 on the fire day must not be due.
        _pin(hermes_home, fake_clock, datetime(2026, 10, 27, 8, 0, 30, tzinfo=MADRID))
        assert [d["id"] for d in get_due_jobs()] == []

        _pin(hermes_home, fake_clock, datetime(2026, 10, 27, 9, 0, 10, tzinfo=MADRID))
        assert [d["id"] for d in get_due_jobs()] == [job["id"]]
