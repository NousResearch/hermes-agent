"""Bounded late-delivery window (``grace_minutes``) for one-shot cron jobs (#180994).

Real local cron store, real execution ledger, and simulated clock under a temp HERMES_HOME.
Covers validation, ``+15m`` / ``+120m`` / ``+121m`` boundaries, ``grace_minutes=0``, ``catch_up``
precedence, expired-vs-failed recording, restart recovery, drain holds, and already-claimed
occurrences (at-most-once delivery).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from cron import dispatch_hold, jobs
from cron.executions import list_executions

BASE_NOW = datetime(2026, 12, 31, 10, 0, 0, tzinfo=UTC)


class _Clock:
    def __init__(self, initial: datetime):
        self.current = initial

    def now(self) -> datetime:
        return self.current

    def set(self, when: datetime) -> None:
        self.current = when


@pytest.fixture
def env(tmp_path, monkeypatch):
    clock = _Clock(BASE_NOW)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(jobs, "_hermes_now", clock.now)
    with jobs.use_cron_store(tmp_path):
        yield tmp_path, clock


def _ledger(job_id: str) -> list[dict]:
    return list_executions(job_id=job_id)


def _create_oneshot(
    *,
    due_at: datetime,
    grace_minutes=None,
    catch_up=None,
    name: str = "reminder",
) -> dict:
    return jobs.create_job(
        prompt="remind me",
        schedule=due_at.isoformat(),
        name=name,
        deliver="local",
        grace_minutes=grace_minutes,
        catch_up=catch_up,
    )


class TestOneshotGraceValidation:
    def test_create_and_update_accept_grace_minutes_for_oneshot(self, env):
        due = BASE_NOW + timedelta(hours=1)
        job = _create_oneshot(due_at=due)
        updated = jobs.update_job(job["id"], {"grace_minutes": 120})
        assert updated["grace_minutes"] == 120

        zeroed = jobs.update_job(job["id"], {"grace_minutes": 0})
        assert zeroed["grace_minutes"] == 0, "0 must persist as an explicit value"

        cleared = jobs.update_job(job["id"], {"grace_minutes": ""})
        assert "grace_minutes" not in cleared

    def test_interval_schedule_still_rejects_grace_minutes(self, env):
        with pytest.raises(ValueError, match="grace_minutes only applies to cron"):
            jobs.create_job(prompt="p", schedule="every 15m", deliver="local", grace_minutes=30)

    def test_cronjob_tool_accepts_oneshot_grace_minutes_on_create_and_update(self, env):
        from tools.cronjob_tools import cronjob

        due = (BASE_NOW + timedelta(hours=1)).isoformat()
        created = json.loads(cronjob(
            action="create", prompt="remind", schedule=due, deliver="local", grace_minutes=120))
        assert created["success"] is True, created
        assert jobs.get_job(created["job_id"])["grace_minutes"] == 120

        updated = json.loads(cronjob(
            action="update", job_id=created["job_id"], grace_minutes=60))
        assert updated["success"] is True, updated
        assert jobs.get_job(created["job_id"])["grace_minutes"] == 60

    def test_cron_doctor_does_not_flag_oneshot_grace_minutes(self, env):
        from hermes_cli.cron import _cron_doctor_issues_for_job

        due = BASE_NOW + timedelta(hours=1)
        job = _create_oneshot(due_at=due, grace_minutes=120)
        issues = _cron_doctor_issues_for_job(job)
        assert not any("grace_minutes" in issue for issue in issues), issues

    def test_create_still_rejects_past_oneshot_beyond_default_grace(self, env):
        past = BASE_NOW - timedelta(minutes=10)
        with pytest.raises(ValueError, match="in the past"):
            _create_oneshot(due_at=past, grace_minutes=120)


class TestOneshotGraceBoundaries:
    def test_omitted_grace_preserves_default_120s_expiration(self, env):
        _home, clock = env
        due = BASE_NOW + timedelta(hours=1)
        job = _create_oneshot(due_at=due, catch_up=False)

        clock.set(due + timedelta(minutes=15))
        assert jobs.get_due_jobs() == []
        assert jobs.get_job(job["id"]) is None
        rows = _ledger(job["id"])
        assert [r["status"] for r in rows] == ["missed"]
        assert rows[0]["started_at"] is None

    @pytest.mark.parametrize("late_minutes", [15, 120])
    def test_within_bounded_window_fires_once_even_with_catch_up_false(self, env, late_minutes):
        _home, clock = env
        due = BASE_NOW + timedelta(hours=1)
        job = _create_oneshot(due_at=due, grace_minutes=120, catch_up=False)

        clock.set(due + timedelta(minutes=late_minutes))
        returned = jobs.get_due_jobs()
        assert [j["id"] for j in returned] == [job["id"]]
        # Within grace is a normal bounded late fire, not an outage recovery stamp.
        assert "outage" not in (returned[0].get("run_claim") or {})
        assert _ledger(job["id"]) == []

    def test_past_bounded_window_expires_separately_from_execution_failure(self, env):
        _home, clock = env
        due = BASE_NOW + timedelta(hours=1)
        job = _create_oneshot(due_at=due, grace_minutes=120, catch_up=False)

        clock.set(due + timedelta(minutes=121))
        assert jobs.get_due_jobs() == []
        assert jobs.get_job(job["id"]) is None

        rows = _ledger(job["id"])
        assert len(rows) == 1
        assert rows[0]["status"] == "missed"
        assert rows[0]["status"] != "failed"
        assert rows[0]["started_at"] is None

        outputs = list((jobs.get_cron_output_dir() / job["id"]).glob("*.md"))
        assert len(outputs) == 1
        assert "grace window: 7200s" in outputs[0].read_text(encoding="utf-8")

    def test_grace_zero_keeps_120s_tick_tolerance_and_expires_afterward(self, env):
        _home, clock = env
        due = BASE_NOW + timedelta(hours=1)
        on_time = _create_oneshot(due_at=due, grace_minutes=0, catch_up=False, name="on-time")
        clock.set(due + timedelta(seconds=30))
        assert [j["id"] for j in jobs.get_due_jobs()] == [on_time["id"]]

        # Exact 120s tick-tolerance boundary still fires once.
        clock.set(BASE_NOW)
        at_floor = _create_oneshot(due_at=due, grace_minutes=0, catch_up=False, name="at-floor")
        clock.set(due + timedelta(seconds=120))
        assert at_floor["id"] in [j["id"] for j in jobs.get_due_jobs()]

        # Past the 120s floor (+3m) expires and records as missed.
        clock.set(BASE_NOW)
        expired = _create_oneshot(due_at=due, grace_minutes=0, catch_up=False, name="expired")
        clock.set(due + timedelta(minutes=3))
        assert expired["id"] not in [j["id"] for j in jobs.get_due_jobs()]
        assert [r["status"] for r in _ledger(expired["id"])] == ["missed"]

    def test_catch_up_precedence_with_grace_minutes(self, env):
        _home, clock = env
        due = BASE_NOW + timedelta(hours=1)
        default_policy = _create_oneshot(due_at=due, grace_minutes=120, name="default-catch-up")
        unbounded = _create_oneshot(
            due_at=due, grace_minutes=120, catch_up=True, name="catch-up-true")

        clock.set(due + timedelta(minutes=121))
        due_ids = [j["id"] for j in jobs.get_due_jobs()]
        assert due_ids == [unbounded["id"]]
        assert jobs.get_job(default_policy["id"]) is None
        assert [r["status"] for r in _ledger(default_policy["id"])] == ["missed"]


class TestOneshotGraceRecoveryAndDeduplication:
    def test_restart_after_dispatch_never_delivers_twice(self, env):
        _home, clock = env
        due = BASE_NOW + timedelta(hours=1)
        job = _create_oneshot(due_at=due, grace_minutes=120, catch_up=False)

        # First tick at +15m picks up the reminder and claims dispatch.
        clock.set(due + timedelta(minutes=15))
        first = jobs.get_due_jobs()
        assert [j["id"] for j in first] == [job["id"]]
        assert jobs.claim_dispatch(job["id"]) is True

        # Simulated restart 1 minute later (live run_claim): must not re-deliver.
        clock.set(due + timedelta(minutes=16))
        assert jobs.get_due_jobs() == []

        # Simulated restart 50 minutes after due (past 30m run_claim TTL, still inside 120m grace):
        # repeat.completed >= times must retire the wedged entry rather than delivering twice.
        clock.set(due + timedelta(minutes=50))
        assert jobs.get_due_jobs() == []
        assert jobs.get_job(job["id"]) is None

    def test_already_claimed_fire_occurrence_is_never_redispatched_within_grace(self, env):
        _home, clock = env
        due = BASE_NOW + timedelta(hours=1)
        job = _create_oneshot(due_at=due, grace_minutes=120, catch_up=False)

        # Claimed for fire at +15m (e.g. external trigger or another worker).
        clock.set(due + timedelta(minutes=15))
        assert jobs.claim_job_for_fire(job["id"]) is True

        # Scan while fire_claim is live (+16m) AND after FIRE_CLAIM_TTL_SECONDS (+40m, still in
        # the 120m grace window): neither scan may re-dispatch or delete the record.
        for late_minutes in (16, 40):
            clock.set(due + timedelta(minutes=late_minutes))
            assert jobs.get_due_jobs() == []
            assert jobs.get_job(job["id"]) is not None

    def test_drain_hold_extends_bounded_grace_for_unclaimed_but_not_claimed_oneshot(self, env):
        _home, clock = env
        due = BASE_NOW + timedelta(hours=1)
        unclaimed = _create_oneshot(due_at=due, grace_minutes=120, catch_up=False, name="unclaimed")
        claimed = _create_oneshot(due_at=due, grace_minutes=120, catch_up=False, name="claimed")

        # Gateway drain held dispatch across the due instant: [due - 60s, due + 180s].
        dispatch_hold.note_held(now=(due - timedelta(seconds=60)).timestamp())
        dispatch_hold.note_held(now=(due + timedelta(seconds=180)).timestamp())

        # Mark one job as already having a fire_claim before recovery.
        stored = jobs.load_jobs()
        for row in stored:
            if row["id"] == claimed["id"]:
                row["fire_claim"] = {"at": (due + timedelta(minutes=1)).isoformat(), "by": "other:1:tok"}
        jobs.save_jobs(stored)

        # At +121m (past raw 120m, inside hold-extended 120m from due+240s):
        # unclaimed fires once; claimed does not fire.
        clock.set(due + timedelta(minutes=121))
        assert [j["id"] for j in jobs.get_due_jobs()] == [unclaimed["id"]]

        # A fresh unclaimed one-shot well past the hold-extended window (+130m) still expires.
        clock.set(BASE_NOW)
        too_late = _create_oneshot(due_at=due, grace_minutes=120, catch_up=False, name="too-late")
        clock.set(due + timedelta(minutes=130))
        assert too_late["id"] not in [j["id"] for j in jobs.get_due_jobs()]
        assert jobs.get_job(too_late["id"]) is None
        assert [r["status"] for r in _ledger(too_late["id"])] == ["missed"]
