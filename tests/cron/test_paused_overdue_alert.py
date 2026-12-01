"""Tests for the paused-overdue alert pass (cron/scheduler_tick.py).

Paused is not green: a no-agent recurring job gated by the pause marker never enters the due
scan (``is_job_runnable``), so a parked lane looks identical to a green=silent one and cannot
self-report (feedback 83573a5a2d0b0ebb — a watch lane sat paused 3 days while an inbound
backlog accumulated unnoticed). The tick pass emits ONE overdue alert per pause episode to
the job's own delivery target, dedupes via a persisted ``paused_overdue_alerted_at`` marker
superseded by a newer ``paused_at``, and honours ``HERMES_CRON_PAUSED_OVERDUE_HOURS``
(default 48h == 2880 laps of the 60s ticker; ``<= 0`` disables).
"""

from __future__ import annotations

from datetime import datetime, timedelta, UTC

import pytest

from cron.scheduler_tick import _alert_overdue_paused_jobs

NOW = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)


@pytest.fixture
def cron_store(tmp_path, monkeypatch):
    """Redirected cron store + frozen-but-movable clock + captured sends."""
    monkeypatch.setattr("cron.jobs.CRON_DIR", tmp_path / "cron")
    monkeypatch.setattr("cron.jobs.JOBS_FILE", tmp_path / "cron" / "jobs.json")
    monkeypatch.setattr("cron.jobs.OUTPUT_DIR", tmp_path / "cron" / "output")
    clock = {"now": NOW}
    monkeypatch.setattr("cron.jobs._hermes_now", lambda: clock["now"])
    import cron.scheduler_delivery as delivery
    sends: list[tuple[str, str]] = []
    monkeypatch.setattr(
        delivery, "_deliver_result",
        lambda job, content, *a, **kw: sends.append((job["id"], content)) or None)
    return clock, sends


def _plant(job_id: str = "lane-watch", **over):
    """Seed a recurring no-agent job record directly (bypasses create doors)."""
    from cron.jobs import load_jobs, save_jobs

    base = {
        "id": job_id,
        "name": "INTAKE-WATCH",
        "prompt": None,
        "script": "w.sh",
        "no_agent": True,
        "schedule": {"kind": "interval", "minutes": 60, "display": "every 1h"},
        "schedule_display": "every 1h",
        "repeat": {"times": None, "completed": 0},
        "enabled": True,
        "state": "scheduled",
        "paused_at": None,
        "paused_reason": None,
        "next_run_at": NOW.isoformat(),
        "last_run_at": None,
        "last_status": None,
        "last_error": None,
        "last_delivery_error": None,
        "created_at": (NOW - timedelta(days=9)).isoformat(),
        "deliver": "local",
    }
    base.update(over)
    jobs = load_jobs()
    jobs.append(base)
    save_jobs(jobs)
    return job_id


def _park(clock: dict, job_id: str, hours: int) -> dict:
    """Pause through the real door ``hours`` before NOW so paused_at carries the
    production shape, then restore the clock."""
    from cron.jobs import pause_job

    clock["now"] = NOW - timedelta(hours=hours)
    paused = pause_job(job_id)
    clock["now"] = NOW
    assert paused is not None
    return paused


class TestPausedOverdueAlert:
    def test_fires_once_per_episode_and_stamps_marker(self, cron_store):
        clock, sends = cron_store
        jid = _plant()
        _park(clock, jid, 49)

        _alert_overdue_paused_jobs()

        assert len(sends) == 1
        from cron.jobs import get_job
        assert get_job(jid)["paused_overdue_alerted_at"] == NOW.isoformat()

        _alert_overdue_paused_jobs()
        assert len(sends) == 1  # exactly-one-per-episode: the marker suppresses the second pass

    def test_alert_text_names_job_instant_and_reason(self, cron_store):
        clock, sends = cron_store
        jid = _plant(name="REFLECTIONS-WATCH")
        paused = _park(clock, jid, 49)

        _alert_overdue_paused_jobs()

        text = sends[0][1]
        assert "REFLECTIONS-WATCH" in text
        assert paused["paused_at"] in text
        assert "manual pause with no reason recorded" in text
        assert "paused is not green" in text.lower()
        assert "49.0h" in text

    def test_scope_excludes_agent_one_shot_young_and_state_only(self, cron_store):
        clock, sends = cron_store
        agent = _plant("agent-job", no_agent=False, prompt="do it", script=None)
        one_shot = _plant(
            "one-shot",
            schedule={"kind": "once", "run_at": (NOW - timedelta(hours=100)).isoformat(),
                      "display": "once"})
        young = _plant("young")
        # Half-pause carrying only the state marker: no paused_at to age -> must skip, not crash.
        _plant("state-only", state="paused", enabled=False)
        _park(clock, agent, 49)
        _park(clock, one_shot, 49)
        _park(clock, young, 10)

        _alert_overdue_paused_jobs()

        assert sends == []

    def test_repause_supersedes_the_marker_and_re_arms(self, cron_store):
        clock, sends = cron_store
        from cron.jobs import get_job, pause_job, resume_job

        jid = _plant()
        _park(clock, jid, 49)
        _alert_overdue_paused_jobs()
        assert len(sends) == 1

        clock["now"] = NOW + timedelta(hours=2)
        resume_job(jid)
        pause_job(jid, reason="second episode")
        assert get_job(jid)["paused_overdue_alerted_at"] == NOW.isoformat()  # survives resume

        clock["now"] = NOW + timedelta(hours=51)
        _alert_overdue_paused_jobs()
        assert len(sends) == 2  # newer paused_at supersedes the stale marker
        assert get_job(jid)["paused_overdue_alerted_at"] == (
            NOW + timedelta(hours=51)).isoformat()

    def test_zero_knob_disables_and_garbage_falls_back_to_default(self, cron_store, monkeypatch):
        clock, sends = cron_store
        old = _plant("old-lane")
        young = _plant("young-lane")
        _park(clock, old, 49)
        _park(clock, young, 2)

        monkeypatch.setenv("HERMES_CRON_PAUSED_OVERDUE_HOURS", "0")
        _alert_overdue_paused_jobs()
        assert sends == []

        monkeypatch.setenv("HERMES_CRON_PAUSED_OVERDUE_HOURS", "garbage")
        _alert_overdue_paused_jobs()
        assert [s[0] for s in sends] == ["old-lane"]  # 48h default restored, young stays quiet

    def test_low_knob_lowers_the_threshold(self, cron_store, monkeypatch):
        clock, sends = cron_store
        jid = _plant()
        _park(clock, jid, 2)
        monkeypatch.setenv("HERMES_CRON_PAUSED_OVERDUE_HOURS", "1")

        _alert_overdue_paused_jobs()
        assert len(sends) == 1

    def test_delivery_blowup_never_propagates_and_marker_still_stands(
            self, cron_store, monkeypatch):
        clock, _ = cron_store
        import cron.scheduler_delivery as delivery

        def boom(job, content, *a, **kw):
            raise RuntimeError("send exploded")

        monkeypatch.setattr(delivery, "_deliver_result", boom)
        jid = _plant()
        _park(clock, jid, 49)

        _alert_overdue_paused_jobs()  # must not raise

        from cron.jobs import get_job
        assert get_job(jid)["paused_overdue_alerted_at"] == NOW.isoformat()
        _alert_overdue_paused_jobs()  # at-most-once: the stamped marker suppresses a retry storm
