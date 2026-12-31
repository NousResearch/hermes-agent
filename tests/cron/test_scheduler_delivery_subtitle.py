"""Regression tests for the subtitle attached to cron push deliveries."""

import datetime as dt
from types import SimpleNamespace

import cron.scheduler_delivery as sd
from gateway.config import Platform


def _freeze_delivery_time(monkeypatch):
    """Fix the instant at 2026-12-17 23:30 UTC, when Auckland is already on Dec 18."""
    real_datetime = dt.datetime
    instant = real_datetime(2026, 12, 17, 23, 30, tzinfo=dt.UTC)

    class FrozenDateTime(real_datetime):
        @classmethod
        def now(cls, tz=None):
            if tz is None:
                return cls(2026, 12, 17, 23, 30)
            return cls.fromtimestamp(instant.timestamp(), tz)

    monkeypatch.setattr(dt, "datetime", FrozenDateTime)


def test_subtitle_uses_the_job_timezone(monkeypatch):
    _freeze_delivery_time(monkeypatch)
    job = {"name": "Morning Briefing", "timezone": "Pacific/Auckland"}
    assert sd._cron_delivery_subtitle(job) == "Morning Briefing for Friday 18 December 2026"

    job["timezone"] = "UTC"
    assert sd._cron_delivery_subtitle(job) == "Morning Briefing for Thursday 17 December 2026"


def test_subtitle_falls_back_to_job_id_and_local_time(monkeypatch):
    _freeze_delivery_time(monkeypatch)
    assert sd._cron_delivery_subtitle({"id": "abc", "timezone": "UTC"}) == (
        "abc for Thursday 17 December 2026"
    )
    assert sd._cron_delivery_subtitle({"name": "Morning Briefing"}) == (
        "Morning Briefing for Thursday 17 December 2026"
    )
    assert sd._cron_delivery_subtitle({"name": "Morning Briefing", "timezone": "Invalid/Zone"}) == (
        "Morning Briefing for Thursday 17 December 2026"
    )


def _target(job):
    """Minimal target for the non-ambiguous live route used by mobile push."""
    return SimpleNamespace(
        job=job,
        thread_id=None,
        platform=Platform.TELEGRAM,
        chat_id="123",
        runtime_adapter=None,
        loop=None,
        notify_delivery=True,
        origin={},
        origin_target=True,
        origin_user_id=None,
        is_relay=False,
        shared_routes=False,
        run_session_id=None,
    )


def test_live_route_metadata_includes_delivery_subtitle(monkeypatch):
    _freeze_delivery_time(monkeypatch)
    job = {"id": "job-1", "name": "Morning Briefing", "timezone": "Europe/London"}

    thread_id, route_metadata, media_metadata = sd._live_route_metadata(_target(job))

    assert thread_id is None
    assert route_metadata["job_id"] == "job-1"
    assert route_metadata["notify"] is True
    assert route_metadata["subtitle"] == "Morning Briefing for Thursday 17 December 2026"
    assert "subtitle" not in media_metadata
