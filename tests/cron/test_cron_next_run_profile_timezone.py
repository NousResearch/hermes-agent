"""Regression test for #97905 / carrier PR #92489.

A multiplex ticker (desktop dashboard backend, multiplex gateway) resolves
``hermes_time`` under the process's own startup profile, then ticks OTHER
profiles' cron stores via ``set_hermes_home_override()`` + ``use_cron_store()``.
Before the profile-keyed timezone cache, the first profile's resolved zone
was process-global, so ``compute_next_run`` / ``create_job`` / ``mark_job_run``
persisted ``next_run_at`` into the ticked profile's jobs.json with the FOREIGN
process's UTC offset — e.g. ``0 14 * * *`` for an America/New_York profile
stored as ``14:00+00:00``, which becomes due at 10:00 ET and fires four hours
early (#97905; single-profile sibling report #88220).

The invariant pinned here: ``next_run_at`` written during a foreign-process
tick carries the JOB-OWNING profile's configured UTC offset.
"""
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

import hermes_time


@pytest.fixture(autouse=True)
def _fresh_tz_cache(monkeypatch):
    monkeypatch.delenv("HERMES_TIMEZONE", raising=False)
    hermes_time.reset_cache()
    yield
    hermes_time.reset_cache()


def test_foreign_process_tick_persists_owning_profile_offset(
    tmp_path, monkeypatch
):
    """next_run_at persisted during a multiplex tick uses the ticked
    profile's timezone, not the backend process's."""
    backend_home = tmp_path / "backend"  # desktop backend's own profile: UTC
    profile_a = tmp_path / "north-caribbean"  # job-owning profile: Eastern
    backend_home.mkdir()
    profile_a.mkdir()
    (backend_home / "config.yaml").write_text(
        "timezone: UTC\n", encoding="utf-8"
    )
    (profile_a / "config.yaml").write_text(
        "timezone: America/New_York\n", encoding="utf-8"
    )

    monkeypatch.setenv("HERMES_HOME", str(backend_home))

    # Backend process resolves its own timezone first (process startup).
    assert hermes_time.now().utcoffset() == datetime.now(
        ZoneInfo("UTC")
    ).utcoffset()

    from hermes_constants import (
        reset_hermes_home_override,
        set_hermes_home_override,
    )
    from cron.jobs import create_job, load_jobs, use_cron_store

    # Exactly the scoping the multiplex ticker applies per profile
    # (cron/scheduler_provider.py::_tick_profiles).
    token = set_hermes_home_override(str(profile_a))
    try:
        with use_cron_store(profile_a):
            create_job(name="daily-2pm", prompt="x", schedule="0 14 * * *")
            job = load_jobs()[0]
    finally:
        reset_hermes_home_override(token)

    next_run = datetime.fromisoformat(job["next_run_at"])
    # The offset New York uses AT next_run, not today: across a DST change
    # (e.g. run on Oct 31 for a Nov 1 job) the two differ by an hour.
    expected_offset = next_run.replace(
        tzinfo=ZoneInfo("America/New_York")
    ).utcoffset()
    assert next_run.utcoffset() == expected_offset, (
        f"next_run_at {job['next_run_at']} persisted with foreign offset "
        f"{next_run.utcoffset()} instead of the owning profile's "
        f"{expected_offset} — fires (offset delta) early (#97905)"
    )
    # And the wall clock honors the cron expression in the profile's zone.
    assert (next_run.hour, next_run.minute) == (14, 0)


@pytest.mark.parametrize("launch_zone,owner_zone,owner_hour,offset", [
    ("UTC", "Asia/Bangkok", 13, "+07:00"),
    ("Asia/Taipei", "Asia/Tokyo", 15, "+09:00"),
])
def test_host_clock_does_not_consume_a_routed_profiles_due_slots(
    tmp_path, monkeypatch, fake_clock, launch_zone, owner_zone, owner_hour, offset
):
    """A host without multiplexed adapters still ticks other profiles (#167961)."""
    from cron.jobs import claim_job_for_fire, create_job, get_due_jobs, get_job, mark_job_run
    from cron.scheduler_provider import _profile_cron_scope

    host = tmp_path / "host"
    profile = host / "profiles" / "worker"
    profile.mkdir(parents=True)
    (host / "config.yaml").write_text("timezone: America/New_York\n", encoding="utf-8")
    (profile / "config.yaml").write_text(f"timezone: {owner_zone}\n", encoding="utf-8")
    fake_clock.freeze("2026-12-11T05:59:38+00:00")

    # Schedule as the owning profile, then scan from a host launched with a different zone.
    with monkeypatch.context() as standalone:
        standalone.setenv("HERMES_HOME", str(profile))
        job_id = create_job(name="every minute", prompt="x", schedule="* * * * *")["id"]
        job = get_job(job_id)
        assert job is not None
        assert job["next_run_at"] == f"2026-12-11T{owner_hour}:00:00{offset}"

    monkeypatch.setenv("HERMES_HOME", str(host))
    monkeypatch.setenv("HERMES_TIMEZONE", launch_zone)
    assert hermes_time.get_timezone_name() == launch_zone
    for minute in (1, 2):
        fake_clock.advance(60)
        with _profile_cron_scope(profile):
            assert [job["id"] for job in get_due_jobs()] == [job_id]
            assert hermes_time.get_timezone_name() == owner_zone
            assert claim_job_for_fire(job_id)
            assert mark_job_run(job_id, success=True)
            job = get_job(job_id)
            assert job is not None
            assert job["next_run_at"] == f"2026-12-11T{owner_hour}:{minute:02d}:00{offset}"
        assert hermes_time.get_timezone_name() == launch_zone
