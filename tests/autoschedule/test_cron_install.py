"""The cron installer seam (autoschedule.run_cycle.install_cron_job).

Covers the safety properties the CRON_INTEGRATION.md design mandates: the job
is created PAUSED with no agent turn and no tools, it runs this module as a
script, the schedule follows config (interval form, no croniter), installs are
idempotent by name, and a disabled config installs nothing.
"""

from __future__ import annotations

import pytest

from autoschedule.run_cycle import JOB_NAME, install_cron_job


def _patch_config(monkeypatch, data: dict) -> None:
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: data)


def _cfg(*, enabled: bool = True, minutes: int = 30) -> dict:
    return {
        "autoschedule": {
            "enabled": enabled,
            "scan_interval_minutes": minutes,
            "projects": [],
        }
    }


def test_disabled_config_installs_nothing(monkeypatch, capsys):
    _patch_config(monkeypatch, _cfg(enabled=False))

    assert install_cron_job(dry_run=False) is None
    assert "disabled by config" in capsys.readouterr().out

    from cron.jobs import list_jobs

    assert list_jobs(include_disabled=True) == []


def test_dry_run_previews_without_writing(monkeypatch, capsys):
    _patch_config(monkeypatch, _cfg(minutes=45))

    assert install_cron_job(dry_run=True) is None
    out = capsys.readouterr().out
    assert JOB_NAME in out
    assert "every 45m" in out

    from cron.jobs import list_jobs

    assert list_jobs(include_disabled=True) == []


def test_install_creates_a_paused_no_agent_script_job(monkeypatch):
    _patch_config(monkeypatch, _cfg(minutes=30))

    job = install_cron_job(dry_run=False)

    assert job is not None
    assert job["name"] == JOB_NAME
    # Safety invariants: enabling stays an explicit operator action. The cron
    # store records that canonically as enabled/state/paused_at, not "paused".
    assert job["enabled"] is False
    assert job["state"] == "paused"
    assert job["paused_at"] is not None
    assert job["no_agent"] is True
    # The cycle script runs with no agent tools at all.
    assert job.get("enabled_toolsets") == []
    # It runs THIS module as a script (the direct-execution form).
    assert job["script"].endswith("autoschedule/run_cycle.py")
    # Interval form: no croniter dependency for the scheduled entry point.
    assert "every 30m" in job["schedule_display"] or "30" in str(
        job.get("schedule", "")
    )


def test_install_is_idempotent_by_name(monkeypatch, capsys):
    _patch_config(monkeypatch, _cfg())

    first = install_cron_job(dry_run=False)
    assert first is not None

    assert install_cron_job(dry_run=False) is None  # second call: no duplicate
    assert "already exists" in capsys.readouterr().out

    from cron.jobs import list_jobs

    stored = [j for j in list_jobs(include_disabled=True) if j.get("name") == JOB_NAME]
    assert len(stored) == 1
    assert stored[0]["state"] == "paused"


def test_cli_install_dry_run_writes_nothing(monkeypatch, capsys):
    _patch_config(monkeypatch, _cfg())

    from autoschedule.run_cycle import main

    assert main(["--install-dry-run"]) == 0
    assert "would create cron job" in capsys.readouterr().out

    from cron.jobs import list_jobs

    assert list_jobs(include_disabled=True) == []
