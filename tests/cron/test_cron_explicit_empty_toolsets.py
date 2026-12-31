"""An explicitly-set EMPTY per-job toolset allowlist must mean 'nothing allowed' end to end.

The create/update normalizers turned ``enabled_toolsets=[]`` into null, and the dispatch
resolver treated a stored ``[]`` as absent (falsy), so a locked-down job silently widened
back to the platform default — every toolset (#82010). Absent/null keeps meaning
'no per-job restriction'."""

from __future__ import annotations

import pytest


@pytest.fixture
def hermes_env(tmp_path, monkeypatch):
    """Isolate HERMES_HOME for each test so jobs don't leak between tests."""
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "scripts").mkdir()
    (home / "cron").mkdir()

    monkeypatch.setenv("HERMES_HOME", str(home))

    import importlib

    import cron.jobs
    importlib.reload(cron.jobs)
    import cron.scheduler
    importlib.reload(cron.scheduler)
    return home


def test_update_path_preserves_explicit_empty_allowlist(hermes_env):
    from cron.jobs import create_job, update_job

    job = create_job(prompt="daily digest", schedule="every 1h")
    assert job["enabled_toolsets"] is None  # absent = no per-job restriction

    updated = update_job(job["id"], {"enabled_toolsets": []})
    assert updated is not None and updated["enabled_toolsets"] == []


def test_scheduler_resolves_explicit_empty_as_zero_toolsets(hermes_env):
    from cron.scheduler import _resolve_cron_enabled_toolsets

    # [] = zero toolsets, fail closed — not a fall-through to the platform default.
    assert _resolve_cron_enabled_toolsets({"enabled_toolsets": []}, {}) == []
    # Absent stays 'no per-job restriction': the platform default selection still applies.
    assert _resolve_cron_enabled_toolsets({}, {})


def test_cronjob_tool_roundtrip_preserves_explicit_empty(hermes_env):
    """The reporter's exact path: cronjob create with enabled_toolsets=[] from a session."""
    import json

    from cron.jobs import get_job
    from tools.cronjob_tools import cronjob

    result = json.loads(cronjob(
        action="create", prompt="daily digest", schedule="every 1h", enabled_toolsets=[]))
    assert result["success"] is True, result

    job = get_job(result["job_id"])
    assert job is not None and job["enabled_toolsets"] == []
