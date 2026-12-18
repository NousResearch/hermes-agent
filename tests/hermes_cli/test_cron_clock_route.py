"""The clock an inherited-zone routine runs on comes from the agent's own profile, not the viewer.

Desktop previews a new routine's next run; a routine that follows its agent's zone runs on the agent
computer's clock (the profile's ``timezone``, else the host's), which can be hours from the viewer's.
"""

from __future__ import annotations

import asyncio
import time

import pytest

pytest.importorskip("fastapi")


def test_clock_route_reports_the_profile_zone(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_TIMEZONE", raising=False)
    (tmp_path / "config.yaml").write_text("timezone: Asia/Tokyo\n")

    import hermes_time
    from hermes_cli.web_routers import cron as cron_router

    hermes_time.reset_cache()
    try:
        clock = asyncio.run(cron_router.get_cron_clock())
    finally:
        hermes_time.reset_cache()

    assert clock == {"timezone": "Asia/Tokyo", "utc_offset_minutes": 540}


def test_clock_route_keeps_an_unnamed_fractional_offset(tmp_path, monkeypatch):
    """A POSIX ``TZ`` rule names no zone: report its offset, not /etc/localtime's unrelated zone."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_TIMEZONE", raising=False)
    monkeypatch.setenv("TZ", "NPT-5:45")
    time.tzset()

    import hermes_time
    from hermes_cli.web_routers import cron as cron_router

    hermes_time.reset_cache()
    try:
        clock = asyncio.run(cron_router.get_cron_clock())
    finally:
        hermes_time.reset_cache()
        monkeypatch.undo()
        time.tzset()

    assert clock == {"timezone": "", "utc_offset_minutes": 345}
