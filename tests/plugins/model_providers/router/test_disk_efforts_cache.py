"""Disk-mirror path for the Ramp Router reasoning-efforts cache.

A cold process with ``cache/router_catalog.json`` must answer
``supported_reasoning_efforts`` from the mirror. The per-profile cache
refactor left ``_DISK_TTL_SECONDS`` undefined, so the first disk read
raised ``NameError`` (fresh/stale ``ts``) or discarded the mirror
(unparseable ``ts`` swallowed by ``_load_disk``).
"""

from __future__ import annotations

import json
import sys
import time

import pytest


def _router_plugin_module():
    from providers import get_provider_profile

    profile = get_provider_profile("router")
    assert profile is not None, "router profile must be registered"
    return profile, sys.modules[type(profile).__module__]


@pytest.fixture
def cold_disk_mirror(monkeypatch):
    """Cold in-memory cache with a real on-disk efforts mirror."""
    profile, mod = _router_plugin_module()
    monkeypatch.setattr(mod, "_efforts_cache", None)
    monkeypatch.setattr(mod, "_disk_checked", False)
    monkeypatch.setattr(mod, "_warm_started", False)
    path = mod._disk_path()
    assert path is not None
    path.parent.mkdir(parents=True, exist_ok=True)

    def _write(ts):
        path.write_text(
            json.dumps({"ts": ts, "efforts": {"grok-4.6": ["low", "high"]}}),
            encoding="utf-8",
        )

    return profile, _write


@pytest.mark.parametrize(
    "ts_factory",
    (
        lambda: time.time(),
        lambda: time.time() - (48 * 60 * 60),
        lambda: "not-a-timestamp",
    ),
    ids=("fresh", "stale", "unparseable"),
)
def test_cold_process_serves_efforts_from_disk_mirror(cold_disk_mirror, ts_factory):
    """First lookup after restart must use the disk mirror, including a stale or unparseable timestamp."""
    profile, write_mirror = cold_disk_mirror
    write_mirror(ts_factory())
    assert profile.supported_reasoning_efforts("grok-4.6") == ("low", "high")
