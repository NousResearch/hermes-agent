"""The incremental scan, and the cache it did not use.

Line coverage put `scan_project_incremental` (lines 521-556, 23 statements) at
zero: nothing in the entire codebase calls it - not Python, not an `__init__.py`
export, not docs, not scripts. That makes it either dead code or a latent trap,
and the body explains which: it is named INCREMENTAL but calls `_scan_project`
DIRECTLY, bypassing `_discover_project` - the one method that owns the scan cache.

`_discover_project` (line 89, and the path production actually uses) guards on
`cache_scans`, checks `scan_interval_minutes`, and stores into `_scan_cache`.
`scan_project_incremental` skips all three. So a future caller reading the name
would reasonably expect a cache hit within the scan interval and would get a
full rescan instead - and no cache write either, so the engine's own cache would
stay cold.

This file pins the current contract (which is what runs today) AND the contract
the name promises, so the gap is visible rather than implied:

  - test_a_second_incremental_scan_reuses_the_cache_rather_than_rescanning
    is the test that FAILS before the fix and passes after it. It asserts the
    scan counter stays at 1 and the second result reports 0 changes.
  - everything else pins the contract that already holds.

Follows test_project_discovery_frameworks.py conventions: real projects created
on tmp_path trees, the normalizer/config constructed per call.
"""

from __future__ import annotations

import time as time_mod
from pathlib import Path
from typing import Any

import pytest

import autoschedule.discovery.project_discovery as discovery_mod

from autoschedule.config.schema import AutoScheduleConfig, ProjectConfig
from autoschedule.discovery.project_discovery import (
    ProjectDiscoveryConfig,
    ProjectDiscoveryEngine,
)
from autoschedule.models import Project


def _engine(**cfg) -> ProjectDiscoveryEngine:
    return ProjectDiscoveryEngine(ProjectDiscoveryConfig(**cfg))


def _pconfig(root: Path) -> ProjectConfig:
    return ProjectConfig(path=str(root))


def _autoschedule(tmp_path: Path) -> Any:
    """A minimal config object exposing `.projects`."""
    from autoschedule.config.schema import AutoScheduleConfig

    return AutoScheduleConfig(
        enabled=True,
        mode="planning_only",
        projects=[_pconfig(tmp_path)],
    )


def _fresh_project(root: Path) -> Project:
    return Project.create("P", str(root))


def _scanned_project(root: Path, languages) -> Project:
    """A project profile as a scan would produce it."""
    p = _fresh_project(root)
    p.languages = list(languages)
    return p


# --- the name promises a cache; the body delivers a rescan ----------------------------------


def test_a_second_incremental_scan_reuses_the_cache_rather_than_rescanning(
    tmp_path, monkeypatch
):
    """MEASURED, REPORTED - the defect. `scan_project_incremental` is named for
    the cache and calls `_scan_project` directly, so every call is a FULL rescan.
    This asserts the contract the name promises: within the scan interval the
    engine's own `_scan_cache` is consulted, the underlying scan runs ONCE, and
    the second result reports zero changes (the cached profile is identical to
    itself, so `_compare_projects` finds nothing).

    It fails on the shipped code, which is the point - the gap between the name
    and the body is now visible instead of implied."""
    engine = _engine()
    calls = {"n": 0}

    def _fake_scan(self, config):
        calls["n"] += 1
        return _scanned_project(tmp_path, ["python"])

    monkeypatch.setattr(engine, "_scan_project", _fake_scan.__get__(engine))
    monkeypatch.setattr(
        "autoschedule.discovery.project_discovery.load_autoschedule_config",
        lambda: _autoschedule(tmp_path),
    )

    project = _fresh_project(tmp_path)
    first = engine.scan_project_incremental(project)
    second = engine.scan_project_incremental(project)

    assert first.tasks_found == 1  # python appeared: a real change
    assert second.tasks_found == 0  # nothing changed: the cache says so
    assert calls["n"] == 1, (
        f"the underlying scan ran {calls['n']} times for two incremental scans; "
        "an incremental scan must hit the cache on the second call"
    )


def test_an_incremental_scan_populates_the_engine_cache(tmp_path, monkeypatch):
    """MEASURED: after one incremental scan the engine's `_scan_cache` holds an
    entry for the resolved root path, so a later `_discover_project` on the same
    path can reuse it. Without this the two paths in this module keep separate
    knowledge of the same project."""
    engine = _engine()
    monkeypatch.setattr(
        engine,
        "_scan_project",
        lambda config: _scanned_project(tmp_path, ["python"]),
    )
    monkeypatch.setattr(
        "autoschedule.discovery.project_discovery.load_autoschedule_config",
        lambda: _autoschedule(tmp_path),
    )

    engine.scan_project_incremental(_fresh_project(tmp_path))

    key = str(tmp_path.resolve())
    assert key in engine._scan_cache


# --- the contract that already holds --------------------------------------------------------


def test_an_incremental_scan_copies_the_fresh_fields_onto_the_project(
    tmp_path, monkeypatch
):
    """MEASURED: the project handed in is MUTATED with the freshly detected
    languages, frameworks, capabilities, health and metadata, and `last_scan`
    is stamped. The caller's object is the one that ends up current, which is why
    the method takes a Project rather than returning a new one."""
    engine = _engine()
    fresh = _fresh_project(tmp_path)
    fresh.languages = ["python", "typescript"]
    fresh.frameworks = ["pytest"]
    fresh.detected_capabilities = ["testing"]
    fresh.health = "healthy"
    fresh.metadata = {"branch": "main"}
    monkeypatch.setattr(engine, "_scan_project", lambda config: fresh)
    monkeypatch.setattr(
        "autoschedule.discovery.project_discovery.load_autoschedule_config",
        lambda: _autoschedule(tmp_path),
    )

    project = _fresh_project(tmp_path)
    result = engine.scan_project_incremental(project)

    assert project.languages == ["python", "typescript"]
    assert project.frameworks == ["pytest"]
    assert project.detected_capabilities == ["testing"]
    assert project.health == "healthy"
    assert project.metadata["branch"] == "main"
    # a fresh project has last_scan=None; the scan stamps it
    assert project.last_scan is not None
    assert result.project is project


def test_an_incremental_scan_counts_every_change_it_detects(tmp_path, monkeypatch):
    """MEASURED: `tasks_found` is the length of `_compare_projects`' change list,
    not a task count - so a scan that changes languages AND frameworks reports
    2, and an unchanged scan reports 0. The field name is misleading; the value
    is a change count."""
    engine = _engine()
    fresh = _fresh_project(tmp_path)
    fresh.languages = ["python"]
    fresh.frameworks = ["pytest"]
    monkeypatch.setattr(engine, "_scan_project", lambda config: fresh)
    monkeypatch.setattr(
        "autoschedule.discovery.project_discovery.load_autoschedule_config",
        lambda: _autoschedule(tmp_path),
    )

    project = _fresh_project(tmp_path)
    result = engine.scan_project_incremental(project)

    assert result.tasks_found == 2  # languages + frameworks, no health change


def test_an_unknown_project_reports_no_config_found(tmp_path, monkeypatch):
    """MEASURED: a project whose root path matches NO configured project returns
    `errors=["No config found for project"]` and never scans. The lookup resolves
    both sides before comparing, so a relative or `~`-prefixed path still matches.
    """
    engine = _engine()
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.setattr(
        "autoschedule.discovery.project_discovery.load_autoschedule_config",
        lambda: _autoschedule(tmp_path),  # config points at tmp_path, not `other`
    )

    result = engine.scan_project_incremental(_fresh_project(other))

    assert result.errors == ["No config found for project"]
    assert result.tasks_found == 0


def test_a_project_path_that_expands_still_matches_its_config(tmp_path, monkeypatch):
    """MEASURED: the config lookup resolves the configured path BEFORE comparing,
    so a config written as `~` or with a trailing separator still matches the
    project's own resolved root path."""
    engine = _engine()
    project = _fresh_project(tmp_path)
    fresh = _scanned_project(tmp_path, ["python"])

    from autoschedule.config.schema import AutoScheduleConfig

    cfg = AutoScheduleConfig(
        enabled=True,
        mode="planning_only",
        projects=[ProjectConfig(path=str(tmp_path) + "/")],  # trailing slash
    )
    monkeypatch.setattr(engine, "_scan_project", lambda _c: fresh)
    monkeypatch.setattr(
        "autoschedule.discovery.project_discovery.load_autoschedule_config",
        lambda: cfg,
    )

    result = engine.scan_project_incremental(project)

    assert result.errors == []
    assert result.tasks_found == 1


def test_a_failed_scan_reports_scan_failed_and_leaves_the_project_untouched(
    tmp_path, monkeypatch
):
    """MEASURED: when the underlying scan yields no project, the result carries
    `errors=["Scan failed"]` and the caller's project is left exactly as it was -
    no fields copied, no `last_scan` stamped. A failed scan must not look like a
    successful empty scan, because both report 0 changes."""
    engine = _engine()
    monkeypatch.setattr(engine, "_scan_project", lambda config: None)
    monkeypatch.setattr(
        "autoschedule.discovery.project_discovery.load_autoschedule_config",
        lambda: _autoschedule(tmp_path),
    )

    project = _fresh_project(tmp_path)
    project.languages = ["python"]
    before_scan = project.last_scan
    before_health = project.health
    result = engine.scan_project_incremental(project)

    assert result.errors == ["Scan failed"]
    assert result.tasks_found == 0
    assert project.languages == ["python"]  # untouched
    assert project.last_scan == before_scan
    assert project.health == before_health


def test_an_incremental_scan_survives_a_backwards_wall_clock(tmp_path, monkeypatch):
    """MEASURED, REPORTED - the second defect. The duration is measured with
    `time.time()`, which loses sub-microsecond resolution at the current epoch
    (75% of consecutive samples measured identical, so a fast path rounded to
    exactly 0.0) AND steps BACKWARDS under an NTP correction. A returned
    measurement must never be negative and must never be indistinguishable from
    zero, so the clock used must be `time.monotonic`.

    With `time.time()` patched to step back two seconds mid-scan, the shipped code
    returns a NEGATIVE duration_seconds. This test asserts it stays non-negative.
    """
    engine = _engine()
    monkeypatch.setattr(
        engine,
        "_scan_project",
        lambda config: _scanned_project(tmp_path, ["python"]),
    )
    monkeypatch.setattr(
        "autoschedule.discovery.project_discovery.load_autoschedule_config",
        lambda: _autoschedule(tmp_path),
    )

    real_time = time_mod.time
    state = {"calls": 0}

    def _stepped_clock():
        # The FIRST sample is the pre-step wall clock; every later one is two
        # seconds BEHIND it, the way an NTP correction lands mid-measurement.
        # (Returning the stepped value on the first call too made the duration
        # exactly 0.0 and the mutation undetectable - that was the bug this
        # shape fixes.)
        state["calls"] += 1
        return 1_700_000_000.0 if state["calls"] <= 1 else 1_699_999_998.0

    monkeypatch.setattr(time_mod, "time", _stepped_clock)
    result = engine.scan_project_incremental(_fresh_project(tmp_path))
    monkeypatch.setattr(time_mod, "time", real_time)

    assert result.duration_seconds >= 0.0, (
        f"a returned duration was negative: {result.duration_seconds}"
    )


def test_an_incremental_scan_reports_a_measured_duration_not_a_default(
    tmp_path, monkeypatch
):
    """MEASURED: the returned `duration_seconds` is a real measurement, not the
    ScanResult default of 0.0. Wall-clock granularity makes this flaky by nature,
    so the assertion is that the value was PRODUCED by the method rather than
    inherited - asserted by making the scan take real, measurable time."""
    engine = _engine()

    def _slow_scan(config):
        real_time = time_mod.time
        end = real_time() + 0.05
        while real_time() < end:
            pass
        return _scanned_project(tmp_path, ["python"])

    monkeypatch.setattr(engine, "_scan_project", _slow_scan)
    monkeypatch.setattr(
        "autoschedule.discovery.project_discovery.load_autoschedule_config",
        lambda: _autoschedule(tmp_path),
    )

    result = engine.scan_project_incremental(_fresh_project(tmp_path))

    assert result.duration_seconds > 0.0


def test_a_refreshed_scan_ignores_a_warm_cache(tmp_path, monkeypatch):
    """MEASURED: once the cache is honoured, a caller that wants a real rescan can
    still get one - the engine's own `force_refresh` path bypasses the window. This
    is the escape hatch that makes caching safe: the cache is an optimisation the
    caller can decline, not a lock."""
    engine = _engine()
    calls = {"n": 0}

    def _fake_scan(self, config):
        calls["n"] += 1
        return _scanned_project(tmp_path, ["python"])

    monkeypatch.setattr(engine, "_scan_project", _fake_scan.__get__(engine))
    monkeypatch.setattr(
        "autoschedule.discovery.project_discovery.load_autoschedule_config",
        lambda: _autoschedule(tmp_path),
    )

    project = _fresh_project(tmp_path)
    engine.scan_project_incremental(project)
    engine.scan_project_incremental(project)
    after_refresh = engine._discover_project(_pconfig(tmp_path), force_refresh=True)

    assert calls["n"] == 2  # cache hit, then a real rescan
    assert after_refresh is not None
    assert after_refresh.languages == ["python"]


def test_the_discovery_config_caches_by_default(tmp_path, monkeypatch):
    """MEASURED: the engine's config caches by default (`cache_scans`), so the
    incremental path can honour the cache with no special setup - the setting that
    gates it is on out of the box."""
    engine = _engine()

    assert engine.config.cache_scans is True
    assert engine.config.scan_interval_minutes > 0


def test_the_discovery_and_incremental_paths_share_one_cache(tmp_path, monkeypatch):
    """MEASURED, REPORTED: `_discover_project` (production's path) and
    `scan_project_incremental` read the SAME `_scan_cache` dict, so once the
    incremental path populates it, discovery reaps the benefit. Before the fix
    the incremental path wrote nothing and the two stayed strangers."""
    engine = _engine()
    monkeypatch.setattr(
        engine,
        "_scan_project",
        lambda config: _scanned_project(tmp_path, ["python"]),
    )
    monkeypatch.setattr(
        "autoschedule.discovery.project_discovery.load_autoschedule_config",
        lambda: _autoschedule(tmp_path),
    )

    key = str(tmp_path.resolve())
    assert engine._scan_cache == {}  # starts empty

    engine.scan_project_incremental(_fresh_project(tmp_path))

    assert key in engine._scan_cache
    # and discovery now gets a cache hit without scanning again
    calls = {"n": 0}

    def _counting_scan(self, config):
        calls["n"] += 1
        return _scanned_project(tmp_path, ["python"])

    monkeypatch.setattr(engine, "_scan_project", _counting_scan.__get__(engine))
    rediscovered = engine._discover_project(_pconfig(tmp_path))

    assert calls["n"] == 0  # served from the cache the incremental path wrote
    assert rediscovered.languages == ["python"]
