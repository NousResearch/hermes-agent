"""The project-discovery cache WINDOW, and the clock family it measures with.

`_discover_project` is the method production actually calls (via
`discover_projects()`), and it decides one behavioural question on a clock
difference: is the cached profile still inside `scan_interval_minutes`, or must a
full scan run? A stale profile served as fresh is not a logging nuisance — the
scheduler then plans a cycle against project metadata that already left the
window.

Until this change the difference came from `time.time()`, which has two failure
modes for a decision:

  1. resolution: float64 near the current epoch cannot represent sub-microsecond
     intervals, so consecutive samples measure identical;
  2. direction: `time.time()` steps BACKWARDS under an NTP correction, which
     makes the difference NEGATIVE — and a negative difference is always
     `< interval`, so a stale profile is served as fresh.

The sibling `scan_project_incremental` was already migrated to `time.monotonic()`
(last pass); this method still ran on the wall clock, so the same module carried
two clock families for the same decision. `time.monotonic()` has neither failure
mode.

The RED test drives both clock families from a fake that DIVERGES: the wall half
steps one hour BACKWARDS after the first scan while the monotonic half advances
one hour FORWARD. Under the wall clock that combination serves the stale profile;
under a monotonic measurement it forces the re-scan. Asserting the scan runs a
SECOND time is what separates them — a test that only stepped the wall clock
forward would pass on the buggy code too.

The fake's phase switch is on the call index, because that is what the source
reads: one `_discover_project` on a cache MISS consumes three monotonic samples
(start, duration end, cache stamp), and the SECOND call's window check is the
fourth. Recording the assumption is part of the contract; if a future change adds
a sample to the first scan, these tests fail loudly rather than silently
measuring a different interval.
"""

from __future__ import annotations

import ast
import datetime
import time as time_mod
from pathlib import Path

import autoschedule.discovery.project_discovery as discovery_mod
from autoschedule.config.schema import AutoScheduleConfig, ProjectConfig
from autoschedule.discovery.project_discovery import (
    ProjectDiscoveryConfig,
    ProjectDiscoveryEngine,
)
from autoschedule.models import Project

BASE_MONOTONIC = 1_000_000.0
BASE_WALL = 1_700_000_000.0
DEFAULT_WINDOW = ProjectDiscoveryConfig().scan_interval_minutes * 60

# one cache-MISS `_discover_project` consumes three monotonic samples:
#   start_time, the duration end, and the cache stamp
# the SECOND call's window check is the fourth sample.
SAMPLES_PER_MISS = 3


def _engine(**cfg) -> ProjectDiscoveryEngine:
    return ProjectDiscoveryEngine(ProjectDiscoveryConfig(**cfg))


def _pconfig(root: Path) -> ProjectConfig:
    return ProjectConfig(path=str(root))


def _autoschedule(root: Path) -> AutoScheduleConfig:
    return AutoScheduleConfig(
        enabled=True,
        mode="planning_only",
        projects=[_pconfig(root)],
    )


def _project(root: Path) -> Project:
    return Project.create("P", str(root))


def _fake_scan(root: Path):
    """A `_scan_project` replacement that counts its calls.

    Patched onto the INSTANCE, so it is invoked with just the config argument.
    """
    state = {"n": 0}

    def _scan(config):
        state["n"] += 1
        p = _project(root)
        p.languages = ["python"]
        return p

    return _scan, state


def _prepared(tmp_path, monkeypatch, **cfg):
    """An engine whose scan is stubbed and whose config resolves to tmp_path."""
    engine = _engine(**cfg)
    scan, state = _fake_scan(tmp_path)
    monkeypatch.setattr(engine, "_scan_project", scan)
    monkeypatch.setattr(
        "autoschedule.discovery.project_discovery.load_autoschedule_config",
        lambda: _autoschedule(tmp_path),
    )
    return engine, scan, state


def _patch_clocks(monkeypatch, *, later_monotonic: float, later_wall: float):
    """Patch BOTH clock families; the code reads whichever one it uses.

    `later_*` is what the samples AFTER the first cache-miss scan return, so the
    second call's window check sees `later_monotonic` (fixed code) or
    `later_wall` (buggy code) as its elapsed time.
    """
    state = {"n": 0}

    def _monotonic():
        state["n"] += 1
        return (
            BASE_MONOTONIC
            if state["n"] <= SAMPLES_PER_MISS
            else BASE_MONOTONIC + later_monotonic
        )

    def _wall():
        state["n"] += 1
        return BASE_WALL if state["n"] <= SAMPLES_PER_MISS else BASE_WALL + later_wall

    monkeypatch.setattr(time_mod, "monotonic", _monotonic)
    monkeypatch.setattr(time_mod, "time", _wall)


# --- the NTP-backwards case --------------------------------------------------------------------


def test_a_backwards_wall_clock_cannot_serve_a_stale_profile_as_fresh(
    tmp_path, monkeypatch
):
    """MEASURED, REPORTED — the defect. The wall half of the fake clock steps one
    hour BACKWARDS after the first scan while the monotonic half advances one hour
    FORWARD, so the two families disagree about elapsed time.

    On the shipped code the difference went negative and the STALE profile was
    served: the second call did not scan at all. The assertion is that the scan
    actually runs a SECOND time, which only a monotonic measurement can decide."""
    engine, _scan, state = _prepared(tmp_path, monkeypatch)
    _patch_clocks(monkeypatch, later_monotonic=3600.0, later_wall=-3600.0)

    engine._discover_project(_pconfig(tmp_path))
    engine._discover_project(_pconfig(tmp_path))

    assert state["n"] == 2, (
        f"the second discovery did not scan: the clock stepped backwards and the "
        f"stale profile was served as fresh (scans={state['n']})"
    )


def test_the_cache_still_serves_a_warm_entry(tmp_path, monkeypatch):
    """MEASURED: the OTHER half of the contract — inside the window the cache
    still works, so the fix does not turn every discovery into a full rescan.
    Both clock halves advance only five seconds, well inside the default window,
    and the very same cached object is returned."""
    engine, _scan, state = _prepared(tmp_path, monkeypatch)
    _patch_clocks(monkeypatch, later_monotonic=5.0, later_wall=5.0)

    first = engine._discover_project(_pconfig(tmp_path))
    second = engine._discover_project(_pconfig(tmp_path))

    assert state["n"] == 1  # the second call was served from the cache
    assert first is second


def test_a_warm_entry_outside_the_window_forces_a_rescan(tmp_path, monkeypatch):
    """MEASURED: an entry comfortably past the window is invalidated — the case
    that makes the window meaningful at all."""
    engine, _scan, state = _prepared(tmp_path, monkeypatch)
    _patch_clocks(monkeypatch, later_monotonic=3600.0, later_wall=3600.0)

    engine._discover_project(_pconfig(tmp_path))
    engine._discover_project(_pconfig(tmp_path))

    assert state["n"] == 2


def test_the_window_boundary_is_exactly_the_configured_interval(tmp_path, monkeypatch):
    """MEASURED: the comparison is STRICTLY `<` the window, so an entry exactly at
    the interval is expired and a fresh scan runs. The boundary is where an
    off-by-one would silently change how long a stale profile is served."""
    engine, _scan, state = _prepared(tmp_path, monkeypatch)
    _patch_clocks(
        monkeypatch, later_monotonic=DEFAULT_WINDOW, later_wall=DEFAULT_WINDOW
    )

    engine._discover_project(_pconfig(tmp_path))
    engine._discover_project(_pconfig(tmp_path))

    assert state["n"] == 2  # exactly at the window -> expired


def test_a_custom_scan_interval_moves_the_boundary(tmp_path, monkeypatch):
    """MEASURED: the window is the CONFIG value in seconds, so a 1-minute interval
    expires an entry 2 minutes old — the operator's setting, not a hardcoded
    constant."""
    engine, _scan, state = _prepared(tmp_path, monkeypatch, scan_interval_minutes=1)
    _patch_clocks(monkeypatch, later_monotonic=120.0, later_wall=120.0)

    engine._discover_project(_pconfig(tmp_path))
    engine._discover_project(_pconfig(tmp_path))

    assert state["n"] == 2  # 120s > 60s window -> rescan


# --- the stamp stays a stamp --------------------------------------------------------------------


def test_the_project_stamp_stays_a_wall_clock_instant(tmp_path, monkeypatch):
    """MEASURED, REPORTED — the OPPOSITE contract, pinned so a future sweep does
    not "normalise" it by mistake. `project.last_scan` is a STAMP: it is a
    datetime the job model carries and a consumer may display, so it must stay
    `datetime.now()`. Only the cache-window MEASUREMENT moved to monotonic; the
    cache's own stamp moved WITH it because both ends of one difference must come
    from the same clock family — that is the one exception, and it is deliberate.
    """
    engine, _scan, _state = _prepared(tmp_path, monkeypatch)

    project = engine._discover_project(_pconfig(tmp_path))

    assert isinstance(project.last_scan, datetime.datetime)
    key = str(tmp_path.resolve())
    cached_time, _cached_project = engine._scan_cache[key]
    assert isinstance(cached_time, float)


def test_the_engine_never_reads_the_wall_clock_for_the_window(monkeypatch):
    """MEASURED, REPORTED — the cheap structural guard. If someone reintroduces
    `time.time()` into the cache-window comparison, the behavioural test above
    catches it; this one says plainly that the module no longer reads the wall
    clock for a decision. Stamp sites are asserted SEPARATELY (the previous
    test), so this cannot drift into forbidding a legitimate stamp."""
    src = Path(discovery_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)

    offenders: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "time"
            and isinstance(func.value, ast.Attribute)
            and func.value.attr == "time"
        ):
            offenders.append(node.lineno)

    assert offenders == [], (
        f"_discover_project still reads time.time() at lines {offenders}; a "
        "cache-window measurement must come from time.monotonic()"
    )


def test_force_refresh_bypasses_the_window_entirely(tmp_path, monkeypatch):
    """MEASURED: `force_refresh=True` short-circuits before the window is
    evaluated at all, so a caller can always get a real scan regardless of what
    either clock says. The clock fix does not remove the escape hatch."""
    engine, _scan, state = _prepared(tmp_path, monkeypatch)

    engine._discover_project(_pconfig(tmp_path))
    engine._discover_project(_pconfig(tmp_path), force_refresh=True)

    assert state["n"] == 2


def test_a_disabled_cache_never_serves_a_cached_profile(tmp_path, monkeypatch):
    """MEASURED: with `cache_scans=False` nothing is stored and nothing is served,
    so every discovery is a full scan — the gate is honoured before the window,
    and the clock family is irrelevant here."""
    engine, _scan, state = _prepared(tmp_path, monkeypatch, cache_scans=False)

    engine._discover_project(_pconfig(tmp_path))
    engine._discover_project(_pconfig(tmp_path))

    assert state["n"] == 2
    assert engine._scan_cache == {}


def test_a_disabled_cache_ignores_a_seeded_entry_entirely(tmp_path, monkeypatch):
    """MEASURED, REPORTED — the contract a mutation proved unpinned. The
    `cache_scans` gate guards the READ as well as the store, so a configuration
    that disables caching must not serve an entry that is already present —
    whether it was written before the setting changed or seeded by a caller. A
    mutation that removed only the read gate left every other test green, because
    with `cache_scans=False` the store gate keeps the cache empty and the key is
    never present; seeding the entry is the only way to make the read gate
    observable, which is why this test seeds one deliberately."""
    engine, _scan, state = _prepared(tmp_path, monkeypatch, cache_scans=False)
    key = str(tmp_path.resolve())
    seeded = _project(tmp_path)
    seeded.languages = ["stale"]
    engine._scan_cache[key] = (BASE_MONOTONIC - 3600.0, seeded)  # an old entry

    result = engine._discover_project(_pconfig(tmp_path))

    assert state["n"] == 1, "a disabled cache served a seeded entry as fresh"
    assert result is not seeded
    assert result.languages == ["python"]  # the fresh scan, not the seed
