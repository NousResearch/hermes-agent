"""One ticker cycle shares the primary's route read and each route's profile-dir resolution (#138105).

The multiplex ticker asks for the primary's ``profile_routes`` once per served profile per cycle.
Each ask re-read the primary config and resolved both sides of every route's profile path, so a
cycle's cost grew with profiles x routes.
"""

import os
import threading
from unittest.mock import patch

import hermes_yaml as yaml
import pytest

from cron import scheduler_preflight as preflight
from hermes_cli import managed_scope
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

SATELLITES = ("sat-a", "sat-b", "sat-c")


@pytest.fixture
def root(tmp_path, monkeypatch):
    root = tmp_path / "root"
    for name in SATELLITES:
        (root / "profiles" / name / "cron").mkdir(parents=True)
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(tmp_path / "no-managed"))
    managed_scope.invalidate_managed_cache()
    routes = [{"name": f"{name}-{i}", "platform": "telegram", "chat_id": f"-100{n}{i}", "profile": name}
              for n, name in enumerate(SATELLITES) for i in range(2)]
    (root / "config.yaml").write_text(yaml.safe_dump({"gateway": {
        "multiplex_profiles": True, "profile_routes": routes}}), encoding="utf-8")
    yield root
    managed_scope.invalidate_managed_cache()


def _routes_for(home):
    token = set_hermes_home_override(str(home))
    try:
        return [r.name for r in preflight._primary_profile_routes_for_current_home()]
    finally:
        reset_hermes_home_override(token)


def _counting(monkeypatch):
    from hermes_cli import profiles

    reads, resolves = [], []
    real_routes, real_get_dir = preflight._primary_routes, profiles.get_profile_dir
    monkeypatch.setattr(preflight, "_primary_routes",
                        lambda home, **kw: reads.append(home) or real_routes(home, **kw))
    # Imported at call time by the lookup, so the module attribute is the seam.
    monkeypatch.setattr(profiles, "get_profile_dir", lambda name: resolves.append(name) or real_get_dir(name))
    return reads, resolves


def test_one_pass_reads_routes_once_and_resolves_each_route_profile_once(root, monkeypatch):
    reads, resolves = _counting(monkeypatch)
    with preflight.primary_routes_pass():
        got = {name: _routes_for(root / "profiles" / name) for name in SATELLITES}
    assert got == {name: [f"{name}-0", f"{name}-1"] for name in SATELLITES}
    assert len(reads) == 1
    assert sorted(resolves) == sorted(SATELLITES)


def test_outside_a_pass_every_lookup_reads_fresh(root, monkeypatch):
    reads, _ = _counting(monkeypatch)
    for name in SATELLITES:
        _routes_for(root / "profiles" / name)
    assert len(reads) == len(SATELLITES)


def test_next_pass_sees_a_config_edit(root, monkeypatch):
    sat = root / "profiles" / "sat-a"
    with preflight.primary_routes_pass():
        assert _routes_for(sat) == ["sat-a-0", "sat-a-1"]
    (root / "config.yaml").write_text(yaml.safe_dump({"gateway": {"profile_routes": [
        {"name": "only", "platform": "telegram", "chat_id": "-1009", "profile": "sat-a"}]}}), encoding="utf-8")
    with preflight.primary_routes_pass():
        assert _routes_for(sat) == ["only"]


@pytest.mark.platforms("posix")  # directory symlinks
def test_symlinked_profile_matches_as_profile_matches_home_does(root):
    """A route naming a symlinked alias matches the home it points at, inside and outside a pass."""
    from hermes_cli.profiles import profile_matches_home

    os.symlink(root / "profiles" / "sat-b", root / "profiles" / "alias")
    (root / "config.yaml").write_text(yaml.safe_dump({"gateway": {"profile_routes": [
        {"name": "via-alias", "platform": "telegram", "chat_id": "-1007", "profile": "alias"},
        {"name": "sat-c-route", "platform": "telegram", "chat_id": "-1008", "profile": "sat-c"}]}}),
        encoding="utf-8")
    sat_b = root / "profiles" / "sat-b"
    token = set_hermes_home_override(str(sat_b))
    try:
        assert profile_matches_home("alias")
    finally:
        reset_hermes_home_override(token)
    assert _routes_for(sat_b) == ["via-alias"]
    with preflight.primary_routes_pass():
        assert _routes_for(sat_b) == ["via-alias"]
        assert _routes_for(root / "profiles" / "sat-c") == ["sat-c-route"]


@pytest.mark.platforms("posix")  # directory symlinks
def test_root_behind_a_symlink_matches_inside_a_pass(root, tmp_path, monkeypatch):
    """A root reached through a symlink (``~/.hermes`` on another disk): the served home and the
    route's profile dir are both spelled through the link, so both sides must be resolved."""
    link = tmp_path / "link"
    os.symlink(root, link)
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: link)
    with preflight.primary_routes_pass():
        assert _routes_for(link / "profiles" / "sat-a") == ["sat-a-0", "sat-a-1"]


def test_racing_first_reads_keep_the_first_published_table(root, monkeypatch):
    import contextvars
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    started, release = Event(), Event()
    fixture_rows = preflight._primary_routes(root)
    early, late = list(fixture_rows), list(fixture_rows)

    def read(_home, **_kw):
        if not started.is_set():
            started.set()
            assert release.wait(10)
            return late
        return early

    monkeypatch.setattr(preflight, "_primary_routes", read)
    with preflight.primary_routes_pass(), ThreadPoolExecutor(max_workers=1) as pool:
        shared = preflight._ROUTE_PASS.get()
        worker = pool.submit(contextvars.copy_context().run, _routes_for, root / "profiles" / "sat-a")
        try:
            assert started.wait(10)
            _routes_for(root / "profiles" / "sat-b")
            assert shared.routes is early
        finally:
            release.set()
        worker.result(timeout=10)
        assert shared.routes is early


def test_transient_directory_failure_is_retried(root, monkeypatch):
    from hermes_cli import profiles

    original = profiles.get_profile_dir
    available = False

    def resolve(name):
        if name == "sat-a" and not available:
            raise OSError("temporary resolution failure")
        return original(name)

    monkeypatch.setattr(profiles, "get_profile_dir", resolve)
    sat = root / "profiles" / "sat-a"
    with preflight.primary_routes_pass():
        assert _routes_for(sat) == []
        available = True
        assert _routes_for(sat) == ["sat-a-0", "sat-a-1"]


@pytest.mark.parametrize("slow_fails", [False, True])
def test_racing_directory_resolutions_keep_published_result(root, monkeypatch, slow_fails):
    import contextvars
    from concurrent.futures import ThreadPoolExecutor

    sat = root / "profiles" / "sat-a"
    started, release = threading.Event(), threading.Event()
    original = preflight._resolved_profile_dir

    def resolve(name):
        if name == "sat-a" and not started.is_set():
            started.set()
            assert release.wait(10)
            return None if slow_fails else root / "other"
        return original(name)

    monkeypatch.setattr(preflight, "_resolved_profile_dir", resolve)
    with preflight.primary_routes_pass(), ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(contextvars.copy_context().run, _routes_for, sat)
        try:
            assert started.wait(10)
            assert _routes_for(sat) == ["sat-a-0", "sat-a-1"]
        finally:
            release.set()
        assert worker.result(timeout=10) == ["sat-a-0", "sat-a-1"]
        assert _routes_for(sat) == ["sat-a-0", "sat-a-1"]


def test_unreadable_managed_layer_is_not_shared_across_the_pass(root, tmp_path, monkeypatch):
    managed = tmp_path / "managed"
    managed.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    managed_scope.invalidate_managed_cache()
    (managed / "config.yaml").write_text("gateway: [unclosed\n", encoding="utf-8")
    sat = root / "profiles" / "sat-a"
    with preflight.primary_routes_pass():
        assert _routes_for(sat) == ["sat-a-0", "sat-a-1"]
        (managed / "config.yaml").write_text(yaml.safe_dump({"gateway": {"profile_routes": [
            {"name": "managed-a", "platform": "telegram", "chat_id": "-1007", "profile": "sat-a"}]}}),
            encoding="utf-8")
        assert _routes_for(sat) == ["managed-a"]


def test_managed_failure_during_the_read_is_not_shared(root, tmp_path, monkeypatch):
    # The managed file is healthy before and after, but the read that applies the overlay fails.
    from gateway import config_loader

    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text(yaml.safe_dump({"gateway": {"profile_routes": [
        {"name": "managed-a", "platform": "telegram", "chat_id": "-1007", "profile": "sat-a"}]}}),
        encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    managed_scope.invalidate_managed_cache()
    real_layers, real_load = config_loader.read_yaml_layers, managed_scope.load_managed_config
    state = {"inside": False, "failures": 1}

    def layers(home, **kw):
        state["inside"] = True
        try:
            return real_layers(home, **kw)
        finally:
            state["inside"] = False

    def load(*, strict=False):
        if state["inside"] and state["failures"]:
            state["failures"] -= 1
            if strict:
                raise OSError("managed config.yaml briefly unreadable")
            return {}
        return real_load(strict=strict)

    monkeypatch.setattr(config_loader, "read_yaml_layers", layers)
    monkeypatch.setattr(managed_scope, "load_managed_config", load)
    with preflight.primary_routes_pass():
        _routes_for(root / "profiles" / "sat-a")
        assert _routes_for(root / "profiles" / "sat-a") == ["managed-a"]


def test_failed_strict_read_adopts_a_table_published_meanwhile(root, monkeypatch):
    import contextvars
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    started, release = Event(), Event()
    published = list(preflight._primary_routes(root))

    def read(_home, *, strict_managed=False):
        if not strict_managed:
            return []  # the fail-open retry: a table without the managed layer
        if not started.is_set():
            started.set()
            assert release.wait(10)
            raise OSError("managed config.yaml briefly unreadable")
        return published

    monkeypatch.setattr(preflight, "_primary_routes", read)
    with preflight.primary_routes_pass(), ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(contextvars.copy_context().run, _routes_for, root / "profiles" / "sat-a")
        try:
            assert started.wait(10)
            assert _routes_for(root / "profiles" / "sat-b") == ["sat-b-0", "sat-b-1"]
        finally:
            release.set()
        assert worker.result(timeout=10) == ["sat-a-0", "sat-a-1"]


def test_failed_fallback_adopts_a_table_published_meanwhile(root, monkeypatch):
    import contextvars
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    started, release = Event(), Event()
    published = list(preflight._primary_routes(root))

    def read(_home, *, strict_managed=False):
        if not started.is_set():
            if strict_managed:
                raise OSError("managed config.yaml briefly unreadable")
            started.set()  # the fail-open retry, racing another lookup's publication
            assert release.wait(10)
            raise OSError("config.yaml briefly unreadable")
        return published

    monkeypatch.setattr(preflight, "_primary_routes", read)
    with preflight.primary_routes_pass(), ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(contextvars.copy_context().run, _routes_for, root / "profiles" / "sat-a")
        try:
            assert started.wait(10)
            assert _routes_for(root / "profiles" / "sat-b") == ["sat-b-0", "sat-b-1"]
        finally:
            release.set()
        assert worker.result(timeout=10) == ["sat-a-0", "sat-a-1"]


@pytest.mark.parametrize("text", ["- gateway\n", "[]\n", "false\n", "0\n"])
def test_non_mapping_managed_layer_is_not_shared_across_the_pass(root, tmp_path, monkeypatch, text):
    managed = tmp_path / "managed"
    managed.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    managed_scope.invalidate_managed_cache()
    (managed / "config.yaml").write_text(text, encoding="utf-8")
    assert managed_scope.load_managed_config() == {}
    with pytest.raises(ValueError):
        managed_scope.load_managed_config(strict=True)
    sat = root / "profiles" / "sat-a"
    with preflight.primary_routes_pass():
        assert _routes_for(sat) == ["sat-a-0", "sat-a-1"]
        (managed / "config.yaml").write_text(yaml.safe_dump({"gateway": {"profile_routes": [
            {"name": "managed-a", "platform": "telegram", "chat_id": "-1007", "profile": "sat-a"}]}}),
            encoding="utf-8")
        assert _routes_for(sat) == ["managed-a"]


def test_unreadable_managed_dir_is_not_shared_across_the_pass(root, tmp_path, monkeypatch):
    # Path.is_dir() answers False when the stat fails; that must not read as "no managed scope".
    from pathlib import Path

    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text(yaml.safe_dump({"gateway": {"profile_routes": [
        {"name": "managed-a", "platform": "telegram", "chat_id": "-1007", "profile": "sat-a"}]}}),
        encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    managed_scope.invalidate_managed_cache()
    broken = {"on": True}
    real_dir, real_stat = managed_scope.get_managed_dir, Path.stat

    def stat(self, *a, **kw):
        if broken["on"] and self == managed:
            raise PermissionError(13, "Permission denied", str(self))
        return real_stat(self, *a, **kw)

    monkeypatch.setattr(managed_scope, "get_managed_dir", lambda: None if broken["on"] else real_dir())
    monkeypatch.setattr(Path, "stat", stat)
    with pytest.raises(PermissionError):
        managed_scope.load_managed_config(strict=True)
    assert managed_scope.load_managed_config() == {}
    sat = root / "profiles" / "sat-a"
    with preflight.primary_routes_pass():
        assert _routes_for(sat) == ["sat-a-0", "sat-a-1"]
        broken["on"] = False
        assert _routes_for(sat) == ["managed-a"]


def test_readable_managed_layer_is_read_once_per_pass(root, tmp_path, monkeypatch):
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text(yaml.safe_dump({"gateway": {"profile_routes": [
        {"name": "managed-a", "platform": "telegram", "chat_id": "-1007", "profile": "sat-a"}]}}),
        encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    managed_scope.invalidate_managed_cache()
    reads, _ = _counting(monkeypatch)
    with preflight.primary_routes_pass():
        assert _routes_for(root / "profiles" / "sat-a") == ["managed-a"]
        assert _routes_for(root / "profiles" / "sat-b") == []
    assert len(reads) == 1


def test_primary_home_inside_a_pass_consults_nothing(root, monkeypatch):
    reads, _ = _counting(monkeypatch)
    with preflight.primary_routes_pass():
        assert _routes_for(root) == []
    assert reads == []


def test_multiplex_ticker_cycle_reads_primary_routes_once(root, monkeypatch):
    """The real multiplex loop wraps each cycle's satellite ticks in one pass."""
    from cron.scheduler_provider import InProcessCronScheduler
    from tests.waiting import wait_until

    reads, _ = _counting(monkeypatch)
    ticked: list[int] = []
    stop = threading.Event()

    def _tick(*_args, **_kwargs):
        ticked.append(1)
        if len(ticked) >= len(SATELLITES):
            stop.set()
        return 0

    homes = [(name, root / "profiles" / name) for name in SATELLITES]
    with patch("cron.scheduler.tick", side_effect=_tick), \
            patch("cron.jobs.record_ticker_heartbeat", lambda **kw: None):
        t = threading.Thread(target=InProcessCronScheduler().start, args=(stop,), kwargs={
            "interval": 3600, "profile_homes": homes, "default_profile": "default",
            "adapters": {"telegram": object()}}, daemon=True)
        t.start()
        wait_until(lambda: not t.is_alive(), timeout=15)
    assert len(ticked) == len(SATELLITES)
    assert len(reads) == 1, f"primary routes read {len(reads)}x for {len(SATELLITES)} satellites in one cycle"


def test_gateway_delivery_drain_reads_routes_fresh_per_satellite(root, monkeypatch):
    """The drain waits on sends between satellites, so it must not share one table across them:
    each satellite's delivery is authorized against routes read just before it."""
    from gateway import run
    from cron import scheduler as cron_scheduler

    reads, _ = _counting(monkeypatch)
    drained: list = []
    monkeypatch.setattr(cron_scheduler, "drain_delivery_queue", lambda adapters, loop: drained.append(adapters))
    monkeypatch.setattr(run, "_handoff_watch_scopes",
                        lambda runner: [(name, root / "profiles" / name) for name in SATELLITES])

    class _Runner:
        _profile_adapters = {name: {} for name in SATELLITES}
        _profile_bot_platforms: dict = {}

    run._drain_restart_safe_cron_deliveries({"telegram": object()}, None, _Runner())
    assert len(drained) == len(SATELLITES)
    assert all(isinstance(a, preflight.SharedRouteAdapters) for a in drained)
    assert len(reads) == len(SATELLITES)


def test_job_context_copied_inside_a_pass_reads_fresh_after_it(root, monkeypatch):
    """The scheduler dispatches each job under ``contextvars.copy_context()`` taken inside the
    ticker's pass. A job that resolves routes after the pass ended must see a config edit."""
    import contextvars

    reads, _ = _counting(monkeypatch)
    sat = root / "profiles" / "sat-a"
    with preflight.primary_routes_pass():
        assert _routes_for(sat) == ["sat-a-0", "sat-a-1"]
        job_ctx = contextvars.copy_context()
        assert job_ctx.run(_routes_for, sat) == ["sat-a-0", "sat-a-1"]  # during the pass: shared
    assert len(reads) == 1
    (root / "config.yaml").write_text(yaml.safe_dump({"gateway": {"profile_routes": [
        {"name": "edited", "platform": "telegram", "chat_id": "-1009", "profile": "sat-a"}]}}), encoding="utf-8")
    assert job_ctx.run(_routes_for, sat) == ["edited"]
    assert len(reads) == 2
