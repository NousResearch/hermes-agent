"""Stale-while-revalidate caching and change-watcher refresh for ``commands.catalog`` (#166416)."""

from __future__ import annotations

from pathlib import Path
import threading

import pytest

import agent.skill_commands as sc
import tools.skills_tool as st
from tests.waiting import wait_until
from tui_gateway import command_discovery as cd
from tui_gateway import server


def _write_skill(skills_dir: Path, name: str) -> None:
    d = skills_dir / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Skill {name}.\n---\n# {name}\n",
        encoding="utf-8",
    )


def _clear_catalog_cache() -> None:
    clear = getattr(cd, "clear_command_catalog_cache", None)
    if clear is not None:
        clear()


def _drain_catalog_refreshes() -> None:
    inflight = getattr(cd, "_CATALOG_INFLIGHT", None)
    if inflight is not None:
        wait_until(lambda: not inflight, what="background catalog refreshes drained")


@pytest.fixture()
def catalog_env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    skills_dir = home / "skills"
    skills_dir.mkdir(parents=True)
    (home / "config.yaml").write_text("display: {}\n", encoding="utf-8")

    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(server, "_hermes_home", str(home))
    monkeypatch.setattr(server, "_served_profile_homes", set())
    monkeypatch.setattr(server, "_cfg_cache", None)
    monkeypatch.setattr(st, "SKILLS_DIR", skills_dir)
    monkeypatch.setattr(sc, "_skill_commands_by_key", {})
    monkeypatch.setattr(sc, "_skill_commands_sig_by_key", {})
    monkeypatch.setattr(sc, "_scope_recency", {})
    st.clear_skills_cache()
    _clear_catalog_cache()

    events: list[tuple[str, dict | None]] = []
    monkeypatch.setattr(
        server, "_broadcast_global_event", lambda ev, payload=None: events.append((ev, payload))
    )
    yield home, skills_dir, events
    _drain_catalog_refreshes()
    _clear_catalog_cache()


def test_stale_catalog_returns_immediately_and_broadcasts_after_background_rescan(catalog_env, monkeypatch):
    """A previously-seen scope serves its cached palette immediately while rescanning off-request,
    then broadcasts ``skills.changed`` so connected clients refetch the fresh palette."""
    _home, skills_dir, events = catalog_env
    _write_skill(skills_dir, "alpha")

    clock = [100.0]
    if hasattr(cd, "time"):
        monkeypatch.setattr(cd.time, "monotonic", lambda: clock[0])

    first = server.handle_request({"id": "1", "method": "commands.catalog", "params": {}})["result"]
    assert "/alpha" in first["skills"] and "/beta" not in first["skills"]

    _write_skill(skills_dir, "beta")
    clock[0] = 200.0  # past _CATALOG_REVALIDATE_FLOOR_S

    rescan_started = threading.Event()
    release_rescan = threading.Event()
    real_scan = sc.scan_skill_commands

    def gated_scan():
        rescan_started.set()
        assert release_rescan.wait(timeout=2.0), "commands.catalog blocked inline on rescan instead of serving stale"
        return real_scan()

    monkeypatch.setattr(sc, "scan_skill_commands", gated_scan)

    # Must return immediately with the cached palette WITHOUT waiting on gated_scan.
    stale = server.handle_request({"id": "2", "method": "commands.catalog", "params": {}})["result"]
    assert "/alpha" in stale["skills"] and "/beta" not in stale["skills"]
    assert rescan_started.wait(timeout=5.0), "stale-while-revalidate did not schedule background rescan"
    assert events == []

    release_rescan.set()
    wait_until(lambda: ("skills.changed", {}) in events, what="skills.changed broadcast after rescan")
    _drain_catalog_refreshes()

    # Client refetches after skills.changed and gets the fresh palette from cache.
    fresh = server.handle_request({"id": "3", "method": "commands.catalog", "params": {}})["result"]
    assert {"/alpha", "/beta"} <= set(fresh["skills"])


def test_unchanged_background_rescan_does_not_broadcast_skills_changed(catalog_env, monkeypatch):
    """Background revalidation that yields the same palette must not fire spurious ``skills.changed`` events."""
    _home, skills_dir, events = catalog_env
    _write_skill(skills_dir, "steady")

    clock = [100.0]
    if hasattr(cd, "time"):
        monkeypatch.setattr(cd.time, "monotonic", lambda: clock[0])

    first = server.handle_request({"id": "1", "method": "commands.catalog", "params": {}})["result"]
    assert "/steady" in first["skills"]

    rebuilt = threading.Event()
    real_catalog_skills = cd._catalog_skills

    def tracked_catalog_skills(*args, **kwargs):
        try:
            return real_catalog_skills(*args, **kwargs)
        finally:
            rebuilt.set()

    monkeypatch.setattr(cd, "_catalog_skills", tracked_catalog_skills)
    clock[0] = 200.0

    second = server.handle_request({"id": "2", "method": "commands.catalog", "params": {}})["result"]
    assert "/steady" in second["skills"]
    assert rebuilt.wait(timeout=5.0), "expected background revalidation to run"
    _drain_catalog_refreshes()
    assert events == []


def test_change_watcher_and_explicit_reload_deliver_fresh_palette(catalog_env, monkeypatch):
    """A ``change_watcher`` ``skills.changed`` tick invalidates the freshness floor so client refetch
    rescans in the background and pushes the updated palette; explicit ``skills.reload`` and in-memory
    plugin reload bypass stale-while-revalidate immediately."""
    from hermes_cli import plugins

    _home, skills_dir, events = catalog_env
    _write_skill(skills_dir, "alpha")

    monkeypatch.setattr(server, "_change_sigs", {})
    monkeypatch.setattr(server, "_change_checked_at", {})
    monkeypatch.setattr(server, "_change_broadcast_at", {})
    monkeypatch.setattr(server, "_CHANGE_WATCHES", {"skills.changed": server._CHANGE_WATCHES["skills.changed"]})
    server._reset_change_notice_state()

    first = server.handle_request({"id": "1", "method": "commands.catalog", "params": {}})["result"]
    assert "/alpha" in first["skills"]
    server._broadcast_watched_changes(now=0.0)
    assert events == []

    # Disk install detected by change_watcher even within the freshness floor.
    _write_skill(skills_dir, "watcher-added")
    server._broadcast_watched_changes(now=10.0)
    assert events == [("skills.changed", {})]

    # Client refetches immediately: serves cached quickly, background refresh picks up /watcher-added and notifies.
    server.handle_request({"id": "2", "method": "commands.catalog", "params": {}})
    wait_until(lambda: len(events) >= 2, what="refetch rescan notified clients")
    _drain_catalog_refreshes()
    after_watcher = server.handle_request({"id": "3", "method": "commands.catalog", "params": {}})["result"]
    assert "/watcher-added" in after_watcher["skills"]

    # Explicit skills.reload bypasses stale-while-revalidate immediately.
    _write_skill(skills_dir, "reloaded-now")
    reload_resp = server.handle_request({"id": "4", "method": "skills.reload", "params": {}})
    assert "error" not in reload_resp
    after_reload = server.handle_request({"id": "5", "method": "commands.catalog", "params": {}})["result"]
    assert "/reloaded-now" in after_reload["skills"]

    # In-memory plugin reload (discover_plugins(force=True)) bypasses stale-while-revalidate immediately.
    mgr = plugins.get_plugin_manager()
    mgr._plugin_commands["live-plugin-cmd"] = {"description": "Live plugin command", "handler": lambda _a: ""}
    try:
        after_plugin = server.handle_request({"id": "6", "method": "commands.catalog", "params": {}})["result"]
        assert "live-plugin-cmd" in after_plugin["plugin_commands"]
    finally:
        mgr._plugin_commands.pop("live-plugin-cmd", None)
