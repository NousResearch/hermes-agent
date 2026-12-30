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
    monkeypatch.setattr(sc, "_profile_skill_commands_by_key", {})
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


def test_discover_commands_without_on_refresh_rebuilds_stale_synchronously(catalog_env):
    """Callers without ``on_refresh`` (e.g. ``gateway.session_discovery.discover_commands``) must
    rebuild stale entries synchronously instead of serving an unnotified stale palette."""
    import asyncio
    from types import SimpleNamespace
    from gateway.session_discovery import discover_commands

    home, skills_dir, events = catalog_env
    _write_skill(skills_dir, "initial")
    authority = SimpleNamespace(profile_id=str(home))
    actor = SimpleNamespace(profile_id=str(home), capabilities=["session:read"])

    first = asyncio.run(discover_commands(authority, actor, {}))
    assert "/initial" in first["skills"] and "/added" not in first["canon"]

    _write_skill(skills_dir, "added-skill")
    (home / "config.yaml").write_text(
        "quick_commands:\n  added:\n    type: alias\n    target: help\n", encoding="utf-8"
    )
    refreshed = asyncio.run(discover_commands(authority, actor, {}))
    assert "/added" in refreshed["canon"]
    assert "/added-skill" in refreshed["skills"]
    assert events == []


def test_degraded_refresh_publishes_healthy_sections_retries_quietly_and_recovers(catalog_env):
    """A failing loader on a warm cache must publish newly discovered healthy skills + failure
    diagnostics, retry degraded entries without duplicate ``skills.changed`` events, and recover."""
    home, skills_dir, events = catalog_env
    _write_skill(skills_dir, "alpha")

    first = server.handle_request({"id": "1", "method": "commands.catalog", "params": {}})["result"]
    assert "/alpha" in first["skills"] and first["warning"] == ""

    # Deep copy check: mutating nested lists on returned command metadata must not poison the cache.
    cmd_with_subs = next(k for k, v in first["commands"].items() if isinstance(v.get("desktop_subcommands"), list))
    first["commands"][cmd_with_subs]["desktop_subcommands"].append("caller-edit")
    clean = server.handle_request({"id": "2", "method": "commands.catalog", "params": {}})["result"]
    assert "caller-edit" not in clean["commands"][cmd_with_subs]["desktop_subcommands"]

    # Break quick_commands and install a healthy new skill while the cache is warm.
    (home / "config.yaml").write_text("quick_commands:\n  typo:\n    type: [alias]\n", encoding="utf-8")
    _write_skill(skills_dir, "after-typo")
    cd.note_skills_changed()

    server.handle_request({"id": "3", "method": "commands.catalog", "params": {}})
    _drain_catalog_refreshes()
    assert events == [("skills.changed", {})]

    degraded = server.handle_request({"id": "4", "method": "commands.catalog", "params": {}})["result"]
    assert "quick_commands discovery unavailable" in degraded["warning"]
    assert "/after-typo" in degraded["skills"]
    _drain_catalog_refreshes()
    # Retry while still identically degraded must NOT emit a duplicate skills.changed broadcast.
    assert events == [("skills.changed", {})]

    # Fix quick_commands: next refetch triggers recovery and broadcasts skills.changed once.
    (home / "config.yaml").write_text("display: {}\n", encoding="utf-8")
    server.handle_request({"id": "5", "method": "commands.catalog", "params": {}})
    _drain_catalog_refreshes()
    assert len(events) == 2

    recovered = server.handle_request({"id": "6", "method": "commands.catalog", "params": {}})["result"]
    assert recovered["warning"] == ""
    assert "/after-typo" in recovered["skills"]


def test_watch_event_during_unchanged_rescan_reaches_clients(catalog_env, monkeypatch):
    """A watcher-driven refetch that joins a scan which already read the old disk state must still
    get a follow-up rescan + ``skills.changed`` once that scan retires equal to the cached palette."""
    _, skills_dir, events = catalog_env
    _write_skill(skills_dir, "first")
    request = {"id": "1", "method": "commands.catalog", "params": {}}
    assert "/first" in server.handle_request(request)["result"]["skills"]
    scanned, release = threading.Event(), threading.Event()
    build = cd._build_command_catalog

    def gated(*args):
        result = build(*args)
        if not release.is_set():
            scanned.set()
            assert release.wait(timeout=5)
        return result

    monkeypatch.setattr(cd, "_build_command_catalog", gated)
    cd.note_skills_changed()
    server.handle_request(request)
    try:
        assert scanned.wait(timeout=5)
        _write_skill(skills_dir, "second")
        cd.note_skills_changed()
        assert "/second" not in server.handle_request(request)["result"]["skills"]  # joined the old flight
    finally:
        release.set()
    wait_until(lambda: bool(events), what="follow-up refresh after overlapping watcher event")
    _drain_catalog_refreshes()
    assert events == [("skills.changed", {})]
    assert "/second" in server.handle_request(request)["result"]["skills"]


def test_discover_commands_without_on_refresh_sees_disk_only_install_within_floor(catalog_env):
    """Synchronous discovery has no refresh callback: a skill installed on disk (no config write, no
    watcher tick, nothing republishing a signature) must show on the very next call."""
    import asyncio
    from types import SimpleNamespace
    from gateway.session_discovery import discover_commands

    home, skills_dir, _events = catalog_env
    _write_skill(skills_dir, "initial")
    authority = SimpleNamespace(profile_id=str(home))
    actor = SimpleNamespace(profile_id=str(home), capabilities=["session:read"])
    assert "/initial" in asyncio.run(discover_commands(authority, actor, {}))["skills"]
    _write_skill(skills_dir, "disk-only")
    assert "/disk-only" in asyncio.run(discover_commands(authority, actor, {}))["skills"]


def test_older_background_refresh_does_not_overwrite_newer_plugin_catalog(catalog_env, monkeypatch):
    """A background rebuild that read plugin commands before a reload must not replace the catalog
    a later request already built with the reloaded commands."""
    from hermes_cli import plugins

    _, skills_dir, _events = catalog_env
    _write_skill(skills_dir, "alpha")
    clock = [100.0]
    monkeypatch.setattr(cd.time, "monotonic", lambda: clock[0])
    request = {"id": "1", "method": "commands.catalog", "params": {}}
    assert "live-plugin-cmd" not in server.handle_request(request)["result"]["plugin_commands"]

    mgr = plugins.get_plugin_manager()
    scanned, release = threading.Event(), threading.Event()
    build = cd._build_command_catalog
    calls = []

    def gated(*args):
        calls.append(1)
        result = build(*args)
        if len(calls) == 1:  # the stale background flight: a plugin reload lands mid-scan
            mgr._plugin_commands["live-plugin-cmd"] = {"description": "Live plugin command", "handler": lambda _a: ""}
            scanned.set()
            assert release.wait(timeout=5)
        return result

    monkeypatch.setattr(cd, "_build_command_catalog", gated)
    clock[0] = 200.0
    try:
        server.handle_request(request)  # stale: serve cached, start the gated flight
        assert scanned.wait(timeout=5)
        fresh = server.handle_request(request)["result"]  # plugin tag moved: synchronous rebuild
        assert "live-plugin-cmd" in fresh["plugin_commands"]
        release.set()
        _drain_catalog_refreshes()
        assert "live-plugin-cmd" in server.handle_request(request)["result"]["plugin_commands"]
    finally:
        release.set()
        _drain_catalog_refreshes()
        mgr._plugin_commands.pop("live-plugin-cmd", None)


def test_standalone_catalog_serves_the_suggestions_verbs_the_shared_gateway_hides(catalog_env):
    """A standalone backend (``dashboard.sessions: legacy``) runs /suggestions accept, dismiss,
    catalog and clear itself, so its catalog must not carry the shared gateway's bare-only Desktop
    scope. The shared builder keeps it, and the rewrite touches only the returned copy."""
    served = server.handle_request({"id": "1", "method": "commands.catalog", "params": {}})["result"]
    for key in ("/suggestions", "/suggest"):
        assert "desktop_bare_only" not in served["commands"][key], key
        assert served["commands"][key]["argument_mode"] == "options", key

    shared = cd.command_catalog()
    for key in ("/suggestions", "/suggest"):
        assert shared["commands"][key]["desktop_bare_only"] is True, key
        assert shared["commands"][key]["argument_mode"] is None, key
    # The standalone rewrite edited the copy, never the cached payload.
    assert cd.command_catalog()["commands"]["/suggestions"]["desktop_bare_only"] is True
