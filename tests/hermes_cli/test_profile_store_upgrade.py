"""Backend startup and `hermes update` upgrade every idle profile's state.db; a store a running gateway owns is untouched.

The store is a real v1.0.4 state.db (``tests/fixtures/state_db/v1_0_4.db``, written by that release's own code), one
release before ``sessions_change_journal``: the shape an idle profile keeps after an update until something writes it.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_constants import get_hermes_home
from persistence.conversation.sessions import SessionQuery, SessionWindow
from persistence.core.errors import DeclarativeDrift
from persistence_assembly import open_persistence_reader

V1_0_4 = Path(__file__).resolve().parents[1] / "fixtures" / "state_db" / "v1_0_4.db"
FIXTURE_TITLES = {"fixture-alpha": "Fixture alpha", "fixture-beta": "Fixture beta", "fixture-gamma": "Fixture gamma"}


@pytest.fixture(autouse=True)
def _locked_phase_budget(monkeypatch):
    """These tests are about which stores are upgraded, not the 3 s budget on the locked phase: a loaded host must
    not run it out. The budget's own tests live beside the verb."""
    monkeypatch.setattr("persistence.sqlite.admin._reconcile.BROWSE_RECONCILE_BUDGET_S", 120.0)


def _quiet_post_update_steps(monkeypatch) -> None:
    """Stub every post-update step but the store upgrade, so `_run_post_update_maintenance` runs only that."""
    from hermes_cli import update_cmd, update_cmd_maint as maint, update_windows_acl

    monkeypatch.setattr(update_windows_acl, "repair_windows_home_acl", lambda: None)
    for name in ("_verify_and_restore_state_dbs_post_update", "_invalidate_live_plugin_catalog_caches",
                 "_report_catalog_plugin_updates", "_print_bundled_skills_sync_report", "_sync_profiles_after_update",
                 "_print_post_update_notices_and_self_heals"):
        monkeypatch.setattr(maint, name, lambda *a, **kw: None)
    monkeypatch.setattr("hermes_cli.gitlock.fetch_full_commit_graph", lambda *a, **kw: False)
    monkeypatch.setattr("hermes_cli.model_catalog.seed_cache_from_checkout", lambda root: False)
    monkeypatch.setattr("hermes_cli.git_commit_graph.spawn_commit_graph_refresh", lambda root: None)
    monkeypatch.setattr("hermes_cli.default_plugins.install_and_record", lambda: None)
    monkeypatch.setattr(update_cmd, "_check_and_apply_config_migration", lambda **kw: None)
    monkeypatch.setattr(maint, "_print_verified_update_completion", lambda message: True)


def _run_post_update_maintenance() -> None:
    from hermes_cli import update_cmd_maint as maint

    maint._run_post_update_maintenance(assume_yes=True, gateway_mode=False, pre_update_snapshot_id=None,
                                       had_desktop_app_before_update=False, pre_update_version=None)


def _profile_with_v1_0_4_store(name: str) -> Path:
    """A profile created the way `hermes profile create` creates one, holding the v1.0.4 store."""
    from hermes_cli.profiles import create_profile

    home = create_profile(name, no_alias=True, no_skills=True)
    shutil.copyfile(V1_0_4, home / "state.db")
    return home / "state.db"


def _listed_titles(path: Path) -> dict[str, str]:
    """The read-only open the sidebar's drift check makes: refuses a lagging store, lists a current one."""
    with open_persistence_reader(path, check_drift=True) as reader:
        reader.ready()
        rows = [entry.as_list_row() for entry in reader.sessions.list_sessions(
            SessionQuery(), SessionWindow(limit=10), compact_rows=True)]
    return {row["id"]: row["title"] for row in rows}


def _files(path: Path) -> tuple[bytes, bytes]:
    """The main file plus the WAL's content: a reader's empty sidecars and its shared-memory index are not writes."""
    wal = path.with_name(path.name + "-wal")
    return path.read_bytes(), wal.read_bytes() if wal.exists() else b""


_OWNER = r'''
import sys, time
from pathlib import Path
from gateway.runtime_ownership import ProfileOwnership
owner = ProfileOwnership()
owner.reserve([Path(sys.argv[1])])
print("held", flush=True)
time.sleep(float(sys.argv[2]))
'''


def _running_gateway(home: Path):
    """Another process holding the profile's runtime lock the way a running gateway does."""
    proc = subprocess.Popen([sys.executable, "-c", _OWNER, str(home), "60"], env=os.environ, stdout=subprocess.PIPE,
                            text=True)
    assert proc.stdout.readline().strip() == "held"
    return proc


def _stop(proc) -> None:
    proc.terminate()
    proc.wait(timeout=10)


def test_a_v1_0_4_store_is_refused_by_the_drift_checking_reader():
    path = _profile_with_v1_0_4_store("scribe")
    with pytest.raises(DeclarativeDrift):
        _listed_titles(path)


def test_backend_startup_upgrades_an_idle_profile_store():
    from hermes_cli.web_server_lifecycle import _start_profile_store_upgrade

    path = _profile_with_v1_0_4_store("scribe")
    done = _start_profile_store_upgrade()
    assert done is not None and done.wait(60)
    assert _listed_titles(path) == FIXTURE_TITLES


def test_the_pass_runs_outside_the_starting_request_s_context(monkeypatch):
    """The gateway mounts its web app inside a request; the pass must not inherit that request's profile scope."""
    import contextvars

    from hermes_cli import profile_store_upgrade
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    scribe = _profile_with_v1_0_4_store("scribe").parent
    probe = contextvars.ContextVar("probe", default=None)
    seen = []
    monkeypatch.setattr(profile_store_upgrade, "upgrade_idle_profile_stores",
                        lambda: seen.append((probe.get(), get_hermes_home())))
    probe.set("request")
    token = set_hermes_home_override(str(scribe))  # what a ticketed request for `scribe` binds
    try:
        assert profile_store_upgrade.start_profile_store_upgrade().wait(30)
    finally:
        reset_hermes_home_override(token)
    assert seen == [(None, get_hermes_home())] and seen[0][1] != scribe


def test_the_gateway_backend_desktop_starts_upgrades_an_idle_profile_store(monkeypatch):
    """Desktop's backend is `hermes gateway ensure`, which mounts the web app through ``http_lifespan``."""
    from fastapi import FastAPI
    from starlette.testclient import TestClient

    from hermes_cli import web_server_lifecycle
    from hermes_cli.web_server_app import http_lifespan

    path = _profile_with_v1_0_4_store("scribe")
    started, real = [], web_server_lifecycle._start_profile_store_upgrade

    def recording():
        started.append(real())
        return started[-1]

    monkeypatch.setattr(web_server_lifecycle, "_start_profile_store_upgrade", recording)
    app = FastAPI(lifespan=http_lifespan)
    app.state.ui_surface = "webapp"
    with TestClient(app):
        assert len(started) == 1 and started[0].wait(60)
    assert _listed_titles(path) == FIXTURE_TITLES


def test_serve_and_dashboard_start_the_upgrade_once_the_server_is_ready(monkeypatch):
    """``_on_server_started`` is the hook `hermes serve` and `hermes dashboard` run right after the bind."""
    import asyncio
    from types import SimpleNamespace

    from hermes_cli import web_server

    started = []
    monkeypatch.setattr(web_server, "_start_profile_store_upgrade", lambda: started.append(True))
    for name in ("_best_effort", "_start_parent_death_watchdog", "_write_dashboard_ready_file",
                 "_write_machine_sentinel_line", "_maybe_open_browser"):
        monkeypatch.setattr(web_server, name, lambda *a, **kw: None)
    monkeypatch.setattr("hermes_cli.subcommands.dashboard.print_deprecation_notice", lambda **kw: None)
    monkeypatch.setattr(web_server.app.state, "bound_port", None, raising=False)
    monkeypatch.setattr(web_server.app.state, "serves_spa", None, raising=False)

    async def arm() -> None:
        web_server._on_server_started(SimpleNamespace(servers=[]), host="127.0.0.1", port=0, headless=True,
                                      isolated=False, open_browser=False, initial_profile="",
                                      start_mcp_discovery_after_bind=False)

    asyncio.run(arm())
    assert started == [True]


def test_a_store_this_process_serves_is_left_to_its_gateway():
    from gateway.runtime_ownership import process_ownership
    from hermes_cli.profile_store_upgrade import upgrade_idle_profile_stores

    path = _profile_with_v1_0_4_store("scribe")
    before = _files(path)
    process_ownership.reserve([path.parent])  # what a gateway serving this profile holds in its own process
    try:
        assert "scribe" not in upgrade_idle_profile_stores()
    finally:
        process_ownership.release(path.parent)
    assert _files(path) == before


def test_the_post_update_step_upgrades_an_idle_profile_store(monkeypatch, capsys):
    path = _profile_with_v1_0_4_store("scribe")
    _quiet_post_update_steps(monkeypatch)
    _run_post_update_maintenance()
    assert "Session store for profile 'scribe' upgraded" in capsys.readouterr().out
    assert _listed_titles(path) == FIXTURE_TITLES


def test_the_post_update_step_leaves_a_store_over_the_scan_ceiling_to_sessions_repair(monkeypatch, capsys):
    from hermes_cli import backup_integrity

    shutil.copyfile(V1_0_4, get_hermes_home() / "state.db")
    path = _profile_with_v1_0_4_store("scribe")
    broken = _profile_with_v1_0_4_store("broken")
    broken.write_bytes(b"not a database" * 100)
    monkeypatch.setattr(backup_integrity, "DEFAULT_INTEGRITY_CHECK_MAX_BYTES", 4096)
    _quiet_post_update_steps(monkeypatch)
    before = _files(path)

    _run_post_update_maintenance()
    out = capsys.readouterr().out
    assert "Session store for profile 'scribe' is too large to verify during the update" in out
    assert "`hermes -p scribe sessions repair`" in out
    assert "backend" not in out  # a gateway without the web app runs no startup pass: never promise one
    # A sticky active profile retargets a bare `hermes sessions repair`: the default store is named too.
    assert "`hermes -p default sessions repair`" in out
    assert "Session store for profile 'broken' was not upgraded" in out
    assert _files(path) == before
    with pytest.raises(DeclarativeDrift):
        _listed_titles(path)


def test_the_scan_ceiling_counts_committed_pages_still_in_the_wal():
    import sqlite3
    from contextlib import closing

    from hermes_cli.profile_store_upgrade import upgrade_idle_profile_stores

    path = _profile_with_v1_0_4_store("scribe")
    with closing(sqlite3.connect(path)) as writer:  # a writer that has not checkpointed yet
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("UPDATE sessions SET title = title || ' (renamed)'")
        writer.commit()
        assert path.with_name("state.db-wal").stat().st_size > 0
        reports = upgrade_idle_profile_stores(max_scan_bytes=path.stat().st_size)
    assert reports["scribe"] == {"upgraded": False, "error": None, "deferred": True}


@pytest.mark.platforms("linux", "macos")
def test_a_store_a_running_gateway_owns_is_left_byte_identical():
    from hermes_cli.profile_store_upgrade import upgrade_idle_profile_stores

    path = _profile_with_v1_0_4_store("scribe")
    before = _files(path)
    gateway = _running_gateway(path.parent)
    try:
        assert "scribe" not in upgrade_idle_profile_stores()
        assert _files(path) == before
    finally:
        _stop(gateway)


def test_a_maintenance_reservation_this_process_released_is_not_a_running_gateway():
    from gateway.runtime_ownership import exclusive_maintenance
    from hermes_cli.profile_store_upgrade import upgrade_idle_profile_stores

    path = _profile_with_v1_0_4_store("scribe")
    with exclusive_maintenance([path.parent]):  # as the post-update state.db guard does when it restores a store
        pass
    assert upgrade_idle_profile_stores()["scribe"] == {"upgraded": True, "error": None}
    assert _listed_titles(path) == FIXTURE_TITLES


def test_every_profile_is_upgraded_and_one_failure_is_a_warning_naming_it(caplog):
    from hermes_cli.profile_store_upgrade import upgrade_idle_profile_stores

    shutil.copyfile(V1_0_4, get_hermes_home() / "state.db")
    scribe = _profile_with_v1_0_4_store("scribe")
    broken = _profile_with_v1_0_4_store("broken")
    broken.write_bytes(b"not a database" * 100)
    with caplog.at_level(logging.INFO, logger="hermes_cli.profile_store_upgrade"):
        reports = upgrade_idle_profile_stores()
    assert reports["default"] == {"upgraded": True, "error": None}
    assert reports["scribe"] == {"upgraded": True, "error": None}
    assert reports["broken"]["upgraded"] is False and reports["broken"]["error"]
    assert _listed_titles(get_hermes_home() / "state.db") == FIXTURE_TITLES
    assert _listed_titles(scribe) == FIXTURE_TITLES
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("'broken'" in message for message in warnings)
    assert not any("'broken'" in r.getMessage() and "up to date" in r.getMessage() for r in caplog.records)
    # A second pass finds nothing to do.
    assert set(upgrade_idle_profile_stores()) == {"broken"}


@pytest.mark.platforms("linux", "macos")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads any directory")
def test_a_profile_folder_the_user_cannot_read_is_not_a_profile_to_hermes_and_is_left_alone():
    from hermes_cli.profile_store_upgrade import upgrade_idle_profile_stores
    from hermes_cli.profiles import list_profile_names

    path = _profile_with_v1_0_4_store("scribe")
    before = _files(path)
    path.parent.chmod(0)
    try:
        listed, reports = list_profile_names(), upgrade_idle_profile_stores()
    finally:
        path.parent.chmod(0o755)
    assert "scribe" not in listed and "scribe" not in reports
    assert _files(path) == before


def test_a_profile_a_plugin_runs_elsewhere_is_left_alone():
    from hermes_cli.profile_store_upgrade import upgrade_idle_profile_stores
    from hermes_cli.profiles_run_elsewhere import mark_profile_run_elsewhere

    path = _profile_with_v1_0_4_store("sandboxed")
    mark_profile_run_elsewhere("sandboxed", plugin="sandbox-plugin")  # its backend runs inside the plugin's sandbox
    before = _files(path)
    assert "sandboxed" not in upgrade_idle_profile_stores()
    assert _files(path) == before
    assert not (path.parent / "gateway.lock").exists()


def test_a_profile_being_deleted_is_left_alone():
    from hermes_cli.profile_store_upgrade import upgrade_idle_profile_stores
    from hermes_constants import mark_named_profile_deleted

    path = _profile_with_v1_0_4_store("scribe")
    mark_named_profile_deleted(path.parent, incomplete=True)  # what `hermes profile delete` writes before removing
    before = _files(path)
    assert "scribe" not in upgrade_idle_profile_stores()
    assert _files(path) == before


@pytest.mark.platforms("linux", "macos")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root lists any directory")
def test_an_unlistable_profiles_folder_is_a_warning_and_the_default_store_is_still_upgraded(caplog):
    from hermes_cli.profile_store_upgrade import upgrade_idle_profile_stores

    shutil.copyfile(V1_0_4, get_hermes_home() / "state.db")
    path = _profile_with_v1_0_4_store("scribe")
    path.parent.parent.chmod(0o311)  # traversable, not listable
    try:
        with caplog.at_level(logging.WARNING, logger="hermes_cli.profile_store_upgrade"):
            reports = upgrade_idle_profile_stores()
    finally:
        path.parent.parent.chmod(0o755)
    assert reports == {"default": {"upgraded": True, "error": None}}
    assert any("could not list named profiles" in r.getMessage() for r in caplog.records)


@pytest.mark.platforms("linux", "macos")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root lists any directory")
def test_a_named_profile_backend_denied_the_profiles_folder_upgrades_its_own_store(monkeypatch):
    from hermes_cli.profile_store_upgrade import upgrade_idle_profile_stores

    path = _profile_with_v1_0_4_store("scribe")
    monkeypatch.setenv("HERMES_HOME", str(path.parent))
    path.parent.parent.chmod(0o311)
    try:
        reports = upgrade_idle_profile_stores()
    finally:
        path.parent.parent.chmod(0o755)
    assert reports["scribe"] == {"upgraded": True, "error": None}
    assert _listed_titles(path) == FIXTURE_TITLES


def test_profiles_without_a_store_or_with_an_empty_one_are_skipped():
    from hermes_cli.profile_store_upgrade import upgrade_idle_profile_stores
    from hermes_cli.profiles import create_profile

    create_profile("fresh", no_alias=True, no_skills=True)
    empty = create_profile("empty", no_alias=True, no_skills=True) / "state.db"
    empty.touch()
    assert upgrade_idle_profile_stores() == {}
    assert empty.stat().st_size == 0
