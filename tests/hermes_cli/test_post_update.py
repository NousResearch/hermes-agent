"""post_update step registry: scopes, isolation, and the migrate contract.

These assert behavior contracts, not snapshots: the registries' scopes must
match what boot_bootstrap gates them with, a failing step must not stop the
rest, and step_migrate_config must restore its backups when a migration
fails or does not advance the version.
"""
import os
from pathlib import Path

import pytest

from hermes_cli import post_update
from hermes_cli.post_update import (
    HOME_STEPS,
    MACHINE_STEPS,
    run_steps,
    step_migrate_config,
    step_state_db_guard,
)


# ── registry invariants ──────────────────────────────────────────────


def test_registries_are_disjoint_and_named():
    home_names = {name for name, _ in HOME_STEPS}
    machine_names = {name for name, _ in MACHINE_STEPS}
    assert home_names, "home registry must not be empty"
    assert not (home_names & machine_names)
    for name, func in (*HOME_STEPS, *MACHINE_STEPS):
        assert callable(func), name


def test_home_steps_cover_the_boot_contract():
    # boot_bootstrap gates these with the per-home record; the three
    # user-state concerns (config, skills, state.db) must all be present.
    names = {name for name, _ in HOME_STEPS}
    assert {"migrate_config", "sync_skills", "state_db_guard"} <= names


# ── run_steps isolation ──────────────────────────────────────────────


def test_run_steps_isolates_failures():
    order = []

    def ok():
        order.append("ok")
        return {"ok": True}

    def boom():
        order.append("boom")
        raise RuntimeError("nope")

    results = run_steps((("first", boom), ("second", ok)))
    assert order == ["boom", "ok"]  # failure did not stop the run
    assert results["first"]["ok"] is False
    assert "nope" in results["first"]["error"]
    assert results["second"] == {"ok": True}


# ── step_migrate_config ──────────────────────────────────────────────


def test_migrate_config_noop_when_current(monkeypatch):
    import hermes_cli.config as cfg

    monkeypatch.setattr(cfg, "check_config_version", lambda: (34, 34))
    result = step_migrate_config()
    assert result == {"ok": True, "skipped": "up-to-date"}


def test_migrate_config_retries_on_unreadable_config_without_restoring_backup(tmp_path, monkeypatch):
    """A transient FailedConfigRead leaves the file untouched and reports failed_step so boot retries."""
    import hermes_cli.config as cfg
    from hermes_cli.config_read_errors import FailedConfigRead

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    config_path = tmp_path / "config.yaml"
    original = "_config_version: 40\ncustom_setting: preserved\n"
    config_path.write_text(original, encoding="utf-8")
    monkeypatch.setattr(cfg, "read_raw_config", lambda: FailedConfigRead(error=OSError("EIO")))

    outcome = step_migrate_config()
    assert outcome["ok"] is False
    assert outcome["failed_step"] > 40
    assert "could not be read" in outcome["failed_warning"]
    assert config_path.read_text(encoding="utf-8") == original


def test_migrate_config_restores_env_and_raises_when_commit_write_fails(tmp_path, monkeypatch):
    """If the single commit write raises (e.g. ENOSPC), boot restores .env (undoing v49) and re-raises."""
    import hermes_cli.config as cfg

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("_config_version: 30\n", encoding="utf-8")
    env_path = tmp_path / ".env"
    env_path.write_text("TERMINAL_VERCEL_RUNTIME=node24\n", encoding="utf-8")

    def disk_full(_config):
        raise OSError("No space left on device")

    monkeypatch.setattr(cfg, "_persist_migration", disk_full)
    with pytest.raises(OSError, match="No space left on device"):
        step_migrate_config()
    assert env_path.read_text(encoding="utf-8") == "TERMINAL_VERCEL_RUNTIME=node24\n"


def test_migrate_config_restores_backup_when_version_does_not_advance(
    tmp_path, monkeypatch
):
    import hermes_cli.config as cfg
    import hermes_cli.config_migrations as mig

    config_path = tmp_path / "config.yaml"
    config_path.write_text("_config_version: 20\n", encoding="utf-8")
    env_path = tmp_path / ".env"

    floor = getattr(mig, "SUPPORT_FLOOR_VERSION", 12)
    versions = iter([(max(20, floor), 34), (max(20, floor), 34)])
    monkeypatch.setattr(cfg, "check_config_version", lambda: next(versions))
    monkeypatch.setattr(cfg, "get_config_path", lambda: config_path)
    monkeypatch.setattr(cfg, "get_env_path", lambda: env_path)

    def fake_migrate(**kw):
        # Corrupt the file; the version check will then report no advance.
        config_path.write_text("_config_version: 20\nbroken: true\n", encoding="utf-8")

    monkeypatch.setattr(cfg, "migrate_config", lambda **kw: fake_migrate(**kw))

    with pytest.raises(RuntimeError, match="did not advance"):
        step_migrate_config()

    # Original content restored from the backup.
    assert config_path.read_text(encoding="utf-8") == "_config_version: 20\n"
    backups = list(tmp_path.glob("config.yaml.bak-*"))
    assert backups, "backup file must exist"


def _migrated_home(tmp_path, monkeypatch, env_text):
    import hermes_yaml as yaml

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text(yaml.safe_dump({"_config_version": 20}), encoding="utf-8")
    (home / ".env").write_text(env_text, encoding="utf-8")
    return home


def test_successful_migration_keeps_no_copy_of_an_untouched_env(tmp_path, monkeypatch):
    """A schema bump that never edits .env leaves no second copy of it behind; the config.yaml it
    rewrote keeps its pre-migration copy."""
    from hermes_cli.config import DEFAULT_CONFIG

    home = _migrated_home(tmp_path, monkeypatch, "PROVIDER_API_KEY=tok-TEST\n")

    assert step_migrate_config() == {"ok": True, "migrated": f"20->{DEFAULT_CONFIG['_config_version']}"}

    assert (home / ".env").read_text(encoding="utf-8") == "PROVIDER_API_KEY=tok-TEST\n"
    assert not list(home.glob(".env.bak-*"))
    (config_copy,) = home.glob("config.yaml.bak-*")
    assert "_config_version: 20" in config_copy.read_text(encoding="utf-8")


def test_successful_migration_keeps_the_copy_of_an_env_it_rewrote(tmp_path, monkeypatch):
    """The pre-migration .env stays recoverable when the migration changed the live file."""
    import hermes_cli.config as cfg

    home = _migrated_home(tmp_path, monkeypatch, "PROVIDER_API_KEY=tok-TEST\n")
    real_migrate = cfg.migrate_config

    def migrate_and_edit_env(**kwargs):
        results = real_migrate(**kwargs)
        (home / ".env").write_text("PROVIDER_API_KEY=tok-TEST\nMOVED_BY_MIGRATION=1\n", encoding="utf-8")
        return results

    monkeypatch.setattr(cfg, "migrate_config", migrate_and_edit_env)

    assert step_migrate_config()["ok"] is True

    (env_copy,) = home.glob(".env.bak-*")
    assert env_copy.read_text(encoding="utf-8") == "PROVIDER_API_KEY=tok-TEST\n"


def test_boot_keeps_the_steps_before_a_failing_one_and_retries_it_each_start(
    tmp_path, monkeypatch, capsys
):
    """A step that raises is partial progress at boot, not a failure to undo: the steps before it
    stay (no backup restore), the stamp stops at the last good one, the failing step is retried on
    every start of the same revision, and ``hermes doctor`` says why the version is behind."""
    import json

    import hermes_yaml as yaml
    from hermes_cli import boot_bootstrap
    from hermes_cli.config import DEFAULT_CONFIG
    from hermes_cli.doctor_config import _drift_config_version
    from hermes_cli.doctor_report import Finding

    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "payload"
    root.mkdir()
    (root / "install-stamp.json").write_text(json.dumps({"commit": "abcdef012345", "payload": "full"}))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_INSTALL_ROOT", str(root))
    monkeypatch.setattr(post_update, "BOOT_HOME_STEPS", (("migrate_config", step_migrate_config),))
    config_path = home / "config.yaml"
    config_path.write_text(yaml.safe_dump({
        "_config_version": 16, "compression": {"summary_model": "m"}, "plugins": {"disabled": [["x"]]},
    }), encoding="utf-8")

    def boot():
        return boot_bootstrap.run_boot_bootstrap(root)["home"]

    first = boot()["migrate_config"]
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert first["ok"] is False and first["failed_step"] == 21
    assert raw["_config_version"] == 20
    assert raw["auxiliary"]["compression"]["model"] == "m", "v17 must not be restored away"

    assert boot()["migrate_config"]["failed_step"] == 21, "same revision: retried on the next start"
    assert len(list(home.glob("config.yaml.bak-*"))) == 1, "a retry that changed nothing keeps no backup"
    _drift_config_version(Finding(), False, config_path)
    assert "unhashable type" in capsys.readouterr().out, "plain doctor says why the step failed"

    raw["plugins"]["disabled"] = []
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert boot()["migrate_config"] == {"ok": True, "migrated": f"20->{DEFAULT_CONFIG['_config_version']}"}
    assert yaml.safe_load(config_path.read_text(encoding="utf-8"))["_config_version"] == DEFAULT_CONFIG["_config_version"]
    assert boot() == "skipped"


def test_a_retry_that_raises_still_owes_the_step(tmp_path, monkeypatch):
    """A retry can raise before the ladder runs (a full disk while taking the backup). That says
    nothing about the failing step, so the next start must retry it again: only a retry that
    succeeded clears it."""
    import json

    import hermes_yaml as yaml
    from hermes_cli import boot_bootstrap
    from hermes_cli.config import DEFAULT_CONFIG

    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "payload"
    root.mkdir()
    (root / "install-stamp.json").write_text(json.dumps({"commit": "abcdef012345", "payload": "full"}))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_INSTALL_ROOT", str(root))
    monkeypatch.setattr(post_update, "BOOT_HOME_STEPS", (("migrate_config", step_migrate_config),))
    config_path = home / "config.yaml"
    config_path.write_text(yaml.safe_dump({"_config_version": 20, "plugins": {"disabled": [["x"]]}}),
                           encoding="utf-8")

    def boot():
        return boot_bootstrap.run_boot_bootstrap(root)["home"]

    assert boot()["migrate_config"]["failed_step"] == 21
    real_backup = post_update._backup_existing

    def full_disk(paths):
        raise OSError("No space left on device")

    monkeypatch.setattr(post_update, "_backup_existing", full_disk)
    raised = boot()["migrate_config"]
    assert raised["ok"] is False and raised["failed_step"] == 21
    assert "No space left" in raised["failed_warning"], "doctor shows why THIS retry broke"
    monkeypatch.setattr(post_update, "_backup_existing", real_backup)

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw["plugins"]["disabled"] = []
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert boot()["migrate_config"] == {"ok": True, "migrated": f"20->{DEFAULT_CONFIG['_config_version']}"}, \
        "the step is still owed after a retry that raised"
    assert boot() == "skipped"


# ── step_state_db_guard ──────────────────────────────────────────────


def test_state_db_guard_skips_missing_db(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert step_state_db_guard() == {"ok": True, "skipped": "no-state-db"}


def test_state_db_guard_flags_corrupt_db(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "state.db").write_text("this is not sqlite", encoding="utf-8")
    result = step_state_db_guard()
    assert result["ok"] is False
    assert result.get("error")


def test_state_db_guard_passes_valid_db(tmp_path, monkeypatch):
    import sqlite3

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    conn = sqlite3.connect(tmp_path / "state.db")
    conn.execute("CREATE TABLE t (x)")
    conn.commit()
    conn.close()
    assert step_state_db_guard() == {"ok": True}


# ── step_drop_live_plugin_catalog ────────────────────────────────────


def test_boot_drops_the_live_plugin_catalog_cache(tmp_path, monkeypatch):
    """Bundled-app updates skip `hermes update`'s tail; the boot step covers them (#119340)."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    cache = tmp_path / "cache" / "plugin-catalog.json"
    cache.parent.mkdir()
    cache.write_text("{}", encoding="utf-8")

    assert ("drop_live_plugin_catalog", post_update.step_drop_live_plugin_catalog) in post_update.BOOT_HOME_STEPS
    assert post_update.step_drop_live_plugin_catalog() == {"ok": True}
    assert not cache.exists()
    assert post_update.step_drop_live_plugin_catalog() == {"ok": True}  # absent cache is fine


# ── machine-step registry ────────────────────────────────────────────


def test_provisioning_does_not_use_human_diagnostics(tmp_path, monkeypatch):
    import json
    import importlib
    import pm
    from pm import paths

    engine = importlib.import_module("pm.install")
    runtime = tmp_path / "tools"
    runtime.mkdir()
    (runtime / "facts.json").write_text(json.dumps({"schema": 1, "packages": {}}))
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"schema": 1, "packages": {"node": {"version": "test"}}}))
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(runtime))
    monkeypatch.setattr(paths, "lockfile_path", lambda: lock)
    monkeypatch.setattr(engine, "sealed", lambda: False)
    monkeypatch.setattr(engine, "lazy_installs_allowed", lambda: True)
    monkeypatch.setattr(pm, "check", lambda: ["translated diagnostic without a package token"])
    ensured = []
    monkeypatch.setattr(pm, "ensure", lambda name, **kwargs: ensured.append((name, kwargs)))

    assert post_update.main(["--scope", "machine"]) == 0
    assert ensured == [("node", {"explicit": True})]


def test_provision_runtimes_is_a_noop_when_pm_is_current(monkeypatch):
    import pm

    monkeypatch.setattr(pm, "drift", dict)
    assert post_update.step_provision_runtimes() == {"ok": True, "skipped": "current"}


def test_provision_runtimes_reensures_only_what_pm_names(monkeypatch):
    import importlib

    import pm

    # pm/__init__ rebinds the name `pm.ensure` to the FUNCTION; the module
    # object (whose attrs step_provision_runtimes imports at call time)
    # comes from sys.modules.
    pm_ensure = importlib.import_module("pm.install")

    ensured = []
    monkeypatch.setattr(pm, "drift", lambda: {"node": "outdated", "venv": "out of sync"})
    monkeypatch.setattr(pm_ensure, "sealed", lambda: False)
    monkeypatch.setattr(pm_ensure, "lazy_installs_allowed", lambda: True)
    monkeypatch.setattr(pm, "ensure", lambda name, explicit=False: ensured.append((name, explicit)))
    monkeypatch.setattr(pm, "sync_venv", lambda explicit=False, evict_incompatible_plugins=False:
                        ensured.append(("venv", explicit and evict_incompatible_plugins)))

    result = post_update.step_provision_runtimes()

    assert result["ok"] is True
    assert ("node", True) in ensured and ("venv", True) in ensured


def test_provision_runtimes_respects_the_lazy_install_policy(monkeypatch):
    import importlib

    import pm

    pm_ensure = importlib.import_module("pm.install")

    monkeypatch.setattr(pm, "drift", lambda: {"node": "outdated"})
    monkeypatch.setattr(pm_ensure, "sealed", lambda: False)
    monkeypatch.setattr(pm_ensure, "lazy_installs_allowed", lambda: False)
    result = post_update.step_provision_runtimes()
    assert result == {"ok": True, "skipped": "lazy-installs-disabled"}


# ── __main__ entry ───────────────────────────────────────────────────


def test_main_reports_failure_in_exit_code(monkeypatch):
    monkeypatch.setattr(
        post_update, "HOME_STEPS",
        (("bad", lambda: (_ for _ in ()).throw(RuntimeError("x"))),),
    )
    monkeypatch.setattr(post_update, "MACHINE_STEPS", ())
    assert post_update.main(["--scope", "home"]) == 1


def test_main_scope_selects_registries(monkeypatch):
    ran = []
    monkeypatch.setattr(
        post_update, "HOME_STEPS", (("h", lambda: ran.append("h") or {"ok": True}),)
    )
    monkeypatch.setattr(
        post_update, "MACHINE_STEPS", (("m", lambda: ran.append("m") or {"ok": True}),)
    )
    assert post_update.main(["--scope", "home"]) == 0
    assert ran == ["h"]
    ran.clear()
    assert post_update.main(["--scope", "all"]) == 0
    assert ran == ["h", "m"]


def test_scope_cli_rejects_unrelated_flags_without_running_steps(monkeypatch):
    ran = []
    monkeypatch.setattr(post_update, "HOME_STEPS", (("home", lambda: ran.append("home") or {"ok": True}),))
    monkeypatch.setattr(post_update, "MACHINE_STEPS", (("machine", lambda: ran.append("machine") or {"ok": True}),))
    for flags in (
        ["--gateway-mode"],
        ["--assume-yes"],
        ["--pre-update-snapshot-id", "fixture"],
        ["--pre-update-version", "fixture"],
        ["--resumed-after-sync"],
        ["--update-phase", "--resumed-after-sync"],
    ):
        with pytest.raises(SystemExit) as exc:
            post_update.main(flags)
        assert exc.value.code == 2
        assert ran == []


@pytest.mark.platforms("posix")
def test_migration_backups_are_owner_only_even_from_a_world_readable_source(tmp_path, monkeypatch):
    """copy2 keeps the source mode, and migration backups outlive a successful run (#148317)."""
    monkeypatch.setattr("hermes_cli.config.is_managed", lambda: False)
    monkeypatch.setattr("hermes_cli.config._container_or_chmod_skipped", lambda: False)
    sources = []
    for name in ("config.yaml", ".env"):
        path = tmp_path / name
        path.write_text("k: v\n")
        path.chmod(0o644)
        sources.append(path)
    backups = post_update._backup_existing(sources)
    assert len(backups) == 2
    for dest in backups.values():
        assert dest.stat().st_mode & 0o777 == 0o600, dest


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(("container", "managed", "backup_mode", "restored_mode"), [
    (True, "", 0o640, 0o664), (False, "", 0o600, 0o600), (False, "nixos", 0o644, 0o644)])
def test_migration_backups_lose_world_access_and_a_container_restore_keeps_the_live_mode(
        tmp_path, monkeypatch, container, managed, backup_mode, restored_mode):
    """A container's live files may be shared with another service user; their backups are not (#157997)."""
    monkeypatch.setattr("hermes_constants._detect_container", lambda: container)
    monkeypatch.setenv("HERMES_MANAGED", managed)
    live = tmp_path / ".env"
    live.write_text("A=before\n")
    live.chmod(0o644)

    backups = post_update._backup_existing([live])

    assert backups[live].stat().st_mode & 0o777 == backup_mode
    live.write_text("A=half-migrated\n")
    live.chmod(0o664)
    assert post_update._restore_backups(backups) == [live]
    assert live.read_text() == "A=before\n"
    assert live.stat().st_mode & 0o777 == restored_mode
    live.unlink()
    post_update._restore_backups(backups)
    assert live.stat().st_mode & 0o777 == backup_mode


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(("container", "after"), [(True, 0o660), (False, 0o600)])
@pytest.mark.parametrize("commit_fails", [True, False])
def test_a_migration_that_normalizes_env_keeps_its_mode_in_a_container(
        tmp_path, monkeypatch, container, after, commit_fails):
    """The missing final newline makes the migration rewrite .env before any step can fail."""
    import hermes_cli.config as cfg

    monkeypatch.setattr("hermes_constants._detect_container", lambda: container)
    home = _migrated_home(tmp_path, monkeypatch, "A=before")
    env_path = home / ".env"
    env_path.chmod(0o660)

    def disk_full(_config):
        assert env_path.read_text(encoding="utf-8") == "A=before\n"
        raise OSError("No space left on device")

    if commit_fails:
        monkeypatch.setattr(cfg, "_persist_migration", disk_full)
        with pytest.raises(OSError, match="No space left on device"):
            step_migrate_config()
    else:
        assert step_migrate_config()["ok"] is True

    assert env_path.read_text(encoding="utf-8") == ("A=before" if commit_fails else "A=before\n")
    assert env_path.stat().st_mode & 0o777 == after


def test_a_store_update_rebuilds_plugin_packages_once_per_install_and_stays_owed_until_verified(tmp_path, monkeypatch):
    """A Store (MSIX) update starts a new install key with no dependency environment, so plugins whose
    packages were built for the old key stopped importing (#168426). Driven through boot maintenance for
    two profiles of one install and the detached child's own entry point."""
    import json

    import pm
    import pm.install
    import pm.workspace
    from hermes_cli import boot_bootstrap, default_plugins
    from hermes_cli import profiles
    from pm import paths
    from pm.environments import install_state_dir
    from pm.filesystem import lock_path

    state = {"current": False, "fail": True}
    spawned: list[list[str]] = []
    synced: list[dict] = []

    def sync_venv(**kwargs):
        synced.append(kwargs)
        if state["fail"]:
            raise RuntimeError("uv lock exited 1: Recv failure: Connection was reset")
        state["current"] = True

    monkeypatch.setattr(pm.install, "sealed", lambda: True)
    monkeypatch.setattr(pm.install, "lazy_installs_allowed", lambda: True)
    monkeypatch.setattr(pm.workspace, "enabled_member_dirs", lambda: [tmp_path / "plugins" / "dingtalk"])
    monkeypatch.setattr(pm, "venv_is_current", lambda: state["current"])
    monkeypatch.setattr(pm, "sync_venv", sync_venv)
    refusals = [PermissionError(13, "Permission denied")]  # the first launch cannot start the child

    def launch(argv):
        if refusals:
            raise refusals.pop()
        spawned.append(argv)

    monkeypatch.setattr(default_plugins, "_popen_detached", launch)
    monkeypatch.setattr("hermes_logging.setup_logging", lambda **kw: None)
    monkeypatch.setattr(boot_bootstrap, "current_install_identity", lambda root: "1234567abcdef")
    monkeypatch.setattr(boot_bootstrap, "_home_runs_elsewhere", lambda: False)
    monkeypatch.setattr(post_update, "BOOT_HOME_STEPS",
                        tuple(s for s in post_update.BOOT_HOME_STEPS if s[0] == "rebuild_plugin_dependencies"))

    def boot(profile: str) -> dict:
        monkeypatch.setattr(profiles, "get_active_profile_name", lambda: profile)
        boot_bootstrap.run_boot_bootstrap(paths.repo_root())
        record = boot_bootstrap.read_last_known(boot_bootstrap.record_path(paths.repo_root()))
        return (record.get("results") or {}).get("rebuild_plugin_dependencies") or {}

    record_file = install_state_dir(paths.repo_root()) / "plugin-deps-rebuild.json"

    def backoff_passes() -> None:
        record = json.loads(record_file.read_text(encoding="utf-8-sig"))
        record_file.write_text(json.dumps({**record, "at": 0}), encoding="utf-8")

    first = boot("default")  # the launch failed: owed (not spent for this revision) and backed off
    assert first.get("owed") and "could not start" in str(first.get("error")) and spawned == [], first
    assert boot("default").get("owed") and spawned == []
    backoff_passes()
    assert boot("default").get("owed") and len(spawned) == 1, spawned
    assert "plugin-deps" in " ".join(spawned[0]) and "hermes_cli.post_update" in " ".join(spawned[0])
    claim = lock_path(install_state_dir(paths.repo_root()) / "locks" / "plugin-deps-rebuild.lock", timeout=0,
                      create_dir=True)
    try:  # a rebuild in flight: the other profile starts none, and a second child does no work
        assert boot("second").get("owed") and len(spawned) == 1
        assert post_update.main(["--scope", "plugin-deps"]) == 0 and synced == []
    finally:
        os.close(claim)
    assert post_update.main(["--scope", "plugin-deps"]) == 1 and len(synced) == 1  # failed: recorded, owed
    # A second child launched before that failure was recorded (a delayed concurrent launch) waits it out.
    assert post_update.main(["--scope", "plugin-deps"]) == 0 and len(synced) == 1
    assert boot("default").get("owed") and len(spawned) == 1  # inside the failure backoff: no new child
    backoff_passes()
    state["fail"] = False
    assert post_update.main(["--scope", "plugin-deps"]) == 0 and state["current"]
    record = json.loads(record_file.read_text(encoding="utf-8-sig"))
    assert record["state"] == "done"
    assert not boot("default").get("owed") and not boot("second").get("owed") and len(spawned) == 1
# ── step_sync_skills: relocation diagnostics survive quiet mode (#143470) ──────


def _renamed_behind_symlink_fixture(tmp_path):
    """One renamed bundled skill whose only copy lives behind a category symlink
    pointing outside the skills tree — the #143470 scenario. sync_skills(quiet=True)
    cannot print it, so the step must carry it in its result."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from tools.skills_sync import dir_hash

    bundled = tmp_path / "bundled"
    external = tmp_path / "external-research"
    copy = external / "demo"
    copy.mkdir(parents=True)
    (copy / "SKILL.md").write_text("---\nname: demo\n---\n# Body\n", encoding="utf-8")
    origin_hash = dir_hash(copy)
    skills_dir = tmp_path / "user_skills"
    skills_dir.mkdir()
    manifest_file = skills_dir / ".bundled_manifest"
    manifest_file.write_text(f"demo:{origin_hash}\n", encoding="utf-8")
    (skills_dir / "research").symlink_to(external, target_is_directory=True)
    new = bundled / "web" / "demo"
    new.mkdir(parents=True)
    (new / "SKILL.md").write_text("---\nname: demo\n---\n# Updated upstream\n", encoding="utf-8")

    def patches():
        from contextlib import ExitStack
        stack = ExitStack()
        stack.enter_context(patch("tools.skills_sync._get_bundled_dir", return_value=bundled))
        stack.enter_context(
            patch("tools.skills_sync._get_optional_dir", return_value=tmp_path / "optional-skills"))
        stack.enter_context(patch("tools.skills_sync.SKILLS_DIR", skills_dir))
        stack.enter_context(patch("tools.skills_sync.MANIFEST_FILE", manifest_file))
        return stack

    return SimpleNamespace(
        patches=patches, external_copy=copy, origin_hash=origin_hash,
        manifest_file=manifest_file, skills_dir=skills_dir)


@pytest.mark.platforms("posix")
def test_step_sync_skills_exposes_relocation_warnings(tmp_path):
    from hermes_cli.post_update import step_sync_skills
    from tools.skills_sync import dir_hash, _read_manifest
    from unittest.mock import patch

    fx = _renamed_behind_symlink_fixture(tmp_path)
    with fx.patches():
        result = step_sync_skills()

    assert result["ok"] is True, "a deferred relocation is a warning, not a step failure"
    assert result["copied"] == 0 and result["updated"] == 0
    warnings = result.get("warnings") or []
    assert any(w.startswith("demo:") and "not automatically relocated" in w for w in warnings), (
        "quiet sync's relocation diagnostic never reached the step result")
    assert dir_hash(fx.external_copy) == fx.origin_hash, "external content was mutated"
    with patch("tools.skills_sync.MANIFEST_FILE", fx.manifest_file):
        assert _read_manifest() == {"demo": fx.origin_hash}


def test_step_sync_skills_result_has_no_warning_key_when_clean(tmp_path):
    """No deferred relocations → the result keeps its established shape (no warnings key)."""
    from hermes_cli.post_update import step_sync_skills
    from unittest.mock import patch

    bundled = tmp_path / "bundled"
    new = bundled / "cat" / "fresh"
    new.mkdir(parents=True)
    (new / "SKILL.md").write_text("---\nname: fresh\n---\n# New\n", encoding="utf-8")
    skills_dir = tmp_path / "user_skills"
    skills_dir.mkdir()
    with patch("tools.skills_sync._get_bundled_dir", return_value=bundled), \
            patch("tools.skills_sync._get_optional_dir", return_value=tmp_path / "optional-skills"), \
            patch("tools.skills_sync.SKILLS_DIR", skills_dir), \
            patch("tools.skills_sync.MANIFEST_FILE", skills_dir / ".bundled_manifest"):
        result = step_sync_skills()

    assert result == {"ok": True, "copied": 1, "updated": 0}


def test_main_prints_step_warnings(monkeypatch, capsys):
    """The scope CLI's per-step report renders a step's warnings visibly."""
    step = lambda: {"ok": True, "warnings": ["demo: not automatically relocated (fixture)"]}
    monkeypatch.setattr(post_update, "HOME_STEPS", (("warnstep", step),))
    monkeypatch.setattr(post_update, "MACHINE_STEPS", ())
    assert post_update.main(["--scope", "home"]) == 0
    out = capsys.readouterr().out
    assert "post-update warnstep: ok" in out
    assert "⚠ demo:" in out, "step warning was not rendered by the report"


@pytest.mark.platforms("posix")
def test_update_reporter_shows_blocked_relocation(tmp_path, capsys):
    from hermes_cli.update_cmd_maint import _print_bundled_skills_sync_report

    fx = _renamed_behind_symlink_fixture(tmp_path)
    with fx.patches():
        _print_bundled_skills_sync_report()
    out = capsys.readouterr().out
    assert "demo: " in out and "research/demo" in out and "web/demo" in out
    assert "up to date" not in out
