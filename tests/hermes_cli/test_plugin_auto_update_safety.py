"""Unattended plugin updates are safe by default: a catalog pin the live catalog no longer vouches for
never moves an install backwards, a trickling catalog download cannot hold the caller, and the user is
told once what the gateway updated or left for review."""

from __future__ import annotations

import pytest

from hermes_cli import plugin_catalog as catalog
from hermes_cli import plugins_cadence as cad
from hermes_cli.plugins_provenance import Provenance, ProvenanceClass

INSTALLED, OLDER_PIN = "a" * 40, "c" * 40


@pytest.fixture
def offline_catalog_install(tmp_path, monkeypatch):
    """A catalog install whose live catalog cannot be read; only this checkout's catalog answers, and it
    pins an OLDER commit than the one installed (#153636)."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    shipped = tmp_path / "plugin-catalog"
    shipped.mkdir()
    (shipped / "demo.yaml").write_text(
        f"name: demo\nrepo: https://github.com/example/demo\nsha: {OLDER_PIN}\n"
        "description: demo\nmaintainer: example\n", encoding="utf-8")
    monkeypatch.setattr(catalog, "get_catalog_dir", lambda: shipped)
    monkeypatch.setattr(catalog, "fetch_live_catalog", lambda **_k: None)  # offline / unreadable
    entry = catalog.get_live_catalog_entry("demo")
    assert entry is not None and entry.shipped_fallback
    plugin = tmp_path / "plugins" / "demo"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: demo\nversion: 1.0\n", encoding="utf-8")
    (plugin / ".hermes-catalog.json").write_text("{}", encoding="utf-8")
    installed_at = (plugin / ".hermes-catalog.json").stat().st_mtime
    row = {"revision": INSTALLED, "pinned": True, "source": entry.repo,
           "catalog": {"name": "demo", "repo": entry.repo, "sha": INSTALLED, "pin": INSTALLED}}
    import json
    (plugin.parent / ".install-metadata.json").write_text(json.dumps({"demo": row}), encoding="utf-8")
    return plugin, row, installed_at


@pytest.mark.parametrize("tree_is_newer,git_checkout", [(False, True), (True, True), (True, False)])
def test_a_stale_shipped_catalog_never_offers_or_applies_a_downgrade(offline_catalog_install, monkeypatch,
                                                                     tree_is_newer, git_checkout):
    from hermes_cli import plugins_cmd, plugins_cmd_catalog
    from hermes_cli.plugins_updates import check_provenanced

    plugin, row, installed_at = offline_catalog_install
    # A checkout whose catalog changed after the install (the `hermes update` that bumped the pin) is
    # newer than the install; one frozen before it is not. A release/pip copy has no catalog date at
    # all: fresh file mtimes (a reinstall, an env rebuild) say only when it was unpacked.
    tree_time = installed_at + (100 if tree_is_newer else -100)
    monkeypatch.setattr(catalog, "in_tree_catalog_time", lambda: tree_time if git_checkout else None)
    monkeypatch.setattr(catalog, "_catalog_worktree_mtime", lambda: tree_time)
    clones = []
    monkeypatch.setattr(plugins_cmd, "_clone_plugin_repo", lambda *a, **k: clones.append(a))

    result = check_provenanced(Provenance("demo", ProvenanceClass.GIT, plugin, row),
                               fetch=lambda _u: "", ls_remote=lambda _s: "")
    if tree_is_newer and git_checkout:
        assert result.update_available is True and result.latest == OLDER_PIN
        return
    assert result.update_available is None
    assert "older than the installed version" in result.reason
    with pytest.raises(plugins_cmd.PluginOperationError, match="older than the installed version"):
        plugins_cmd_catalog.repin_catalog_plugin(plugin, plugins_cmd_catalog.catalog_install_record(plugin))
    assert clones == []


class _Trickle:
    """A response that keeps sending one small chunk at a time, each inside httpx's per-read timeout."""
    headers: dict = {}

    def __init__(self, clock):
        self.clock, self.sent = clock, 0

    def iter_raw(self):
        while True:
            self.clock[0] += 4.0
            self.sent += 1
            yield b"x" * 1024


def test_a_trickling_catalog_download_gives_up_at_its_deadline(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(catalog.time, "monotonic", lambda: clock[0])
    resp = _Trickle(clock)
    with pytest.raises(TimeoutError, match="exceeded 60s"):
        catalog._read_capped(resp, deadline=clock[0] + catalog._DOWNLOAD_DEADLINE_SECONDS)
    assert resp.sent == int(catalog._DOWNLOAD_DEADLINE_SECONDS // 4) + 1


class _Row:
    def __init__(self, name, current, latest):
        self.name, self.klass, self.update_available = name, "git", True
        self.current, self.latest, self.min_hermes, self.needs_fixing = current, latest, None, None

    def to_json(self):
        return {"name": self.name, "class": self.klass}


def test_the_user_is_told_once_what_was_updated_and_what_needs_review(tmp_path, monkeypatch):
    import hermes_constants
    from hermes_cli.left_core_migration import claim_kept_notices
    from hermes_cli.plugins_cmd import PluginOperationError

    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: tmp_path)

    def apply(name):
        if name == "needs-deps":
            raise PluginOperationError("The update declares new Python dependencies (x); run "
                                       "`hermes plugins update needs-deps` in a terminal to review them.",
                                       failure_class="deps_declined")
        return True

    def tick(rows):
        (tmp_path / "plugin-update-checks" / "last-run").unlink(missing_ok=True)
        cad.run_scheduled_check(run_checks_fn=lambda _d: rows, plugins_dir=tmp_path / "plugins",
                                apply_updates_fn=apply, config_get=lambda _s, k: 24 if k == "auto_update_check_hours" else None)
        return claim_kept_notices()

    first = tick([_Row("fresh", "1" * 40, "2" * 40), _Row("needs-deps", "3" * 40, "4" * 40)])
    assert first[0].startswith("✓ Plugins updated automatically: fresh (11111111 → 22222222)")
    assert "hermes plugins auto-update off" in first[0]
    assert "needs-deps needs your review" in first[1] and "hermes plugins update needs-deps" in first[1]
    assert len(first) == 2
    # The same pending review is not repeated every day; a newer target is news again.
    assert tick([_Row("needs-deps", "3" * 40, "4" * 40)]) == []
    assert len(tick([_Row("needs-deps", "3" * 40, "5" * 40)])) == 1
    # A notice that could not be queued (unwritable home, lock timeout) is not counted as told.
    from hermes_cli.left_core_migration import notices
    real_queue = notices._queue_notice
    monkeypatch.setattr(notices, "_queue_notice", lambda *_a: False)
    assert tick([_Row("needs-deps", "3" * 40, "6" * 40)]) == []
    monkeypatch.setattr(notices, "_queue_notice", real_queue)
    assert len(tick([_Row("needs-deps", "3" * 40, "6" * 40)])) == 1


def test_an_unreadable_config_never_overrides_an_opt_out(tmp_path, monkeypatch):
    """Auto-apply is on when unset, but a config.yaml that cannot be parsed may hold the user's opt-out:
    its stand-in defaults must not switch unattended updates back on."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    config = tmp_path / "config.yaml"
    config.write_text("plugins:\n  auto_apply: false\nmodel: [unclosed\n", encoding="utf-8")
    assert cad.auto_apply_enabled() is False
    config.write_text("model: {}\n", encoding="utf-8")
    assert cad.auto_apply_enabled() is True


def test_a_gateway_whose_checkout_moved_waits_for_its_restart(tmp_path, monkeypatch):
    """`hermes update` replaced the code under a running gateway and re-armed the check: applying now
    would hot-load new plugin code into the pre-update process (#168534), so the tick waits."""
    import gateway.code_skew as skew
    import gateway.run as gateway
    import hermes_constants
    from hermes_cli import plugins_updates

    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: tmp_path)
    checks = []
    monkeypatch.setattr(plugins_updates, "run_checks", lambda d, **_k: checks.append(d) or [])
    monkeypatch.setattr(skew, "_boot_fingerprint", "git:main:" + "1" * 40)
    monkeypatch.setattr(skew, "_fingerprint", lambda: "git:main:" + "2" * 40)
    gateway._housekeeping_plugin_update_check()
    assert checks == [] and not (tmp_path / "plugin-update-checks" / "last-run").exists()  # still due
    monkeypatch.setattr(skew, "_fingerprint", lambda: "git:main:" + "1" * 40)  # restarted onto it
    gateway._housekeeping_plugin_update_check()
    assert len(checks) == 1


@pytest.fixture
def maintenance_tick(monkeypatch):
    monkeypatch.setattr("hermes_cli.plugins_manifest.running_hermes_version", lambda: "1.0.0")
    return _maintenance_tick


def _maintenance_tick(home):
    from hermes_cli.plugins_cmd import PluginOperationError

    def apply(name):
        if name == "review":
            raise PluginOperationError("new dependencies", failure_class="deps_declined")
        if name == "broken":
            raise PluginOperationError("fetch failed")
        return True

    rows = [_Row(name, "v1", "v2") for name in ("fresh", "review", "broken", "future")]
    rows[-1].min_hermes = ">=2.0.0"
    (home / "plugin-update-checks" / "last-run").unlink(missing_ok=True)
    assert cad.run_scheduled_check(run_checks_fn=lambda _: rows, plugins_dir=home / "plugins",
                                   apply_updates_fn=apply) == rows


@pytest.mark.parametrize("setting", ["# no overrides", "auto_update_notifications:", "auto_update_notifications: null"])
def test_empty_plugin_settings_keep_default_notices(tmp_path, monkeypatch, maintenance_tick, setting):
    from hermes_cli.left_core_migration import claim_kept_notices

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(f"plugins:\n  {setting}\n", encoding="utf-8")
    maintenance_tick(tmp_path)
    lines = claim_kept_notices()
    assert len(lines) == 4
    assert "fresh" in lines[0] and "review needs your review" in lines[1]
    assert claim_kept_notices() == []


@pytest.mark.parametrize("value", ['"off"', "off", "true", "[bad]", "invalid"])
def test_quiet_profile_keeps_operator_records_and_can_resume_reviews(tmp_path, monkeypatch, caplog, value, maintenance_tick):
    from hermes_cli.left_core_migration import claim_kept_notices, keep_startup_notice
    from pm import receipt

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    config = tmp_path / "config.yaml"
    config.write_text(f"plugins:\n  auto_update_notifications: {value}\n", encoding="utf-8")
    keep_startup_notice("unrelated")
    maintenance_tick(tmp_path)
    assert claim_kept_notices() == ["unrelated"]
    assert "fetch failed" in caplog.text and "new dependencies" in caplog.text
    assert ("plugins.auto_update_notifications" in caplog.text) == (value != '"off"')
    assert [r["name"] for r in receipt.latest()["plugin_checks"]] == ["fresh", "review", "broken", "future"]

    config.write_text("plugins:\n  auto_update_notifications: Actionable\n", encoding="utf-8")
    assert claim_kept_notices() == []
    maintenance_tick(tmp_path)
    warnings = claim_kept_notices()
    assert len(warnings) == 3
    assert "review needs your review" in warnings[0]
    assert "broken could not be applied" in warnings[1]
    assert "future needs a newer Hermes" in warnings[2]
    maintenance_tick(tmp_path)
    assert claim_kept_notices() == []


def test_notification_modes_follow_the_bound_profile_and_managed_policy(tmp_path, monkeypatch, maintenance_tick):
    from agent.runtime_scope import bind_profile_scope
    from hermes_cli.left_core_migration import claim_kept_notices

    managed = tmp_path / "managed"
    managed.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    for mode in ("all", "actionable"):
        home = tmp_path / mode
        home.mkdir()
        (home / "config.yaml").write_text(f"plugins:\n  auto_update_notifications: {mode}\n", encoding="utf-8")
        with bind_profile_scope(home, hydrate_secrets=False):
            maintenance_tick(home)
    for mode, count in (("actionable", 3), ("all", 4)):
        with bind_profile_scope(tmp_path / mode, hydrate_secrets=False):
            lines = claim_kept_notices()
            assert len(lines) == count
            assert ("fresh" in lines[0]) == (mode == "all")
    (managed / "config.yaml").write_text('plugins:\n  auto_update_notifications: "off"\n', encoding="utf-8")
    with bind_profile_scope(tmp_path / "all", hydrate_secrets=False):
        maintenance_tick(tmp_path / "all")
        assert claim_kept_notices() == []

    (managed / "config.yaml").write_text("plugins:\n  auto_update_notifications:\n", encoding="utf-8")
    (tmp_path / "all" / "config.yaml").write_text('plugins: {auto_update_notifications: "off"}\n', encoding="utf-8")
    with bind_profile_scope(tmp_path / "all", hydrate_secrets=False):
        maintenance_tick(tmp_path / "all")
        assert claim_kept_notices() == []


def test_pending_batch_obeys_the_claiming_homes_mode_and_retries_only_failed_enqueues(tmp_path, monkeypatch,
                                                                                     maintenance_tick):
    from hermes_cli.left_core_migration import notices

    config = tmp_path / "config.yaml"
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    queue = notices._queue_notice
    with monkeypatch.context() as patch:
        patch.setattr(notices, "_queue_notice", lambda home, line: "broken" not in line and queue(home, line))
        maintenance_tick(tmp_path)

    config.write_text('plugins: {auto_update_notifications: "off"}\n', encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "other"))
    assert notices._claim_notices(tmp_path) == []
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    config.write_text("plugins: {auto_update_notifications: actionable}\n", encoding="utf-8")
    pending = notices.claim_kept_notices()
    assert len(pending) == 2 and "review" in pending[0] and "newer Hermes" in pending[1]
    maintenance_tick(tmp_path)
    retried = notices.claim_kept_notices()
    assert len(retried) == 1 and "broken" in retried[0]


def test_unreadable_policy_never_releases_pending_update_details(tmp_path, monkeypatch, caplog, maintenance_tick):
    from hermes_cli.left_core_migration import claim_kept_notices, keep_startup_notice

    managed = tmp_path / "managed"
    managed.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    maintenance_tick(tmp_path)
    for folder in (managed, tmp_path):
        config = folder / "config.yaml"
        config.write_text("plugins: [broken", encoding="utf-8")
        keep_startup_notice("unrelated")
        assert claim_kept_notices() == ["unrelated"]
        assert "plugins.auto_update_notifications" in caplog.text
        config.unlink()
    assert len(claim_kept_notices()) == 4


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("layer", ["profile", "managed"])
def test_dangling_policy_link_holds_updates_until_restored(tmp_path, monkeypatch, maintenance_tick, layer):
    from hermes_cli.left_core_migration import claim_kept_notices, keep_startup_notice

    managed = tmp_path / "managed"
    managed.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    maintenance_tick(tmp_path)
    target = tmp_path / "policy.yaml"
    target.write_text('plugins: {auto_update_notifications: "off"}\n', encoding="utf-8")
    folder = managed if layer == "managed" else tmp_path
    (folder / "config.yaml").symlink_to(target)
    assert claim_kept_notices() == []
    target.unlink()
    assert keep_startup_notice("unrelated")
    assert claim_kept_notices() == ["unrelated"]
    target.write_text("plugins: {auto_update_notifications: actionable}\n", encoding="utf-8")
    assert len(claim_kept_notices()) == 3
    target.write_text("plugins: {auto_update_notifications: all}\n", encoding="utf-8")
    assert len(claim_kept_notices()) == 1
    assert claim_kept_notices() == []


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("replacement", ["dangling-link", "file"])
def test_broken_managed_directory_holds_updates_until_restored(tmp_path, monkeypatch, maintenance_tick, replacement):
    from hermes_cli.left_core_migration import claim_kept_notices, keep_startup_notice

    managed = tmp_path / "managed"
    target = tmp_path / "policy"
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    maintenance_tick(tmp_path)  # No managed directory: the default queues all four notices.
    target.mkdir()
    config = target / "config.yaml"
    config.write_text('plugins: {auto_update_notifications: "off"}\n', encoding="utf-8")
    managed.symlink_to(target, target_is_directory=True)
    assert claim_kept_notices() == []

    moved = target.rename(tmp_path / "moved")
    if replacement == "file":
        managed.unlink()
        managed.write_text("not a directory", encoding="utf-8")
    assert keep_startup_notice("unrelated")
    assert claim_kept_notices() == ["unrelated"]

    managed.unlink()
    moved.rename(managed)
    assert claim_kept_notices() == []
    (managed / "config.yaml").write_text("plugins: {auto_update_notifications: all}\n", encoding="utf-8")
    assert len(claim_kept_notices()) == 4
    assert claim_kept_notices() == []


def test_managed_policy_edit_during_claim_does_not_release_updates(tmp_path, monkeypatch, maintenance_tick):
    from hermes_cli import managed_scope
    from hermes_cli.left_core_migration import claim_kept_notices, keep_startup_notice

    managed = tmp_path / "managed"
    managed.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    maintenance_tick(tmp_path)
    config = managed / "config.yaml"
    config.write_text('plugins: {auto_update_notifications: "off"}\n', encoding="utf-8")
    load = managed_scope.load_managed_config

    def edit_after_read(**kwargs):
        policy = load(**kwargs)
        if policy:
            config.write_text("plugins: [broken", encoding="utf-8")
        return policy

    assert keep_startup_notice("unrelated")
    with monkeypatch.context() as patch:
        patch.setattr(managed_scope, "load_managed_config", edit_after_read)
        assert claim_kept_notices() == ["unrelated"]
    assert config.read_text(encoding="utf-8-sig") == "plugins: [broken"
    assert claim_kept_notices() == []
    config.unlink()
    assert len(claim_kept_notices()) == 4
    assert claim_kept_notices() == []


def test_pending_failure_waits_for_a_claim_with_current_policy(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from agent import safe_worker_policy
    from hermes_cli.left_core_migration import notices

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    failure = ("Plugin update for demo could not be applied; nothing was changed. "
               "Run `hermes plugins update demo` in a terminal. (fetch failed)")
    assert notices.keep_startup_notice(failure)
    assert notices.keep_startup_notice("unrelated")
    lock = notices._notices_locked
    config = tmp_path / "config.yaml"

    @contextmanager
    def lock_after_policy_change(home):
        config.write_text('plugins: {auto_update_notifications: "off"}\n', encoding="utf-8")
        with lock(home) as path:
            yield path

    with monkeypatch.context() as patch:
        patch.setattr(notices, "_notices_locked", lock_after_policy_change)
        assert notices.claim_kept_notices() == ["unrelated"]
    with monkeypatch.context() as patch:
        patch.setattr(safe_worker_policy, "worker_config_snapshot", dict)
        assert notices.claim_kept_notices() == []
    config.write_text("plugins: {auto_update_notifications: actionable}\n", encoding="utf-8")
    assert notices.claim_kept_notices() == [failure]
