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
                                apply_updates_fn=apply, config_get=lambda _s, k: None if k == "auto_apply" else 24)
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


def test_a_review_a_later_pass_settles_is_never_delivered(tmp_path, monkeypatch):
    """A pin left for review is news until it lands: the day a later pass applies it (the install is an
    active official one by then, or the pin moved on), the queued "needs your review" line is withdrawn
    instead of reaching the next chat as a command with nothing left to do."""
    import hermes_constants
    from hermes_cli.left_core_migration import claim_kept_notices
    from hermes_cli.plugins_cmd import PluginOperationError

    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: tmp_path)
    refused = {"yes": True}

    def apply(name):
        if refused["yes"]:
            raise PluginOperationError("adds hooks: on_tool_start. Confirm to continue.",
                                       failure_class="scan_blocked")
        return True

    def tick(rows):
        (tmp_path / "plugin-update-checks" / "last-run").unlink(missing_ok=True)
        cad.run_scheduled_check(run_checks_fn=lambda _d: rows, plugins_dir=tmp_path / "plugins",
                                apply_updates_fn=apply,
                                config_get=lambda _s, k: None if k == "auto_apply" else 24)

    rows = [_Row("demo", "3" * 40, "4" * 40)]
    tick(rows)  # left for review; nobody has seen the notice yet
    refused["yes"] = False
    tick(rows)  # a later pass applies the same pin
    seen = claim_kept_notices()
    assert len(seen) == 1 and seen[0].startswith("✓ Plugins updated automatically: demo")
    assert not any("needs your review" in line for line in seen)


def test_a_withdrawn_review_leaves_a_similarly_named_plugins_notice_alone(tmp_path, monkeypatch):
    import hermes_constants
    from hermes_cli.left_core_migration import claim_kept_notices, keep_startup_notice
    from hermes_cli.plugins_cadence import withdraw_plugin_update_notice

    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: tmp_path)
    nested = ("Plugin update for web/hybrid needs your review; nothing was changed. "
              "Run `hermes plugins update web/hybrid` in a terminal. (adds hooks: on_tool_start)")
    keep_startup_notice("Plugin update for web needs your review; nothing was changed. "
                        "Run `hermes plugins update web` in a terminal. (adds hooks: on_tool_start)")
    keep_startup_notice(nested)
    assert withdraw_plugin_update_notice("web") == 1
    assert claim_kept_notices() == [nested]
    assert withdraw_plugin_update_notice("web") == 0


def test_a_terminal_update_withdraws_the_queued_review_notice(tmp_path, monkeypatch):
    """`hermes plugins update` in a terminal (and Desktop, which shares the update core) settles the
    review the gateway queued, so the next chat does not ask for the update that just happened."""
    import hermes_constants
    from hermes_cli import plugins_cmd_update
    from hermes_cli.left_core_migration import claim_kept_notices, keep_startup_notice

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: tmp_path)
    target = tmp_path / "plugins" / "demo"
    target.mkdir(parents=True)
    keep_startup_notice("Plugin update for demo needs your review; nothing was changed. "
                        "Run `hermes plugins update demo` in a terminal. (adds hooks: on_tool_start)")
    other = ("Plugin update for other needs your review; nothing was changed. "
             "Run `hermes plugins update other` in a terminal. (adds hooks: on_tool_start)")
    keep_startup_notice(other)
    monkeypatch.setattr(plugins_cmd_update, "_update_one_locked", lambda *a, **k: True)
    assert plugins_cmd_update.update_one("demo", target, console=None) is True
    assert claim_kept_notices() == [other]
    # An update that changed nothing ("Already up to date") has nothing to settle: the notice stays.
    keep_startup_notice(other)
    monkeypatch.setattr(plugins_cmd_update, "_update_one_locked", lambda *a, **k: False)
    assert plugins_cmd_update.update_one("other", target, console=None) is False
    assert claim_kept_notices() == [other]


def test_drop_kept_notices_keeps_lines_it_did_not_write(tmp_path, monkeypatch):
    import hermes_constants
    from hermes_cli.left_core_migration import claim_kept_notices, drop_kept_notices, keep_startup_notice
    from hermes_cli.left_core_migration.notices import _notice_file

    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: tmp_path)
    assert drop_kept_notices(lambda _m: True) == 0  # nothing queued: no file, no lock
    keep_startup_notice("Plugin update for demo needs your review; nothing was changed. "
                        "Run `hermes plugins update demo` in a terminal. (adds hooks: on_tool_start)")
    path = _notice_file(tmp_path)
    with path.open("a", encoding="utf-8") as fh:
        fh.write("a line from outside Hermes\n")
    assert drop_kept_notices(lambda m: m.startswith("Plugin update for demo ")) == 1
    assert path.read_text(encoding="utf-8") == "a line from outside Hermes\n"
    assert claim_kept_notices() == []
