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
    assert "hermes config set plugins.auto_update_notifications actionable" in first[0]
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


_KINDS = {"fresh": "updated automatically", "review": "needs your review",
          "broken": "could not be applied", "future": "needs a newer Hermes"}
_PROBLEMS = {"review", "broken", "future"}
_UNRELATED = "Plugin update for x was requested by hand"


@pytest.fixture
def notices_in(monkeypatch):
    """``run(home, before, after, check)``: with *before* under ``plugins:`` in *home*'s config.yaml, run one
    scheduled check that produces all four outcomes, switch to *after*, and return which of them the next
    turn is told about."""
    from agent.runtime_scope import bind_profile_scope
    from hermes_cli.left_core_migration import claim_kept_notices, keep_startup_notice
    from hermes_cli.plugins_cmd import PluginOperationError

    monkeypatch.setattr("hermes_cli.plugins_manifest.running_hermes_version", lambda: "1.0.0")

    def apply(name):
        if name != "fresh":
            raise PluginOperationError("why\nin detail", failure_class="deps_declined" if name == "review" else "")
        return True

    def run(home, before, after=None, check=True):
        home.mkdir(exist_ok=True)
        config = home / "config.yaml"
        config.write_text(f"plugins:\n  {before}\n", encoding="utf-8")
        with bind_profile_scope(home, hydrate_secrets=False):
            if check:
                rows = [_Row(name, "v1", "v2") for name in _KINDS]
                rows[-1].min_hermes = ">=2.0.0"
                (home / "plugin-update-checks" / "last-run").unlink(missing_ok=True)
                assert cad.run_scheduled_check(run_checks_fn=lambda _d: rows, plugins_dir=home / "plugins",
                                               apply_updates_fn=apply) == rows
            assert keep_startup_notice(_UNRELATED)
            if after is not None:
                config.write_text(f"plugins:\n  {after}\n", encoding="utf-8")
            *lines, unrelated = claim_kept_notices()
        assert unrelated == _UNRELATED
        told = {name for name, kind in _KINDS.items() if any(name in line and kind in line for line in lines)}
        assert len(told) == len(lines)
        return told

    return run


@pytest.mark.parametrize("setting,told,warns", [
    ("# unset", set(_KINDS), False),
    ("auto_update_notifications:", set(_KINDS), False),
    ('auto_update_notifications: ""', set(_KINDS), False),
    ("auto_update_notifications: ' Actionable '", _PROBLEMS, False),
    ('auto_update_notifications: "off"', set(), False),
    ("auto_update_notifications: off", set(), False),  # YAML reads it as False
    ("auto_update_notifications: actionible", set(_KINDS), True),
])
def test_the_notice_setting_decides_which_update_notices_are_shown(tmp_path, notices_in, caplog, setting, told, warns):
    assert notices_in(tmp_path, setting) == told
    warned = [r.getMessage() for r in caplog.records if "plugins.auto_update_notifications" in r.getMessage()]
    assert bool(warned) is warns and all("all, actionable, off" in message for message in warned)


@pytest.mark.parametrize("mode,told", [("actionable", _PROBLEMS), ('"off"', set())])
def test_a_notice_queued_before_the_setting_changed_follows_the_new_setting(tmp_path, notices_in, mode, told):
    assert notices_in(tmp_path, "# unset", after=f"auto_update_notifications: {mode}") == told


def test_a_review_hidden_by_off_is_reported_once_after_switching_back(tmp_path, notices_in):
    assert notices_in(tmp_path, 'auto_update_notifications: "off"') == set()
    assert notices_in(tmp_path, "auto_update_notifications: actionable") == _PROBLEMS
    assert notices_in(tmp_path, "auto_update_notifications: actionable") == set()


def test_a_queued_review_dropped_by_off_is_reported_once_after_switching_back(tmp_path, notices_in):
    assert notices_in(tmp_path, "auto_update_notifications: all", after='auto_update_notifications: "off"') == set()
    assert notices_in(tmp_path, "auto_update_notifications: actionable") == _PROBLEMS
    assert notices_in(tmp_path, "auto_update_notifications: actionable") == set()


def test_dropping_only_a_success_line_does_not_repeat_a_review_already_seen(tmp_path, notices_in):
    actionable = "auto_update_notifications: actionable"
    assert notices_in(tmp_path, "auto_update_notifications: all") == set(_KINDS)
    assert notices_in(tmp_path, "auto_update_notifications: all", after=actionable) == set()
    assert notices_in(tmp_path, actionable) == set()


def test_each_profile_follows_its_own_notice_setting(tmp_path, notices_in):
    assert notices_in(tmp_path / "a", "auto_update_notifications: all") == set(_KINDS)
    assert notices_in(tmp_path / "b", "auto_update_notifications: actionable") == _PROBLEMS


def test_a_filter_failure_never_loses_a_kept_notice(tmp_path, monkeypatch):
    from hermes_cli.left_core_migration import claim_kept_notices, keep_startup_notice

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(cad, "notice_mode", lambda: (_ for _ in ()).throw(SystemExit("config backend down")))
    assert keep_startup_notice(_UNRELATED)
    assert claim_kept_notices() == [_UNRELATED]


def test_settings_offer_exactly_the_notice_values_the_reader_accepts():
    from hermes_cli.web_server_config import CONFIG_SCHEMA

    options = CONFIG_SCHEMA["plugins.auto_update_notifications"]["options"]
    assert set(options) == set(cad.NOTICE_MODES)
    assert [cad.notice_mode(lambda _s, _k, value=value: value) for value in options] == options
