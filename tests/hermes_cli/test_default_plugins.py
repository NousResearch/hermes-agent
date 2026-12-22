"""Catalog ``default: true`` plugins: every home gets each one installed and enabled once.

Real config.yaml files under temp homes and the real catalog parser; the network install is a stand-in
that places the plugin directory (the live install is exercised end to end outside the unit suite).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli.left_core_migration import homes as lcm_homes
from hermes_cli.left_core_migration import migrate as lcm_migrate
from hermes_cli import default_plugins
from hermes_cli.plugin_catalog import entry_from_mapping


def _entry(name: str, tier: str = "official"):
    return entry_from_mapping({"name": name, "repo": "https://github.com/NousResearch/hermes-official-plugins",
                               "sha": "a" * 40, "description": "d", "maintainer": "NousResearch", "tier": tier,
                               "default": True}, name)


@pytest.fixture
def installs(monkeypatch):
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)  # the suite turns fetching off
    calls: list[tuple[Path, str]] = []

    def install_into(home, consent=None):
        def install(name, discard=None):
            calls.append((home, name))
            (home / "plugins" / name).mkdir(parents=True, exist_ok=True)
            return {"ok": True}
        return install
    monkeypatch.setattr(lcm_migrate, "_install_into", install_into)
    return calls


def test_a_tree_the_left_core_migrator_could_not_enable_is_owed_not_settled(tmp_path, installs):
    """The left-core migrator placed a default plugin's tree but its enable was refused (its ``left-core.placed-*``
    marker); nobody enabled or disabled it since. The default pass retries it instead of recording that tree as
    an install the home already has, which would stop both installers retrying and leave the plugin off."""
    home = tmp_path / "home"
    (home / "plugins" / "accent-picker").mkdir(parents=True)
    lcm_homes._placed(home, "accent-picker").parent.mkdir(parents=True)
    lcm_homes._placed(home, "accent-picker").touch()

    assert default_plugins.install_defaults(home, entries=[_entry("accent-picker")])["installed"] == ["accent-picker"]
    assert installs == [(home, "accent-picker")]


def test_the_default_retry_enables_the_left_core_migrators_tree_in_place(tmp_path, monkeypatch):
    """Greptile: the left-core migrator placed Weixin (its install record names the catalog entry) but the
    enable was refused. The default pass resumes that install in place (the installer reuses a recorded, not
    enabled tree), never discarding it to refetch: the copy and anything local in it survive, also offline."""
    import json
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    home = tmp_path / "home"
    tree = home / "plugins" / "weixin"
    tree.mkdir(parents=True)
    (tree / "plugin.yaml").write_text("name: weixin\n", encoding="utf-8")
    (tree / "local.json").write_text("{}", encoding="utf-8")
    (home / "plugins" / ".install-metadata.json").write_text(json.dumps({"weixin": {"catalog": {"name": "weixin"}}}))
    lcm_homes._placed(home, "weixin").parent.mkdir(parents=True)
    lcm_homes._placed(home, "weixin").touch()
    discards: list = []

    def install_into(h, consent=None):
        def install(name, discard=None):
            discards.append(discard)
            if discard is not None:  # the real remove path, as the installer runs it
                from hermes_cli.plugins_cmd_remove import _remove_plugin_core
                from hermes_constants import reset_hermes_home_override, set_hermes_home_override
                token = set_hermes_home_override(h)
                try:
                    _remove_plugin_core(discard)
                finally:
                    reset_hermes_home_override(token)
            if (h / "plugins" / name).is_dir():
                return {"ok": True}  # the recorded, not enabled tree is enabled as it is
            return {"ok": False, "error": "fatal: unable to access 'https://github.com/'"}
        return install
    monkeypatch.setattr(lcm_migrate, "_install_into", install_into)

    assert default_plugins.install_defaults(home, entries=[_entry("weixin")])["installed"] == ["weixin"]
    assert discards == [None], "the migrator's placed tree was discarded before a refetch"
    assert (tree / "local.json").is_file()


@pytest.mark.parametrize("name", ["platforms/weixin", "weixin-platform"])
def test_a_core_era_disable_keeps_the_tree_the_left_core_migrator_could_not_enable(tmp_path, installs, name):
    """The same refused-enable tree, in a home whose ``plugins.disabled`` names Weixin by its core-era key: the
    user chose it off, so the default pass keeps that copy as it is (never discards it to retry a download)."""
    home = tmp_path / "home"
    (home / "plugins" / "weixin").mkdir(parents=True)
    (home / "config.yaml").write_text(f"plugins:\n  disabled: [{name}]\n", encoding="utf-8")
    lcm_homes._placed(home, "weixin").parent.mkdir(parents=True)
    lcm_homes._placed(home, "weixin").touch()

    assert default_plugins.install_defaults(home, entries=[_entry("weixin")])["installed"] == []
    assert installs == [] and (home / "plugins" / "weixin").is_dir()


def test_a_tree_the_left_core_migrator_placed_and_the_user_removed_stays_removed(tmp_path, installs):
    """Greptile: the left-core migrator placed weixin, its enable was refused (``left-core.placed-weixin``), and the
    user removed that copy. The default pass reads the missing tree as the user's removal, as it does for a tree
    its own failed attempt left, and installs nothing."""
    home = tmp_path / "home"
    home.mkdir()
    lcm_homes._placed(home, "weixin").parent.mkdir(parents=True)
    lcm_homes._placed(home, "weixin").touch()

    assert default_plugins.install_defaults(home, entries=[_entry("weixin")]) == {"installed": [], "owed": []}
    assert installs == []


def test_a_left_core_leftover_the_retry_removed_and_then_failed_stays_owed(tmp_path, monkeypatch):
    """The default pass discards a tree the left-core migrator left (no install record to resume from), then the
    refetch fails. That missing tree is ours, not the user's removal: the next pass tries again."""
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    home = tmp_path / "home"
    (home / "plugins" / "weixin").mkdir(parents=True)
    lcm_homes._placed(home, "weixin").parent.mkdir(parents=True)
    lcm_homes._placed(home, "weixin").touch()
    attempts: list[str] = []

    def install_into(h, consent=None):
        def install(name, discard=None):
            attempts.append(name)
            if discard is not None:
                import shutil
                shutil.rmtree(discard)
            return {"ok": False, "error": "fatal: unable to access 'https://github.com/'"}
        return install
    monkeypatch.setattr(lcm_migrate, "_install_into", install_into)
    entries = [_entry("weixin")]

    assert default_plugins.install_defaults(home, entries=entries)["owed"] == ["weixin"]
    assert not (home / "plugins" / "weixin").exists()
    assert default_plugins.install_defaults(home, entries=entries)["owed"] == ["weixin"]
    assert attempts == ["weixin"] * 2, "a tree we removed was read as the user's removal"


@pytest.mark.parametrize("listed", ["disabled", "enabled"])
@pytest.mark.parametrize("name", ["platforms/qqbot", "qqbot-platform"])
def test_a_core_era_choice_keeps_the_qqbot_tree_the_left_core_migrator_could_not_enable(tmp_path, installs, name, listed):
    """The same refused-enable tree, in a home whose ``plugins.disabled`` or ``plugins.enabled`` names QQ Bot by its
    core-era key (the loader honours both): the user chose, so the default pass keeps that copy as it is (never
    discards a working copy to retry a download that may fail)."""
    home = tmp_path / "home"
    (home / "plugins" / "qqbot").mkdir(parents=True)
    (home / "config.yaml").write_text(f"plugins:\n  {listed}: [{name}]\n", encoding="utf-8")
    lcm_homes._placed(home, "qqbot").parent.mkdir(parents=True)
    lcm_homes._placed(home, "qqbot").touch()

    assert default_plugins.install_defaults(home, entries=[_entry("qqbot")])["installed"] == []
    assert installs == [] and (home / "plugins" / "qqbot").is_dir()


@pytest.mark.parametrize("listed", ["disabled", "enabled"])
@pytest.mark.parametrize("name", ["platforms/feishu", "feishu-platform"])
def test_a_core_era_choice_keeps_the_tree_the_left_core_migrator_could_not_enable_feishu(tmp_path, installs, name, listed):
    """The same refused-enable tree, in a home whose ``plugins.disabled`` or ``plugins.enabled`` names Feishu by its
    core-era key (the loader honours both): the user chose, so the default pass keeps that copy as it is (never
    discards a working copy to retry a download that may fail)."""
    home = tmp_path / "home"
    (home / "plugins" / "feishu").mkdir(parents=True)
    (home / "config.yaml").write_text(f"plugins:\n  {listed}: [{name}]\n", encoding="utf-8")
    lcm_homes._placed(home, "feishu").parent.mkdir(parents=True)
    lcm_homes._placed(home, "feishu").touch()

    assert default_plugins.install_defaults(home, entries=[_entry("feishu")])["installed"] == []
    assert installs == [] and (home / "plugins" / "feishu").is_dir()


def test_default_is_installed_once_and_a_removal_sticks(tmp_path, installs):
    home = tmp_path / "home"
    home.mkdir()
    entries = [_entry("accent-picker")]

    assert default_plugins.install_defaults(home, entries=entries)["installed"] == ["accent-picker"]
    assert installs == [(home, "accent-picker")]

    (home / "plugins" / "accent-picker").rmdir()  # the user removes it
    assert default_plugins.install_defaults(home, entries=entries) == {"installed": [], "owed": []}
    assert installs == [(home, "accent-picker")], "a removed default came back"
    assert not (home / "plugins" / "accent-picker").exists()

    # A default added to the catalog later still reaches the home.
    entries.append(_entry("second"))
    assert default_plugins.install_defaults(home, entries=entries)["installed"] == ["second"]


def test_a_refused_enable_is_retried_until_the_user_decides(tmp_path, monkeypatch):
    """Co-authored with @BearHuddleston's review patch on #154858."""
    import json
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    home = tmp_path / "home"
    for name in ("kept-off", "by-hand"):  # disabled by the user; installed by hand with the enable declined
        (home / "plugins" / name).mkdir(parents=True)
    config = home / "config.yaml"
    config.write_text("plugins:\n  disabled: [kept-off]\n", encoding="utf-8")
    calls: list[str] = []

    def install_into(h, consent=None):
        def install(name, discard=None):
            calls.append(name)
            installed = name.removeprefix("hermes-")  # hermes-user-off installs as user-off, like hermes-memory-wiki
            (h / "plugins" / installed).mkdir(parents=True, exist_ok=True)  # the clone lands before the enable
            sidecar = h / "plugins" / ".install-metadata.json"
            rows = json.loads(sidecar.read_text()) if sidecar.exists() else {}
            sidecar.write_text(json.dumps({**rows, installed: {"catalog": {"name": name}}}))
            if calls.count(name) == 1:
                return {"ok": False, "error": "enable refused: dependency resolution failed"}
            return {"ok": True}
        return install
    monkeypatch.setattr(lcm_migrate, "_install_into", install_into)
    entries = [_entry(name) for name in ("kept-off", "by-hand", "accent-picker", "user-on", "hermes-user-off")]

    # An older install record (top-level catalog_name) under another dir name, disabled by the user.
    (home / "plugins" / "legacy-dir").mkdir()
    (home / "plugins" / ".install-metadata.json").write_text(json.dumps({"legacy-dir": {"catalog_name": "hermes-legacy"}}))
    config.write_text("plugins:\n  disabled: [kept-off, legacy-dir]\n", encoding="utf-8")
    entries.append(_entry("hermes-legacy"))

    first = default_plugins.install_defaults(home, entries=entries)
    assert first["owed"] == ["accent-picker", "user-on", "hermes-user-off"]
    # The user settles two of the leftover trees by hand before the next attempt (by their installed names).
    config.write_text("plugins:\n  enabled: [user-on]\n  disabled: [kept-off, user-off]\n", encoding="utf-8")
    assert default_plugins.install_defaults(home, entries=entries) == {"installed": ["accent-picker"], "owed": []}
    assert calls == ["accent-picker", "user-on", "hermes-user-off", "accent-picker"], "retried the wrong trees"
    assert default_plugins.install_defaults(home, entries=entries) == {"installed": [], "owed": []}

    # A tree a refused enable left, which the user then removes, is their removal: never reinstalled.
    entries.append(_entry("removed"))
    assert default_plugins.install_defaults(home, entries=entries)["owed"] == ["removed"]
    (home / "plugins" / "removed").rmdir()
    assert default_plugins.install_defaults(home, entries=entries) == {"installed": [], "owed": []}
    assert calls.count("removed") == 1, "a removed leftover came back"


def test_a_home_that_turned_lazy_installs_off_fetches_nothing(tmp_path, installs):
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("security:\n  allow_lazy_installs: false\n", encoding="utf-8")
    assert default_plugins.install_defaults(home, entries=[_entry("accent-picker")])["skipped"] == "lazy-installs-disabled"
    assert installs == []


def test_an_owed_boot_step_stays_owed_until_it_succeeds(tmp_path, monkeypatch):
    """An owed step that raises on a retry is still owed; only a success clears it."""
    from hermes_cli import boot_bootstrap, post_update
    monkeypatch.setattr(boot_bootstrap, "current_install_identity", lambda root: "a" * 40)
    script = iter([{"ok": True, "owed": True}, OSError("profiles dir unreadable"), {"ok": True}])

    def step():
        outcome = next(script)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
    monkeypatch.setattr(post_update, "BOOT_HOME_STEPS", (("install_default_plugins", step),))
    root = tmp_path / "install"

    def boot():
        return boot_bootstrap.run_boot_bootstrap(root)["home"]

    assert boot()["install_default_plugins"]["owed"]
    assert boot()["install_default_plugins"]["owed"], "a retry that raised cleared the debt"
    assert boot()["install_default_plugins"] == {"ok": True}
    assert boot() == "skipped"


def test_only_official_and_verified_entries_can_be_default():
    import importlib.util
    path = Path(__file__).resolve().parents[2] / "scripts" / "validate_plugin_catalog.py"
    spec = importlib.util.spec_from_file_location("validate_plugin_catalog", path)
    validator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validator)

    assert _entry("o").default and _entry("v", tier="verified").default
    assert _entry("c", tier="community").default is False
    errors, _ = validator.validate_entry({"name": "c", "repo": "https://github.com/a/b", "sha": "a" * 40,
                                          "description": "d", "maintainer": "m", "tier": "community",
                                          "default": True})
    assert any("default" in error for error in errors)


def test_a_new_home_or_a_failed_pass_unsettles_the_revision(tmp_path, monkeypatch):
    """@BearHuddleston's review patch on #154858."""
    import subprocess

    import hermes_cli.plugin_catalog
    import pm.plugins_state
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    monkeypatch.setattr(default_plugins, "_identity", lambda: "rev-1")
    live: list = [None]  # the live catalog is unreadable until the first pass
    monkeypatch.setattr(hermes_cli.plugin_catalog, "fetch_live_catalog", lambda **kwargs: live[0])
    entries = [_entry("accent-picker")]
    monkeypatch.setattr(default_plugins, "default_entries", lambda: list(entries))
    homes = [tmp_path / "home"]
    monkeypatch.setattr(pm.plugins_state, "dependency_homes", lambda: list(homes))
    online = [True]

    def install_into(home, consent=None):
        def install(name, discard=None):
            if not online[0]:
                raise OSError("fatal: unable to access 'https://github.com/'")
            (home / "plugins" / name).mkdir(parents=True, exist_ok=True)
            return {"ok": True}
        return install
    monkeypatch.setattr(lcm_migrate, "_install_into", install_into)
    children: list = []

    def fake_popen(argv, **kwargs):
        children.append(argv)
        return SimpleNamespace(pid=0, wait=lambda: 0)  # spawn_install hands the child to a reaper thread

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    # Offline: the in-tree default installs, but the pass stays owed until the live catalog is read.
    assert default_plugins.install_and_record(wait=1.0)["owed"] == ["live catalog"]
    assert default_plugins.step_install_default_plugins().get("owed")
    live[0] = {"entries": [{"name": "accent-picker"}]}  # the published doc is read
    default_plugins.install_and_record(wait=1.0)
    assert default_plugins.step_install_default_plugins() == {"ok": True}  # settled for this revision
    # A profile is created; its first boot runs before the detached install finishes.
    homes.append(tmp_path / "work")
    assert default_plugins.spawn_install(homes[-1]) and len(children) == 1
    assert default_plugins.step_install_default_plugins().get("owed"), "the new profile's boot closed early"

    default_plugins.install_and_record(wait=1.0)  # the child installs it: settled again
    assert default_plugins.step_install_default_plugins() == {"ok": True}
    entries.append(_entry("second"))  # a later foreground pass fails (an update's tail, offline)
    online[0] = False
    assert default_plugins.install_and_record(wait=1.0)["owed"] == ["second", "second"]
    assert default_plugins.step_install_default_plugins().get("owed"), "a failed pass left the revision settled"


def test_default_entries_keep_the_tier_and_platform_rules(monkeypatch):
    import dataclasses

    import hermes_cli.plugin_catalog as catalog
    from hermes_platform.host.facts import os_family
    elsewhere = "linux" if os_family() == "win32" else "windows"
    entries = [_entry("here"), dataclasses.replace(_entry("merged"), tier="community"),
               dataclasses.replace(_entry("elsewhere"), platforms=[elsewhere])]
    monkeypatch.setattr(catalog, "load_catalog_live", lambda: entries)
    assert [entry.name for entry in default_plugins.default_entries()] == ["here"]


def test_default_install_skips_a_bundled_model_provider(tmp_path, monkeypatch):
    import dataclasses

    import hermes_cli.plugin_catalog as catalog
    entries = [dataclasses.replace(_entry(name), category="models") for name in ("google", "other")]
    monkeypatch.setattr(catalog, "load_catalog_live", lambda: entries)
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(tmp_path))
    provider = tmp_path / "model-providers" / "google" / "__init__.py"
    provider.parent.mkdir(parents=True)
    provider.touch()
    assert [entry.name for entry in default_plugins.default_entries()] == ["other"]
    provider.unlink()
    assert default_plugins.default_entries() == entries


def test_a_platform_core_still_bundles_is_not_a_default_until_core_drops_it(tmp_path, monkeypatch):
    """Its plugin stands down on such a core, so a default install would only fetch an inert copy."""
    import dataclasses

    import hermes_cli.plugin_catalog as catalog
    from hermes_cli import plugins
    bundled = tmp_path / "plugins" / "platforms" / "weixin"
    bundled.mkdir(parents=True)
    (bundled / "__init__.py").write_text("", encoding="utf-8")
    entries = [dataclasses.replace(_entry("weixin"), category="platform"),
               dataclasses.replace(_entry("brand-new-chat"), category="platform"), _entry("tools")]
    monkeypatch.setattr(catalog, "load_catalog_live", lambda: entries)
    monkeypatch.setattr(plugins, "get_bundled_plugins_dir", lambda: tmp_path / "plugins")
    assert [entry.name for entry in default_plugins.default_entries()] == ["brand-new-chat", "tools"]
    (bundled / "__init__.py").unlink()  # the release that drops Weixin from core (a stray __pycache__ may stay)
    assert [entry.name for entry in default_plugins.default_entries()] == ["weixin", "brand-new-chat", "tools"]


def test_an_unreadable_config_keeps_the_home_owed_and_a_repinned_leftover_is_replaced(tmp_path, monkeypatch):
    """The leftover is replaced by removing that dir, never by forcing over the destination (Greptile)."""
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    home = tmp_path / "home"
    home.mkdir()
    config = home / "config.yaml"
    config.write_text("security: [unclosed\n", encoding="utf-8")
    calls: list[tuple] = []

    def install_into(h, consent=None):
        def install(name, discard=None):
            calls.append(name)
            if discard is not None:
                discard.rmdir()
            target = h / "plugins" / name
            if target.exists():
                return {"ok": False, "error": f"Plugin '{name}' already exists."}
            target.mkdir(parents=True, exist_ok=True)
            return {"ok": len(calls) > 1, "error": "enable refused: dependency resolution failed"}
        return install
    monkeypatch.setattr(lcm_migrate, "_install_into", install_into)
    import dataclasses
    entry = _entry("accent-picker")

    # Fetch nothing, but stay owed: a repaired file is picked up later (unlike allow_lazy_installs: false).
    assert default_plugins.install_defaults(home, entries=[entry]) == {"installed": [], "owed": [str(home)]}
    assert calls == []
    config.write_text("model: {}\n", encoding="utf-8")
    assert default_plugins.install_defaults(home, entries=[entry])["owed"] == ["accent-picker"]  # enable refused
    # The catalog re-pins before the retry: the leftover tree is replaced at the new pin.
    repinned = dataclasses.replace(entry, sha="b" * 40)
    assert default_plugins.install_defaults(home, entries=[repinned])["installed"] == ["accent-picker"]
    assert calls == ["accent-picker", "accent-picker"]


def test_a_retry_that_removed_our_leftover_and_then_failed_stays_owed(tmp_path, monkeypatch):
    """Greptile: the retry removes the leftover with the real remove path, then the install fails before
    publishing (offline). The missing tree is ours, not the user's removal: the next pass tries again."""
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    home = tmp_path / "home"
    home.mkdir()
    attempts: list[str] = []

    def install_into(h, consent=None):
        def install(name, discard=None):
            attempts.append(name)
            if discard is not None:  # the real remove path, as the installer runs it
                from hermes_cli.plugins_cmd_remove import _remove_plugin_core
                from hermes_constants import reset_hermes_home_override, set_hermes_home_override
                token = set_hermes_home_override(h)
                try:
                    _remove_plugin_core(discard)
                finally:
                    reset_hermes_home_override(token)
            if len(attempts) == 1:  # the clone lands, then the enable is refused
                (h / "plugins" / name).mkdir(parents=True)
                (h / "plugins" / name / "plugin.yaml").write_text(f"name: {name}\n", encoding="utf-8")
                return {"ok": False, "error": "enable refused: dependency resolution failed"}
            return {"ok": False, "error": "fatal: unable to access 'https://github.com/'"}
        return install
    monkeypatch.setattr(lcm_migrate, "_install_into", install_into)
    entries = [_entry("accent-picker")]

    assert default_plugins.install_defaults(home, entries=entries)["owed"] == ["accent-picker"]
    assert default_plugins.install_defaults(home, entries=entries)["owed"] == ["accent-picker"]
    assert not (home / "plugins" / "accent-picker").exists()  # the retry removed our leftover
    assert default_plugins.install_defaults(home, entries=entries)["owed"] == ["accent-picker"]
    assert attempts == ["accent-picker"] * 3, "a tree we removed was read as the user's removal"


@pytest.mark.parametrize("running, is_default", [("0.23.6", True), ("0.24.0", True), ("0.23.5", False),
                                                 ("unknown", True)])
def test_a_version_spec_default_is_a_default_only_on_the_hermes_it_names(monkeypatch, running, is_default):
    """``default: ">=0.23.6"``: a plugin that becomes a default on the first release without its core copy. Cores
    before this field read only ``default: true``, so they skip it too (the reason the field is a spec, not a second
    key those cores would ignore). The verdict is requires_hermes's: an unknown version (a local build) passes."""
    from hermes_cli import plugins_manifest
    monkeypatch.setattr(plugins_manifest, "running_hermes_version", lambda: running)
    entry = entry_from_mapping({"name": "weixin", "repo": "https://github.com/NousResearch/hermes-official-plugins",
                                "sha": "a" * 40, "description": "d", "maintainer": "NousResearch",
                                "tier": "official", "default": ">=0.23.6"}, "weixin")
    assert entry.default is is_default
    assert default_plugins._filter_defaults([entry]) == ([entry] if is_default else [])


def test_the_validator_takes_a_version_spec_default_and_refuses_any_other_string():
    import importlib.util
    path = Path(__file__).resolve().parents[2] / "scripts" / "validate_plugin_catalog.py"
    spec = importlib.util.spec_from_file_location("validate_plugin_catalog", path)
    validator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validator)
    base = {"name": "o", "repo": "https://github.com/a/b", "sha": "a" * 40, "description": "d", "maintainer": "m",
            "tier": "official"}

    assert validator.validate_entry({**base, "default": ">=0.23.6"})[0] == []
    assert any("default" in error for error in validator.validate_entry({**base, "default": "soon"})[0])
    assert any("default" in error for error in validator.validate_entry({**base, "tier": "community",
                                                                          "default": ">=0.23.6"})[0])
    assert entry_from_mapping({**base, "default": "soon"}, "o").default is False
    # The catalog CI's default-plugin venv-rebuild lint runs on a spec default too.
    fields_path = Path(__file__).resolve().parents[2] / "scripts" / "ci" / "catalog_entry_fields.py"
    fields_spec = importlib.util.spec_from_file_location("catalog_entry_fields", fields_path)
    fields = importlib.util.module_from_spec(fields_spec)
    fields_spec.loader.exec_module(fields)
    assert fields.source_fields({**base, "default": ">=0.23.6"})["DEFAULT"] == "true"


def test_pass_in_flight_is_false_while_this_process_holds_installer_lock(tmp_path, monkeypatch):
    """This process's own installer_lock never looks like another process's pass, even before reading the file."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    with default_plugins.installer_lock(5):
        assert default_plugins._pass_in_flight(home) is False
        waited: list[bool] = []
        assert default_plugins.wait_out_other_pass(1, on_wait=lambda: waited.append(True)) is True
        assert waited == []


@pytest.mark.platforms("windows")
def test_windows_wait_out_other_pass_waits_for_mandatory_byte_lock(tmp_path, monkeypatch):
    """On Windows, msvcrt byte-0 locking denies read_text() from another process (ERROR_LOCK_VIOLATION = 33).
    _pass_in_flight and wait_out_other_pass must still detect the live holder and wait until it releases."""
    import os
    import subprocess
    import sys

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    release = tmp_path / "release"
    checkout = Path(__file__).resolve().parents[2]
    child = subprocess.Popen(
        [sys.executable, "-I", "-B", "-c", (
            f"import sys, time; from pathlib import Path; sys.path.insert(0, {str(checkout)!r})\n"
            "from hermes_cli.default_plugins import installer_lock\n"
            "with installer_lock(30):\n"
            "    print('LOCKED', flush=True)\n"
            "    deadline = time.monotonic() + 10\n"
            f"    while not Path({str(release)!r}).exists() and time.monotonic() < deadline:\n"
            "        time.sleep(0.02)\n"
        )],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env={**os.environ, "HERMES_HOME": str(home)},
    )
    try:
        assert child.stdout.readline().strip() == "LOCKED", child.stderr.read()
        assert default_plugins._pass_in_flight(home) is True
        waited: list[bool] = []
        assert default_plugins.wait_out_other_pass(10, on_wait=lambda: (waited.append(True), release.touch())) is True
        assert waited == [True]
        assert child.wait(10) == 0
    finally:
        if child.poll() is None:
            child.kill()
        child.communicate(timeout=10)
