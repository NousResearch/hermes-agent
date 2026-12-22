"""An old name a manifest declares names the plugin in ``plugins.enabled`` / ``plugins.disabled``, in every reader.

Real manifests in a temp home and a temp bundled dir, read through the real discovery, gate and commands.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from pathlib import Path

import hermes_yaml as yaml
import pytest

from hermes_cli import plugin_identity, plugins_cmd, plugins_discovery
from hermes_cli.config import load_config, save_config
from hermes_cli.plugin_identity import installed_trees
from hermes_cli.plugins import PluginManager
from hermes_cli.plugins_cmd_remove import _remove_user_plugin
from hermes_cli.plugins_discovery import (
    alias_entry_notices, alias_scope, collect_directory_manifests, gate_manifest, resolve_manifest_winners,
)


@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    home = tmp_path / "home"
    (home / "plugins").mkdir(parents=True)
    (tmp_path / "bundled").mkdir()
    (tmp_path / "cwd").mkdir()
    monkeypatch.chdir(tmp_path / "cwd")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(tmp_path / "bundled"))
    monkeypatch.setattr(plugins_discovery, "_warned_alias_entries", set())
    monkeypatch.setattr("pm.plugins_state._profiles_root", lambda: tmp_path / "no-profiles")
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: home)

    def admit(enabled, disabled, **_kwargs):
        _lists(home, sorted(enabled), sorted(disabled))

    monkeypatch.setattr("hermes_cli.plugins_admission.admit_plugin_set_change", admit)
    _lists(home)
    return home


def _lists(home: Path, enabled=(), disabled=(), **plugins) -> None:
    (home / "config.yaml").write_text(
        yaml.safe_dump({"plugins": {"enabled": list(enabled), "disabled": list(disabled), **plugins}}), encoding="utf-8")


def _saved() -> tuple[set, set]:
    plugins = load_config().get("plugins") or {}
    return set(plugins.get("enabled") or []), set(plugins.get("disabled") or [])


def _plugin(root: Path, rel: str, name: str, *names: str, body: str = "def register(ctx):\n    pass\n", **manifest) -> Path:
    tree = root / rel
    tree.mkdir(parents=True)
    aliases = {"aliases": {"names": list(names)}} if names else {}
    (tree / "plugin.yaml").write_text(yaml.safe_dump({"name": name, **aliases, **manifest}), encoding="utf-8")
    (tree / "__init__.py").write_text(body, encoding="utf-8")
    return tree


def _pip_plugin(root: Path, monkeypatch, name: str) -> None:
    """An installed distribution with the plugin entry point *name*."""
    info = root / "site" / "pipmod-1.0.dist-info"
    info.mkdir(parents=True)
    (root / "site" / "pipmod.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: pipmod\nVersion: 1.0\n", encoding="utf-8")
    (info / "entry_points.txt").write_text(f"[hermes_agent.plugins]\n{name} = pipmod\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(root / "site"))


def _loaded() -> dict:
    """Registry key -> (enabled, error) after a real discovery."""
    manager = PluginManager()
    manager.discover_and_load()
    try:
        return {key: (plugin.enabled, plugin.error) for key, plugin in manager._plugins.items()}
    finally:
        manager.unload()


def _status(key: str) -> str:
    [row] = [row for row in plugins_cmd._discover_all_plugins() if row[5] == key]
    return plugins_cmd._plugin_status(row[0], *_saved(), key=key, source=row[3], dir_path=row[4])


def _gates(home: Path, enabled=(), disabled=()) -> dict[str, str]:
    """Registry key -> the loader's action, ``disabled`` for one a list turns off."""
    winners = resolve_manifest_winners(collect_directory_manifests(home))
    scope = alias_scope(winners.values(), enabled, disabled)
    gates = {key: gate_manifest(m, set(disabled), set(enabled), frozenset(winners), scope.of(key))
             for key, m in winners.items()}
    return {key: "disabled" if "disabled" in (gate.error or "") else gate.action for key, gate in gates.items()}


def _notices(home: Path, enabled=(), disabled=()) -> list[str]:
    winners = resolve_manifest_winners(collect_directory_manifests(home))
    return alias_entry_notices(winners, alias_scope(winners.values(), enabled, disabled), disabled, enabled)


def _count_reads(monkeypatch) -> list[Path]:
    """Every tree whose names are read from now on."""
    read, real = [], plugin_identity._manifest_names
    monkeypatch.setattr(plugin_identity, "_manifest_names", lambda tree: read.append(tree) or real(tree))
    return read


# ── The loader ────────────────────────────────────────────────────────────────────────────────


def test_a_start_pays_for_old_names_only_when_a_list_holds_one(home, tmp_path, monkeypatch):
    _plugin(tmp_path / "bundled", "image_gen/fal", "fal-image", "fal", kind="backend")
    provider = _plugin(tmp_path / "bundled", "model-providers/acme", "acme", kind="model-provider")
    read = _count_reads(monkeypatch)
    assert _gates(home, enabled=["other"], disabled=["fal-image"]) == {"image_gen/fal": "disabled"}
    assert read == []
    assert _gates(home, enabled=["other"], disabled=["fal"]) == {"image_gen/fal": "disabled"}
    assert read == [provider.parent, provider]  # the loader has the manifest of the other one


def test_the_bundled_plugins_outside_the_general_sweep_are_the_same_read_alone_or_with_the_others(home, tmp_path):
    for rel in ("flat", "memory/m", "model-providers/acme", "web/exa", "computer_use"):
        _plugin(tmp_path / "bundled", rel, f"name-{Path(rel).name}", "old")
    alone = plugin_identity.bundled_own_discovery_trees()
    assert {tree.key for tree in alone} == {"memory/m", "model-providers/acme", "name-computer_use"}
    with plugin_identity.one_bundled_walk():
        assert plugin_identity.bundled_own_discovery_trees() == alone


@pytest.mark.parametrize("which", ["enabled", "disabled"])
def test_the_list_command_shows_the_status_the_loader_gives_an_old_name(home, tmp_path, capsys, monkeypatch, which):
    _plugin(home / "plugins", "a", "a", "old")
    _plugin(home / "plugins", "b", "b")
    _plugin(tmp_path / "bundled", "image_gen/fal", "fal-image", "fal", kind="backend")
    monkeypatch.setattr("hermes_cli.plugins_cmd_catalog.resolved_removed_entries", list)

    def listed() -> dict[str, str]:
        plugins_cmd.cmd_list(argparse.Namespace(json=True))
        return {row["name"]: row["status"] for row in json.loads(capsys.readouterr().out)}

    _lists(home, **{which: ["old", "fal"]})
    assert listed() == {"a": which, "b": "not enabled", "fal-image": which}
    read = _count_reads(monkeypatch)
    _lists(home, **{which: ["b"]})
    assert listed() == {"a": "not enabled", "b": which, "fal-image": "enabled"}
    assert tmp_path / "bundled" / "image_gen" not in read  # no walk of the bundled plugins


@pytest.mark.parametrize("isolation", ["in_process", pytest.param("host", marks=pytest.mark.platforms("posix"))])
def test_an_old_name_turns_the_plugin_on_and_off_in_both_isolation_modes(home, caplog, isolation):
    _plugin(home / "plugins", "new", "new", "old")
    _lists(home, ["old"], isolation=isolation)
    with caplog.at_level(logging.WARNING):
        for _ in range(2):  # a second discovery in the same process does not repeat the notice
            manager = PluginManager()
            manager.discover_and_load()
            try:
                assert manager._plugins["new"].enabled and manager._plugins["new"].error is None
            finally:
                manager.unload()
                if isolation == "host":
                    manager._plugin_host().shutdown()
    assert [r.message for r in caplog.records if "old name" in r.message] == [
        "plugins.enabled lists 'old', an old name of plugin new; use 'new'"]
    _lists(home, ["new"], ["old"], isolation=isolation)
    manager = PluginManager()
    manager.discover_and_load()
    assert not manager._plugins["new"].enabled


def test_a_wrong_declaration_is_reported_once_and_the_plugin_still_loads(home, caplog):
    (home / "plugins" / "p").mkdir()
    (home / "plugins" / "p" / "plugin.yaml").write_text("name: p\naliases: {names: [007, old]}\n", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
        for _ in range(3):
            [manifest] = collect_directory_manifests(home)
    assert manifest.aliases.names == ("old",)
    assert [r.getMessage() for r in caplog.records] == [
        'Plugin p: plugin.yaml: aliases.names 7 is a number, not text. Put it in quotes: "007" (ignored)']


@pytest.mark.parametrize("name, key", [("2048", 2048), ("on", True), ("''", "")])
def test_a_plugin_whose_name_is_not_text_stays_as_inert_as_without_old_names(home, capsys, name, key):
    from pm.workspace import enabled_plugin_entries
    _plugin(home / "plugins", "good", "good")
    tree = _plugin(home / "plugins", "p", "p")
    enabled = ["old", "2048", "good"]
    _lists(home, enabled)
    (tree / "plugin.yaml").write_text(f"name: {name}\n", encoding="utf-8")
    without = _loaded()
    (tree / "plugin.yaml").write_text(f"name: {name}\naliases: {{names: ['2048', old]}}\n", encoding="utf-8")
    assert _loaded() == without
    assert without["good"] == (True, None) and without[key][0] is False
    assert (tree, "old") not in [(plugin_dir, entry) for _home, entry, plugin_dir in enabled_plugin_entries()]
    for command in (plugins_cmd.cmd_enable, plugins_cmd.cmd_show):
        with pytest.raises(SystemExit):
            command("old")
        assert "No plugin named 'old'" in capsys.readouterr().out
    assert _saved() == (set(enabled), set())


def test_config_keys_and_a_platform_retry_follow_the_gate(home):
    from hermes_cli.config_runtime_keys import plugin_declared_config_keys
    _plugin(home / "plugins", "chat", "chat-platform", "chat-old", kind="platform", config_keys=["memory.chat_probe"],
            body="def register(ctx):\n    raise RuntimeError('no')\n")
    _lists(home, ["chat-old"])
    assert plugin_declared_config_keys() == {"memory.chat_probe"}
    manager = PluginManager()
    manager.discover_and_load()
    try:
        [key] = manager._plugins
        failed = manager._plugins[key]
        failed.enabled, failed.error = False, "RuntimeError: no"
        platform = manager._platform_name_from_manifest(failed.manifest)
        assert manager.rearm_failed_platform(platform)
        _lists(home, ["chat-platform"], ["chat-old"])
        assert not manager.rearm_failed_platform(platform) and plugin_declared_config_keys() == set()
    finally:
        manager.unload()


def test_a_portable_package_declares_its_old_names_under_the_hermes_extension(home):
    from hermes_cli.agent_plugins import PLUGIN_SCHEMA_V1
    tree = home / "plugins" / "foo-bar"
    tree.mkdir()
    (tree / "plugin.json").write_text(json.dumps({
        "$schema": PLUGIN_SCHEMA_V1, "name": "foo-bar",
        "extensions": {"com.nousresearch.hermes": {"aliases": {"names": ["foo.bar"]}}}}), encoding="utf-8")
    (tree / "mcp.json").write_text(json.dumps({
        "$schema": "https://agent-plugins.org/schemas/1.0.0/mcp.schema.json",
        "mcpServers": {"probe": {"type": "stdio", "command": "probe"}}}), encoding="utf-8")
    assert _gates(home, ["foo.bar"]) == {"foo-bar": "load"}
    assert installed_trees(home / "plugins")[tree].allow == {"foo-bar", "foo.bar"}
    probe = PluginManager().has_enabled_portable_mcp
    assert probe({"plugins": {"enabled": ["foo.bar"]}})
    assert not probe({"plugins": {"enabled": ["foo-bar"], "disabled": ["foo.bar"]}})
    assert not probe({"plugins": {"enabled": ["foo"]}})
    _plugin(home / "plugins", "other", "other", "foo.bar")  # now the old name could mean two plugins
    assert not probe({"plugins": {"enabled": ["foo.bar"]}}) and probe({"plugins": {"enabled": ["foo-bar"]}})


def test_a_name_another_plugin_has_turns_on_only_that_plugin_and_off_both(home):
    _plugin(home / "plugins", "google-meet", "google-meet")  # core shipped it as ``google_meet``
    _plugin(home / "plugins", "m", "m", "google_meet")
    assert _gates(home, ["google_meet"]) == {"google-meet": "load", "m": "placeholder"}
    assert _gates(home, ["google-meet", "m"], ["google_meet"]) == {"google-meet": "disabled", "m": "disabled"}
    assert _notices(home, ["google_meet"], ["google_meet"]) == []  # the entry still means google-meet


def test_a_registry_key_never_means_the_plugin_that_lists_it_as_an_old_name(home):
    _plugin(home / "plugins", "x", "x")
    _plugin(home / "plugins", "b", "b", "x")
    assert _gates(home, ["x"]) == {"b": "placeholder", "x": "load"}
    assert _gates(home, ["b", "x"], ["x"]) == {"b": "load", "x": "disabled"}
    assert _notices(home, ["x"], ["x"]) == []


def test_an_old_name_of_two_plugins_turns_neither_on_and_both_off(home):
    _plugin(home / "plugins", "a", "a", "old")
    _plugin(home / "plugins", "team/b", "b", "old")
    assert _gates(home, ["old"]) == {"a": "placeholder", "team/b": "placeholder"}
    assert _gates(home, ["a", "team/b"], ["old"]) == {"a": "disabled", "team/b": "disabled"}
    assert _notices(home, ["old"]) == [
        "plugins.enabled lists 'old', an old name of a and team/b, so it turns on neither. "
        "Use the name of the one you mean: 'a' or 'team/b'"]
    assert _notices(home, [], ["old"]) == [
        "plugins.disabled lists 'old', an old name of a and team/b; it keeps them off. "
        "To turn off only one, use 'a' or 'team/b'"]
    assert _notices(home, ["old", "a", "team/b"]) == []  # both are on: nothing waits for the entry


def test_a_shared_old_name_in_both_lists_is_reported_as_the_contradiction_it_is(home):
    _plugin(home / "plugins", "a", "a", "x")
    _plugin(home / "plugins", "b", "b", "x")
    _lists(home, ["x"], ["x"])
    assert sorted(plugins_discovery.plugins_in_both_lists()) == ["a", "b"]


@pytest.mark.parametrize("rel, name", [("team/p", "q"), ("folder", "team/p")])
def test_the_last_part_of_a_key_is_not_given_to_another_plugin(home, rel, name):
    """The commands take ``p`` for ``team/p``, also where the folder has another name."""
    _plugin(home / "plugins", rel, name)
    _plugin(home / "plugins", "b", "b", "p")
    assert _gates(home, ["p"]) == {"b": "placeholder", "team/p": "placeholder"}
    assert _gates(home, ["b"], ["p"])["b"] == "disabled"


def test_a_plugin_that_lists_the_removed_relay_name_as_an_old_name_loads(home):
    _plugin(home / "plugins", "new", "new", "nemo_relay")
    _lists(home, ["new"])
    assert _loaded() == {"new": (True, None)}


def test_a_disable_that_also_names_another_plugin_is_not_advised_away(home):
    _plugin(home / "plugins", "team/p", "x")
    _plugin(home / "plugins", "b", "b", "x")
    assert _gates(home, ["team/p", "b"], ["x"]) == {"b": "disabled", "team/p": "disabled"}
    assert _notices(home, ["team/p", "b"], ["x"]) == []


def test_two_bundled_backends_that_share_an_old_name_behave_as_when_they_shared_the_name(home, tmp_path):
    """Lists x own ``fal`` plugin: before, both manifests say ``name: fal``; after, each has a name of its own
    and the old one as an alias. The verdicts are the same in every configuration."""
    lists = [(), ("fal",), ("image_gen/fal",), ("video_gen/fal", "other")]
    own_copies = [None, "fal"]
    verdicts = {}
    for renamed in (False, True):
        for own in own_copies:
            case = tmp_path / f"case-{renamed}-{own}"
            bundled = case / "bundled"
            for kind in ("image", "video"):
                _plugin(bundled, f"{kind}_gen/fal", f"fal-{kind}" if renamed else "fal", *(["fal"] if renamed else []),
                        kind="backend")
            _plugin(case / "home" / "plugins", "other", "other")
            if own:
                _plugin(case / "home" / "plugins", own, own)
            with pytest.MonkeyPatch.context() as patch:
                patch.setenv("HERMES_BUNDLED_PLUGINS", str(bundled))
                for enabled, disabled in itertools.product(lists, lists):
                    verdicts[renamed, own, enabled, disabled] = _gates(case / "home", enabled, disabled)
                if renamed and own is None:
                    assert _notices(case / "home", ["fal"]) == []  # both load without the list
                    [notice] = _notices(case / "home", [], ["fal"])
                    assert "it keeps them off" in notice
    for (renamed, *case), verdict in verdicts.items():
        assert verdict == verdicts[(False, *case)], case
    only_own = verdicts[True, "fal", (), ("fal",)]
    assert only_own["fal"] == "disabled" and only_own["image_gen/fal"] == only_own["video_gen/fal"] == "load_now"


# ── PM ────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("rel, name, aliases", [("team/b", "x", ()), ("b", "b", ("x",))])
def test_the_known_difference_between_pm_and_the_loader_is_the_same_for_a_name_and_an_old_name(
        home, tmp_path, monkeypatch, rel, name, aliases):
    """PM does not know project plugins, so a project plugin's key still names a user plugin for PM."""
    from pm.workspace import enabled_plugin_entries
    monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")
    tree = _plugin(home / "plugins", rel, name, *aliases)
    _plugin(tmp_path / "cwd" / ".hermes" / "plugins", "x", "x")
    for enabled, disabled, loader, selected in (
        ([rel], ["x"], "load", False),
        (["x"], [], "placeholder", True),
        ([rel], [], "load", True),
        ([], ["x"], "placeholder", False),
    ):
        _lists(home, enabled, disabled)
        assert _gates(home, enabled, disabled)[rel] == loader
        assert (tree in [plugin_dir for _home, _name, plugin_dir in enabled_plugin_entries()]) == selected


@pytest.mark.parametrize("rel", ["model-providers/prov", "prov"])
def test_a_model_provider_disabled_by_an_old_name_is_off_for_providers_and_pm(home, rel):
    from pm.plugins_state import enabled_selection, is_active_model_provider_dir
    from providers import _plugin_disabled
    tree = _plugin(home / "plugins", rel, "prov-new", "prov-old", kind="model-provider")
    assert not _plugin_disabled(tree) and tree in [t for _n, t in enabled_selection().get(home / "plugins", [])]
    assert is_active_model_provider_dir(tree, tree)
    _lists(home, [], ["prov-old"])
    assert _plugin_disabled(tree) and enabled_selection() == {}
    assert not is_active_model_provider_dir(tree, tree)


def test_a_staged_model_provider_is_judged_by_the_old_names_it_brings(home, tmp_path):
    from pm.plugins_state import is_active_model_provider_dir
    installed = _plugin(home / "plugins", "prov", "prov", kind="model-provider")
    staged = _plugin(tmp_path, "staged", "prov", "prov-old", kind="model-provider")
    _lists(home, [], ["prov-old"])
    assert is_active_model_provider_dir(installed, installed)
    assert not is_active_model_provider_dir(staged, installed)
    assert not is_active_model_provider_dir(staged, home / "plugins" / "not-there-yet")


def test_a_memory_provider_disabled_by_an_old_name_is_no_dependency_member(home):
    from pm.plugins_state import _provider_from_config
    _plugin(home / "plugins", "mem", "mem", "mem-old")
    config = {"memory": {"provider": "mem"}, "plugins": {"disabled": ["mem-old"]}}
    assert _provider_from_config(home, config) is None
    assert _provider_from_config(home, {**config, "plugins": {"disabled": ["other"]}}) == "mem"


def test_an_eviction_keeps_a_plugin_on_that_only_its_old_name_shares(home):
    """Evicting ``b`` drops its own old name from ``plugins.enabled`` and leaves the entry another plugin has."""
    from pm.plugin_eviction import PluginEviction
    from pm.workspace import enabled_plugin_entries
    evicted = _plugin(home / "plugins", "b", "b", "b-old", "google_meet")
    _plugin(home / "plugins", "google-meet", "google-meet")
    _lists(home, ["b-old", "google_meet"])
    edit = PluginEviction(enabled_plugin_entries(), {evicted.resolve(): "fixture"}, configs=())
    plugins = yaml.safe_load(edit.edits[0][2].decode("utf-8"))["plugins"]
    assert plugins["enabled"] == ["google_meet"] and plugins["disabled"] == ["b"]
    assert plugins["disabled_by_update"]["b"]["enabled"] is True
    assert _gates(home, plugins["enabled"], plugins["disabled"]) == {"b": "disabled", "google-meet": "load"}
    # Fitting again, it comes back even where a list still turns it off by the old name.
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {**plugins, "disabled": ["b", "b-old"]}}), encoding="utf-8")
    back = PluginEviction([], {}, [(home / "plugins", "b", evicted)], configs=())
    plugins = yaml.safe_load(back.edits[0][2].decode("utf-8"))["plugins"]
    assert plugins["enabled"] == ["google_meet", "b"] and not plugins.get("disabled")


# ── Category loaders ──────────────────────────────────────────────────────────────────────────


def test_the_category_loaders_take_an_old_name_by_the_same_verdict(home):
    from plugins.plugin_loader import read_plugin_choice
    a = _plugin(home / "plugins", "mem-a", "a", "shared", "a-old")
    b = _plugin(home / "plugins", "mem-b", "b", "shared")
    _lists(home, ["shared"])
    choice = read_plugin_choice()
    assert not choice.allows_import(a, "mem-a") and not choice.allows_import(b, "mem-b")
    _lists(home, ["mem-a", "mem-b"], ["shared"])
    choice = read_plugin_choice()
    assert choice.is_disabled(a, "mem-a") and choice.is_disabled(b, "mem-b") and not choice.allows_import(a, "mem-a")
    _lists(home, ["a-old"])
    choice = read_plugin_choice()
    assert choice.allows_import(a, "mem-a") and not choice.allows_import(b, "mem-b")


def test_a_folder_name_only_the_category_loader_knows_is_not_given_to_another_plugin(home):
    from plugins.plugin_loader import read_plugin_choice
    provider = _plugin(home / "plugins", "foo", "a")
    other = _plugin(home / "plugins", "b", "b", "foo")
    _lists(home, ["foo"])
    assert "foo" not in installed_trees(home / "plugins")[other].allow
    assert _gates(home, ["foo"]) == {"a": "placeholder", "b": "placeholder"}
    choice = read_plugin_choice()
    assert choice.allows_import(provider, "foo") and not choice.allows_import(other, "b")


# ── Dashboard, catalog and pack readers ───────────────────────────────────────────────────────


def _dashboard(tree: Path, name: str) -> None:
    (tree / "dashboard").mkdir()
    (tree / "dashboard" / "manifest.json").write_text(json.dumps({"name": name, "label": name, "entry": "x.js"}),
                                                      encoding="utf-8")


def test_the_dashboard_backend_follows_an_old_name_and_no_tab_is_hidden_by_one(home, tmp_path):
    from hermes_cli.web_server_dashboard import _discover_dashboard_plugins, _plugin_api_mount_skip_reason
    _dashboard(_plugin(home / "plugins", "a", "a", "a-old", "tab"), "a")
    _dashboard(_plugin(home / "plugins", "other", "other"), "tab")  # its tab has the name ``a`` lists as old
    _dashboard(_plugin(tmp_path / "bundled", "core", "core", "core-old"), "core")
    found = {p["name"]: p for p in _discover_dashboard_plugins(
        [(home / "plugins", "user"), (tmp_path / "bundled", "bundled")])}
    assert set(found) == {"a", "tab", "core"}

    def off(name, enabled=(), disabled=()):
        return _plugin_api_mount_skip_reason(found[name], set(enabled), set(disabled))
    assert off("a", ["a-old"]) is None and off("a", ["a"], ["a-old"]) == "explicitly disabled"
    assert off("tab", ["tab"]) is None and off("a", ["tab"]) == "not in plugins.enabled"
    assert off("a", ["a"], ["tab"]) == off("tab", ["other"], ["tab"]) == "explicitly disabled"
    assert off("core") is None and off("core", [], ["core-old"]) == "explicitly disabled"


def test_a_platform_disabled_by_an_old_name_does_not_serve_its_credentials(home):
    from hermes_cli.catalog_platforms import _served_env
    _plugin(home / "plugins", "chat", "chat", "chat-old", kind="platform", requires_env=["CHAT_TOKEN"])
    assert _served_env(home) == {"CHAT_TOKEN"}
    _lists(home, [], ["chat-old"])
    assert _served_env(home) == set()


def _record(home: Path, folder: str, catalog_name: str) -> None:
    (home / "plugins" / ".install-metadata.json").write_text(json.dumps({folder: {
        "source": f"https://github.com/o/{folder}", "revision": "a" * 40,
        "catalog": {"name": catalog_name, "sha": "a" * 40, "tier": "community", "repo": f"https://github.com/o/{folder}"},
    }}), encoding="utf-8")


def test_installed_and_enabled_checks_accept_an_old_name(home):
    from hermes_cli.catalog_platform_listing import installed_catalog_names
    from hermes_cli.plugin_packs import export_pack
    from hermes_cli.plugins_cmd_install import _catalog_install_on_disk
    tree = _plugin(home / "plugins", "chat", "chat", "chat-old")
    _record(home, "chat", "chat-entry")
    assert installed_catalog_names() == set() and _catalog_install_on_disk("chat-entry", None)[0] == tree
    assert not yaml.safe_load(export_pack(enabled_only=True)[0])["plugins"]
    _lists(home, ["chat-old"])
    assert installed_catalog_names() == {"chat-entry"} and _catalog_install_on_disk("chat-entry", None) is None
    assert yaml.safe_load(export_pack(enabled_only=True)[0])["plugins"][0]["repo"] == "o/chat"


def test_a_message_about_a_plugin_kept_off_quotes_the_old_name_the_list_holds(home):
    from hermes_cli.memory_provider_migration import kept_off_sentence
    _plugin(home / "plugins", "new", "new", "old")
    _lists(home, [], ["old"])
    assert kept_off_sentence("new", home).startswith("plugins.disabled lists 'old', so it is installed but off")


@pytest.mark.parametrize("lists, status", [
    ((["old"], []), "enabled"), ((["new"], ["old"]), "disabled"), ((["shared"], []), "inactive")])
def test_the_dashboard_catalog_shows_the_status_an_old_name_gives(home, monkeypatch, lists, status):
    import asyncio

    from hermes_cli.web_routers import dashboard_ui
    _plugin(home / "plugins", "new", "new", "old", "shared")
    _plugin(home / "plugins", "other", "other", "shared")
    _lists(home, *lists)
    monkeypatch.setattr(dashboard_ui, "_require_token", lambda request: None)
    monkeypatch.setattr("hermes_cli.plugins_cmd_catalog.installed_catalog_state", lambda installed: installed)
    assert asyncio.run(dashboard_ui.get_plugins_catalog(None))["new"]["runtime_status"] == status


# ── Commands and the plugin API ───────────────────────────────────────────────────────────────


@pytest.fixture(params=["pip", "project"])
def loader_only_x(request, home, tmp_path, monkeypatch) -> None:
    """A plugin ``x`` that only the loader sees, beside the user plugin ``a`` with the old name ``x``."""
    _plugin(home / "plugins", "a", "a", "x")
    if request.param == "pip":
        _pip_plugin(tmp_path, monkeypatch, "x")
    else:
        monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")
        _plugin(tmp_path / "cwd" / ".hermes" / "plugins", "x", "x")


def test_commands_leave_the_entry_of_a_pip_or_project_plugin_alone(home, loader_only_x):
    from hermes_cli.plugins_cmd_toggle import _persist_plugin_selection
    _lists(home, ["a", "x"])
    plugins_cmd.cmd_disable("a")
    assert _saved() == ({"x"}, {"a"}) and _loaded()["x"] == (True, None)
    _lists(home, ["x"], ["x"])
    plugins_cmd.cmd_enable("a")
    assert _saved() == ({"a", "x"}, {"x"}) and not _loaded()["x"][0]
    _lists(home, [], ["x"])
    _persist_plugin_selection(["a"], {0}, {"x"}, set())
    assert _saved() == ({"a"}, {"x"})


@pytest.mark.parametrize("enabled, disabled", [(["x"], []), (["a"], ["x"])])
def test_the_status_agrees_with_the_loader_beside_a_pip_or_project_plugin(home, capsys, loader_only_x, enabled, disabled):
    _lists(home, enabled, disabled)
    on = _loaded()["a"][0]
    assert on == (enabled == ["a"])
    assert (_status("a") == "enabled") == on
    capsys.readouterr()
    plugins_cmd.cmd_show("a")
    assert ("Status: enabled" in capsys.readouterr().out) == on


def test_the_key_of_a_project_plugin_resolves_to_no_plugin_that_lists_it_as_an_old_name(home, tmp_path, monkeypatch):
    _plugin(home / "plugins", "a", "a", "x")
    _plugin(tmp_path / "cwd" / ".hermes" / "plugins", "x", "x")
    assert plugins_cmd._find_plugin_entry("x")[5] == "a"  # project plugins are not read without the opt-in
    monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")
    assert plugins_cmd._find_plugin_entry("x") is None


@pytest.mark.parametrize("other, enabled, turned_on", [
    (("team/p", "x"), ["team/p"], "b"),  # the other plugin has the entry as its name
    (("a", "a", "x"), ["a", "b"], "b"),  # ... or as an old name too
])
def test_enabling_a_plugin_names_the_others_a_shared_entry_kept_off(home, capsys, other, enabled, turned_on):
    _plugin(home / "plugins", *other)
    _plugin(home / "plugins", "b", "b", "x")
    _plugin(home / "plugins", "team/off", "x")  # not enabled: stays off without the entry as well
    _lists(home, enabled, ["x"])
    plugins_cmd.cmd_enable(turned_on)
    assert _saved() == ({*enabled, turned_on}, set())
    printed = " ".join(capsys.readouterr().out.split())
    assert f"'x' in plugins.disabled also kept off: {other[0]}. That entry is removed" in printed
    assert _loaded()[other[0]] == (True, None)
    _lists(home, enabled, ["x", other[0]])  # listed by its own name too: it stays off, nothing to say
    plugins_cmd.cmd_enable(turned_on)
    assert _saved()[1] == {other[0]} and "also kept off" not in capsys.readouterr().out


@pytest.mark.parametrize("manifest", [{"kind": "exclusive"}, {"requires_hermes": ">=9999"}])
def test_enabling_a_plugin_does_not_name_one_the_loader_still_refuses(home, capsys, monkeypatch, manifest):
    monkeypatch.setattr("hermes_cli.plugins_manifest.running_hermes_version", lambda: "1.5.0")
    _plugin(home / "plugins", "m", "m", "x", **manifest)
    _plugin(home / "plugins", "b", "b", "x")
    _lists(home, ["m"], ["x"])
    plugins_cmd.cmd_enable("b")
    assert _saved() == ({"b", "m"}, set()) and not _loaded()["m"][0]
    assert "also kept off" not in capsys.readouterr().out


def test_enabling_a_plugin_does_not_name_one_with_an_invalid_manifest(home, capsys):
    (_plugin(home / "plugins", "team/x", "x") / "plugin.yaml").write_text("name: [x\n", encoding="utf-8")
    _plugin(home / "plugins", "b", "b", "x")
    _lists(home, ["team/x"], ["x"])
    plugins_cmd.cmd_enable("b")
    assert _saved() == ({"b", "team/x"}, set()) and "team/x" not in _loaded()
    assert "also kept off" not in capsys.readouterr().out


@pytest.mark.parametrize("kind, provider", [("exclusive", "m"), ("model-provider", "")])
def test_enabling_a_plugin_names_a_provider_that_its_own_loader_turns_on_again(home, capsys, monkeypatch, kind, provider):
    def admit(enabled, disabled, **_kwargs):  # keeps the rest of the config, memory.provider included
        save_config({**load_config(), "plugins": {"enabled": sorted(enabled), "disabled": sorted(disabled)}})

    monkeypatch.setattr("hermes_cli.plugins_admission.admit_plugin_set_change", admit)
    body = "from agent.memory_provider import MemoryProvider\ndef register(ctx):\n    pass\n"
    _plugin(home / "plugins", "m", "m", "x", kind=kind, body=body)
    _plugin(home / "plugins", "b", "b", "x")
    for disabled, named in ((["x"], True), (["x", "m"], False)):  # listed by its own name too: it stays off
        _lists(home, [], disabled)
        save_config({**load_config(), "memory": {"provider": provider}})
        plugins_cmd.cmd_enable("b")
        assert ("also kept off: m." in " ".join(capsys.readouterr().out.split())) == named


def test_the_picker_names_the_others_a_shared_entry_kept_off(home, capsys):
    from hermes_cli.plugins_cmd_toggle import _save_plugin_selection_fallback
    _plugin(home / "plugins", "team/p", "x")
    _plugin(home / "plugins", "b", "b", "x")
    _lists(home, ["team/p"], ["x"])
    _save_plugin_selection_fallback(["b", "team/p"], {0}, {"x"}, set(), console=plugins_cmd._console())
    assert _saved() == ({"b", "team/p"}, set())
    assert "also kept off: team/p." in " ".join(capsys.readouterr().out.split())


def test_commands_resolve_an_old_name_write_the_key_and_clear_the_old_entries(home):
    _plugin(home / "plugins", "team/new", "new-name", "old", "older")
    _lists(home, [], ["older"])
    plugins_cmd.cmd_enable("old")
    assert _saved() == ({"team/new"}, set())
    _lists(home, ["older"])
    plugins_cmd.cmd_disable("old")
    assert _saved() == (set(), {"team/new"})
    _lists(home, [], ["older"])
    assert not plugins_cmd._set_plugin_enabled("team/new", enable=True, unless_disabled=True)
    assert plugins_cmd._set_plugin_enabled("team/new", enable=True) and _saved() == ({"team/new"}, set())


def test_the_picker_clears_the_old_entry_that_keeps_a_ticked_plugin_off(home):
    from hermes_cli.plugins_cmd_toggle import _persist_plugin_selection
    _plugin(home / "plugins", "new", "new", "old")
    _lists(home, [], ["old"])
    assert _persist_plugin_selection(["new"], {0}, {"old"}, set()) == (["new"], [])
    assert _saved() == ({"new"}, set())


def test_selecting_a_memory_provider_lifts_the_old_name_that_keeps_it_off(home, capsys, monkeypatch):
    from hermes_cli.plugins_cmd_install import _select_memory_provider
    _plugin(home / "plugins", "mem", "mem", "mem-old")
    _plugin(home / "plugins", "team/p", "mem-old")
    _lists(home, ["team/p"], ["mem-old", "other"])
    monkeypatch.setattr("hermes_cli.memory_setup.prepare_memory_provider_dependencies", lambda name: None)
    monkeypatch.setattr("plugins.memory.find_provider_dir", lambda name: home / "plugins" / name)
    _select_memory_provider("mem", plugins_cmd._console(), select=True)
    assert _saved()[1] == {"other"} and load_config()["memory"]["provider"] == "mem"
    assert "'mem-old' in plugins.disabled also kept off: team/p." in " ".join(capsys.readouterr().out.split())


def test_the_default_installer_leaves_a_plugin_alone_that_an_old_name_settles(home):
    from types import SimpleNamespace

    from hermes_cli.default_plugins import _attempt, _settled
    from hermes_cli.memory_provider_migration import _failure_stamp
    _plugin(home / "plugins", "new", "new", "old", "shared")
    _plugin(home / "plugins", "other", "other", "shared")
    stamp = _failure_stamp(home, _attempt("new"))  # an automatic attempt left the tree: only a list settles it
    stamp.parent.mkdir(parents=True)
    stamp.touch()
    settled = {}
    for enabled, disabled in (([], []), (["old"], []), (["shared"], []), ([], ["shared"])):
        _lists(home, enabled, disabled)
        settled[*enabled, "|", *disabled] = _settled(home, SimpleNamespace(name="new"))
    assert settled == {("|",): False, ("old", "|"): True, ("shared", "|"): False, ("|", "shared"): True}


def test_disabling_a_plugin_keeps_an_entry_that_is_another_plugins_name(home):
    _plugin(home / "plugins", "google-meet", "google-meet")
    _plugin(home / "plugins", "m", "m", "google_meet", "m-old")
    _lists(home, ["google_meet", "m-old"])
    plugins_cmd.cmd_disable("m")
    assert _saved() == ({"google_meet"}, {"m"})


def test_every_name_that_resolves_without_old_names_wins_over_one(home):
    for rel, name, *aliases in (("by-key", "by-key"), ("t/one", "by-name"), ("t/by-leaf", "two"), ("cat", "cat"),
                                ("z", "z", "by-key", "by-name", "by-leaf", "cat-entry", "only-z")):
        _plugin(home / "plugins", rel, name, *aliases)
    _record(home, "cat", "cat-entry")
    assert {name: plugins_cmd._find_plugin_entry(name)[5]
            for name in ("by-key", "by-name", "by-leaf", "cat-entry", "only-z")} == {
        "by-key": "by-key", "by-name": "t/one", "by-leaf": "t/by-leaf", "cat-entry": "cat", "only-z": "z"}


def test_a_command_refuses_an_old_name_of_two_plugins_and_lists_both(home, capsys):
    _plugin(home / "plugins", "a", "a", "old")
    _plugin(home / "plugins", "team/b", "b", "old")
    with pytest.raises(SystemExit):
        plugins_cmd.cmd_enable("old")
    printed = "".join(capsys.readouterr().out.split())
    assert "Ambiguouspluginname'old'" in printed and "a(" in printed and "team/b(" in printed
    assert _saved() == (set(), set())


def test_the_plugins_glance_and_pm_find_the_tree_an_old_entry_names(home, capsys, monkeypatch):
    from hermes_cli.cli_loops_mixin import CLILoopsMixin
    from pm.workspace import selected_plugin_dir
    tree = _plugin(home / "plugins", "new", "new", "old", "shared")
    _plugin(home / "plugins", "off", "off", "shared")
    _lists(home, ["old"])
    assert selected_plugin_dir(home / "plugins", "old") == tree
    assert selected_plugin_dir(home / "plugins", "shared") is None
    monkeypatch.setattr("hermes_cli.gateway_plugin_commands.loaded", lambda cli: {})
    CLILoopsMixin._cmd_plugins(CLILoopsMixin.__new__(CLILoopsMixin), "/plugins")
    out = capsys.readouterr().out
    assert "✓ new" in out and "○ off" in out


def test_show_lists_the_declared_old_names_and_the_status_follows_one(home, capsys):
    _plugin(home / "plugins", "plain", "plain")
    tree = _plugin(home / "plugins", "new", "new")
    (tree / "plugin.yaml").write_text("name: new\naliases: {names: [old], desktop_ids: [accent]}\n", encoding="utf-8")
    _lists(home, ["old"])
    plugins_cmd.cmd_show("old")
    out = capsys.readouterr().out
    assert "Status: enabled" in out and "Old names: old" in out and "Old Desktop ids: accent" in out
    plugins_cmd.cmd_show("plain")
    assert "Old" not in capsys.readouterr().out


def test_removing_a_plugin_drops_its_old_list_entries_but_no_grant_saved_under_an_old_name(home):
    _plugin(home / "plugins", "new", "new", "old", "google_meet")
    _plugin(home / "plugins", "google-meet", "google-meet")
    config = load_config()
    config["plugins"] = {"enabled": ["old", "google_meet"], "disabled": [],
                         "entries": {"old": {"settings": {"a": 1}}, "new": {"settings": {"b": 2}}}}
    config["memory"] = {**(config.get("memory") or {}), "provider": "old"}
    save_config(config)
    _remove_user_plugin(home / "plugins", "new", home / "plugins" / "new")
    assert _saved()[0] == {"google_meet"}
    config = load_config()
    assert config["plugins"]["entries"] == {"old": {"settings": {"a": 1}}} and config["memory"]["provider"] == "old"


def test_dependencies_and_has_plugin_try_an_old_name_last(home):
    body = "SEEN = {}\ndef register(ctx):\n    SEEN.update({n: ctx.has_plugin(n) for n in ('z-old', 'off', 'z', 'nope')})\n"
    _plugin(home / "plugins", "a", "a", body=body, requires_plugins=["z-old"])
    _plugin(home / "plugins", "off", "off")  # installed, not enabled: its name is not lent to ``z``
    _plugin(home / "plugins", "z", "z", "z-old", "off")
    _lists(home, ["a", "z"])
    manager = PluginManager()
    manager.discover_and_load()
    try:
        assert manager._plugins["a"].module.SEEN == {"z-old": True, "off": False, "z": True, "nope": False}
    finally:
        manager.unload()


def test_a_dependency_is_the_plugin_with_that_name_before_one_that_had_it(home):
    body = "SEEN = {}\ndef register(ctx):\n    SEEN['named'] = ctx.has_plugin('team/named')\n"
    _plugin(home / "plugins", "a", "a", body=body, requires_plugins=[{"id": "n"}])
    _plugin(home / "plugins", "b", "b", "n")
    _plugin(home / "plugins", "team/named", "n", requires_plugins=[{"id": "z"}])  # ready only after ``b``
    _plugin(home / "plugins", "z", "z")
    _lists(home, ["a", "b", "team/named", "z"])
    manager = PluginManager()
    manager.discover_and_load()
    try:
        assert manager._plugins["a"].module.SEEN == {"named": True}  # loaded before ``a``
    finally:
        manager.unload()
