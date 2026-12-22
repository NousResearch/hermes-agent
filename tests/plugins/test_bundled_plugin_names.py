"""Each bundled plugin has a manifest name of its own, and the names nine of them had before still mean the same.

``fal``, ``xai``, ``openrouter`` and ``deepinfra`` were each the name of an image and of a video plugin, ``chronos`` that of
the bundled cron provider and of an unrelated catalog plugin.
"""

from __future__ import annotations

import asyncio
import shutil
from collections import Counter
from pathlib import Path

import pytest

import hermes_yaml as yaml
from hermes_cli import plugins_cmd
from hermes_cli.config import load_config, save_config
from hermes_cli.plugin_identity import bundled_plugins_dir
from hermes_cli.plugins import PluginManager
from hermes_cli.plugins_context import PluginContext
from utils import fast_safe_load

_SHARED = ("fal", "xai", "openrouter", "deepinfra")
# Registry key -> the manifest name it had. Frozen: this is what existing config files were written against.
_BEFORE = {**{f"{kind}/{name}": name for kind in ("image_gen", "video_gen") for name in _SHARED},
           "cron_providers/chronos": "chronos"}
_NEIGHBOURS = ("web/xai", "model-providers/xai")  # other plugins in a folder with one of those names


def _manifests(root: Path | None = None) -> dict[str, dict]:
    """Registry key -> manifest of every plugin in *root* (default: the bundled ones)."""
    root = root or bundled_plugins_dir()
    files = [*root.glob("*/plugin.y*ml"), *root.glob("*/*/plugin.y*ml")]
    return {file.parent.relative_to(root).as_posix(): fast_safe_load(file.read_text(encoding="utf-8")) for file in files}


def _shared_names(root: Path | None = None) -> list[str]:
    owners = Counter(manifest.get("name", key.rsplit("/", 1)[-1]) for key, manifest in _manifests(root).items())
    return [name for name, count in owners.items() if count > 1]


def test_no_two_bundled_plugins_share_a_name():
    assert not _shared_names()


def test_a_plugin_without_a_written_name_is_compared_by_its_folder_name(tmp_path):
    for key, text in (("image_gen/krea", "version: 1.0.0\n"), ("video_gen/other", "name: krea\n")):
        (tmp_path / key).mkdir(parents=True)
        (tmp_path / key / "plugin.yaml").write_text(text, encoding="utf-8")
    assert _shared_names(tmp_path) == ["krea"]


def test_a_renamed_bundled_plugin_took_no_name_of_the_catalog():
    renamed = {m["name"] for m in _manifests().values() if (m.get("aliases") or {}).get("names")}
    taken = set()
    for file in (bundled_plugins_dir().parent / "plugin-catalog").glob("*.yaml"):
        entry = fast_safe_load(file.read_text(encoding="utf-8"))
        if isinstance(entry, dict):
            taken |= {file.stem, entry.get("name"), *(entry.get("aliases") or ())}
    assert not renamed & taken


@pytest.fixture(scope="module")
def trees(tmp_path_factory) -> dict[str, Path]:
    """The renamed plugins and their neighbours as they are, and with the manifest names they had."""
    roots = {}
    for state in ("before", "now"):
        roots[state] = root = tmp_path_factory.mktemp(state)
        for key in (*_BEFORE, *_NEIGHBOURS):
            shutil.copytree(bundled_plugins_dir() / key, root / key, ignore=shutil.ignore_patterns("__pycache__"))
    for key, name in _BEFORE.items():
        file = roots["before"] / key / "plugin.yaml"
        manifest = {**fast_safe_load(file.read_text(encoding="utf-8")), "name": name}
        manifest.pop("aliases", None)
        file.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    return roots


@pytest.fixture
def observe(trees, tmp_path, monkeypatch):
    """What a home sees with the bundled plugins of one state, through real discovery. *user* are the folders of the
    home's own plugins, each named like its folder. The cron provider is not part of it: its loader reads the
    checkout's own folder in both states (:func:`_cron_provider`)."""
    monkeypatch.setattr("pm.plugins_state._profiles_root", lambda: tmp_path / "no-profiles")

    def run(state: str, *user: str, **config) -> dict:
        from agent import image_gen_registry, video_gen_registry
        home = tmp_path / "home"
        shutil.rmtree(home, ignore_errors=True)
        (home / "plugins").mkdir(parents=True)
        for name in user:
            (home / "plugins" / name).mkdir(parents=True)
            (home / "plugins" / name / "plugin.yaml").write_text(f"name: {Path(name).name}\n", encoding="utf-8")
            (home / "plugins" / name / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
        (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        monkeypatch.setenv("HERMES_HOME", str(home))
        monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(trees[state]))
        manager = PluginManager()
        manager.discover_and_load()
        try:
            contexts = {key: PluginContext(plugin.manifest, manager) for key, plugin in manager._plugins.items()}
            seen = {"loaded": {key: (plugin.enabled, plugin.error) for key, plugin in manager._plugins.items()},
                    "settings": {key: ctx.get_config("probe") for key, ctx in contexts.items()},
                    "state": {key: ctx.state.path for key, ctx in contexts.items()}}
            for kind, registry in (("image", image_gen_registry), ("video", video_gen_registry)):
                active = registry.get_active_provider()
                seen[kind] = ({p.name for p in registry.list_providers()}, active and active.name)
        finally:
            manager.unload()
        lists = plugins_cmd._get_enabled_set(), plugins_cmd._get_disabled_set()
        seen["status"] = {row[5]: plugins_cmd._plugin_status(row[0], *lists, key=row[5], source=row[3], dir_path=row[4])
                          for row in plugins_cmd._discover_all_plugins()}
        return seen

    return run


def _cron_provider() -> str | None:
    """The provider ``cron.provider: chronos`` selects in the home :func:`observe` made last."""
    from plugins.cron_providers import load_cron_scheduler
    scheduler = load_cron_scheduler("chronos")
    return scheduler and scheduler.name


@pytest.mark.parametrize("selected", [{}, {"image_gen": {"provider": "fal"}, "video_gen": {"provider": "fal"}}],
                         ids=["unselected", "selected"])
@pytest.mark.parametrize("which", ["enabled", "disabled"])
@pytest.mark.parametrize("entry", ["fal", "image_gen/fal", "video_gen/fal", "xai", "openrouter", "deepinfra"])
def test_a_plugin_list_written_before_the_rename_means_the_same(observe, entry, which, selected):
    config = {"plugins": {which: [entry]}, **selected}
    now = observe("now", **config)
    assert now == observe("before", **config)
    off = {key for key, (enabled, _error) in now["loaded"].items() if not enabled and key in _BEFORE}
    assert off == ({key for key, name in _BEFORE.items() if entry in (key, name)} if which == "disabled" else set())


@pytest.mark.parametrize("config", [
    {}, {"image_gen": {"provider": "fal"}, "video_gen": {"provider": "fal"}}, {"cron": {"provider": "chronos"}},
    {"plugins": {"enabled": ["fal"], "disabled": ["fal"]}},
    {"plugins": {"disabled": ["chronos"]}, "cron": {"provider": "chronos"}},
    {"plugins": {"enabled": ["chronos"]}, "cron": {"provider": "chronos"}},
    {"plugins": {"entries": {key: {"settings": {"probe": key}} for key in (*_BEFORE, *_BEFORE.values())}}},
])
def test_a_home_set_up_before_the_rename_sees_no_difference(observe, config):
    now = observe("now", **config)
    assert now == observe("before", **config)
    assert _cron_provider() == "chronos"
    if "entries" in config.get("plugins", {}):
        assert now["settings"]["image_gen/fal"] == "image_gen/fal" and now["settings"]["video_gen/fal"] == "video_gen/fal"


@pytest.mark.parametrize("which", ["enabled", "disabled"])
@pytest.mark.parametrize("key", list(_BEFORE))
def test_the_new_name_in_a_list_means_that_plugin_alone(observe, key, which):
    assert observe("now", plugins={which: [_manifests()[key]["name"]]}) == observe("before", plugins={which: [key]})


@pytest.mark.parametrize("which", ["enabled", "disabled"])
@pytest.mark.parametrize("own", ["fal", "chronos"])
def test_the_old_name_still_means_only_the_users_own_plugin_of_that_name(observe, own, which):
    config = {"plugins": {which: [own]}, "cron": {"provider": "chronos"}}
    now = observe("now", own, **config)
    assert now == observe("before", own, **config)
    assert now["loaded"][own][0] == (which == "enabled")
    assert now["loaded"]["image_gen/fal"][0] and now["loaded"]["video_gen/fal"][0] and _cron_provider() == "chronos"


@pytest.fixture
def saved_lists(monkeypatch):
    """The two lists as a command left them, without the dependency build that follows a real one."""
    def admit(enabled, disabled, **_kwargs):
        config = load_config()
        config.setdefault("plugins", {}).update(enabled=sorted(enabled), disabled=sorted(disabled))
        save_config(config)

    monkeypatch.setattr("hermes_cli.plugins_admission.admit_plugin_set_change", admit)
    return lambda: (plugins_cmd._get_enabled_set(), plugins_cmd._get_disabled_set())


def test_a_nested_plugin_of_the_user_shares_a_new_name_with_the_bundled_one(observe, saved_lists, capsys):
    loaded = observe("now", "team/fal-image", plugins={"disabled": ["fal-image"]})["loaded"]
    assert not loaded["team/fal-image"][0] and not loaded["image_gen/fal"][0] and loaded["video_gen/fal"][0]
    for command in (plugins_cmd.cmd_enable, plugins_cmd.cmd_disable):
        with pytest.raises(SystemExit):
            command("fal-image")
        printed = "".join(capsys.readouterr().out.split())
        assert "Ambiguouspluginname'fal-image'" in printed and "team/fal-image(" in printed and "image_gen/fal(" in printed
    assert saved_lists() == (set(), {"fal-image"})


@pytest.mark.parametrize("command,which,left", [
    ("cmd_disable", "enabled", (set(), {"image_gen/fal"})), ("cmd_enable", "disabled", ({"image_gen/fal"}, set()))])
def test_a_command_on_the_bundled_plugin_drops_the_entry_of_the_users_plugin_with_its_new_name(
        observe, saved_lists, command, which, left):
    loaded = observe("now", "fal-image", plugins={which: ["fal-image"]})["loaded"]
    assert loaded["fal-image"][0] == (which == "enabled")  # the entry is the key of the user's plugin ...
    assert loaded["image_gen/fal"][0]  # ... and means that one alone
    getattr(plugins_cmd, command)("image_gen/fal")
    assert saved_lists() == left


def test_the_bundled_cron_provider_is_not_shown_as_the_catalog_plugin_chronos(monkeypatch):
    from hermes_cli.web_routers import dashboard_ui
    monkeypatch.setattr(dashboard_ui, "_require_token", lambda request: None)
    monkeypatch.setattr("hermes_cli.plugins_cmd_catalog.installed_catalog_state", lambda installed: installed)
    installed = asyncio.run(dashboard_ui.get_plugins_catalog(None))
    assert "cron_providers/chronos" in installed and "chronos" not in installed
    assert plugins_cmd._find_plugin_entry("chronos")[5] == "cron_providers/chronos"  # the commands still take it
