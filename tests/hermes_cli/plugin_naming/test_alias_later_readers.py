"""An old name a manifest declares also counts for what a plugin ships beside itself: the model-provider packages
inside it and its skill catalog follow the plugin's own load verdict."""

from __future__ import annotations

import hermes_yaml as yaml
import pytest

from hermes_constants import get_hermes_home
from hermes_cli.plugins import PluginManager


def _configure(home, enabled, disabled=(), **plugins) -> None:
    (home / "config.yaml").write_text(yaml.safe_dump(
        {"plugins": {"enabled": list(enabled), "disabled": list(disabled), **plugins}}), encoding="utf-8")


# Enabled and disabled lists -> whether the plugin ``new`` (old name ``old``) loads.
LISTS = [(["old"], [], True), (["new"], ["old"], False)]


@pytest.mark.parametrize("enabled, disabled, on", LISTS)
def test_a_provider_package_inside_a_plugin_follows_the_plugins_old_name(tmp_path, monkeypatch, enabled, disabled, on):
    from providers import _HomeLayer, _companion_packages
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    tree = tmp_path / "plugins" / "new"
    route = tree / "route"
    route.mkdir(parents=True)
    (tree / "plugin.yaml").write_text(
        "name: new\naliases: {names: [old]}\nprovides_model_providers: [route]\n", encoding="utf-8")
    (route / "plugin.yaml").write_text("name: new-route\nkind: model-provider\n", encoding="utf-8")
    (route / "__init__.py").write_text("", encoding="utf-8")
    _configure(tmp_path, enabled, disabled)
    assert _companion_packages(_HomeLayer(), tree) == ([route] if on else [])


@pytest.mark.parametrize("enabled, disabled, on", LISTS)
def test_a_skill_catalog_follows_the_plugins_old_name(monkeypatch, enabled, disabled, on):
    from hermes_cli import plugins
    from hermes_cli.skill_catalog import http
    from tests.hermes_cli.test_skill_catalog_slim import make_plugin
    home = get_hermes_home()
    manifest = make_plugin(home, isolation="in_process") / "plugin.yaml"
    manifest.write_text(manifest.read_text(encoding="utf-8") + "aliases: {names: [old]}\n", encoding="utf-8")
    consent = {"isolation": "in_process",
               "entries": {"fixture-catalog": {"granted_capabilities": ["skills.catalog"]}}}
    key = {"new": "fixture-catalog"}
    _configure(home, [key.get(name, name) for name in enabled], disabled, **consent)
    manager = PluginManager(scope_key=str(home))
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: manager)
    try:
        assert bool(http._lookup(None).entries()) == on
        _configure(home, ["fixture-catalog"], **consent)
        assert http._lookup(None).entries()
        _configure(home, ["fixture-catalog"], ["old"], **consent)  # takes effect before the next discovery
        assert not http.Service(home).entries()
    finally:
        manager.unload()
