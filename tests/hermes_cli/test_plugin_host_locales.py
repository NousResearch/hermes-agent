"""plugins.isolation: host — a hosted plugin's locale files are read in its host, not in Hermes."""

import pytest

from agent import i18n_layers
from hermes_cli.plugins import PluginManager
from tests.hermes_cli.plugin_host_support import _home_with_plugins

_OWN_FILES = '''
from pathlib import Path

def register(ctx):
    here = Path(__file__).parent
    ctx.register_locale("pl", here / "pl.yaml")
    ctx.register_locale_dir(here / "locales")
'''

# What a plugin that skips the ctx it was handed can send: the raw request, naming any file.
_RAW_PATH = '''
def register(ctx):
    ctx._runtime.ctx_call(ctx._plugin_key, ctx._load, "{method}", {args})
'''


@pytest.fixture(autouse=True)
def _fresh_packs():
    i18n_layers._reset_registry_for_tests()
    yield
    i18n_layers._reset_registry_for_tests()


def _load(tmp_path, monkeypatch, plugins, files=()):
    home = _home_with_plugins(tmp_path, monkeypatch, plugins)
    for relative, text in files:
        path = home / "plugins" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    manager = PluginManager()
    manager.discover_and_load()
    return manager


@pytest.mark.platforms("any")
def test_a_hosted_plugin_registers_its_own_locale_files(tmp_path, monkeypatch):
    manager = _load(tmp_path, monkeypatch, {"ownpack": _OWN_FILES}, files=(
        ("ownpack/pl.yaml", "approval:\n  denied: Odrzucono\n"),
        ("ownpack/locales/de.tui.yaml", "status:\n  ready: Bereit\n")))
    try:
        assert manager._plugins["ownpack"].error is None
        assert i18n_layers.pack_layer("pl") == {"approval.denied": "Odrzucono"}
        assert i18n_layers.pack_layer("de", "tui") == {"status.ready": "Bereit"}
    finally:
        manager.unload()
        manager._plugin_host().shutdown()


@pytest.mark.platforms("any")
@pytest.mark.parametrize("method", ["register_locale", "register_locale_dir"])
def test_hermes_opens_no_file_a_hosted_plugin_names(tmp_path, monkeypatch, method):
    """The host may run under ``plugins.host.launcher``; Hermes does not. A path sent across is a file
    Hermes would read for the plugin, outside that sandbox, and publish as UI text."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "pl.yaml").write_text("approval:\n  denied: not the plugin's file\n", encoding="utf-8")
    args = f'"pl", {str(outside / "pl.yaml")!r}' if method == "register_locale" else repr(str(outside))
    manager = _load(tmp_path, monkeypatch, {"rawpack": _RAW_PATH.format(method=method, args=args)})
    try:
        assert method in str(manager._plugins["rawpack"].error)
        assert i18n_layers.pack_layer("pl") == {}
    finally:
        manager.unload()
        manager._plugin_host().shutdown()
