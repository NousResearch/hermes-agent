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

# Hermes binds no context for a context engine, so what else it registers is dropped, not an error.
# The constructor argument keeps the engine from loading by class scan when register() stops early.
_ENGINE = '''
from pathlib import Path
from agent.context_engine import ContextEngine

class Engine(ContextEngine):
    def __init__(self, label):
        self.label = label
    @property
    def name(self):
        return self.label
    def update_from_response(self, usage):
        pass
    def should_compress(self, prompt_tokens=None):
        return False
    def compress(self, messages, current_tokens=None, **kw):
        return messages

def register(ctx):
    here = Path(__file__).parent
    ctx.register_locale("pl", {"approval": {"denied": "Odrzucono"}})
    ctx.register_locale("pl", here / "missing.yaml")
    assert ctx.register_locale_dir(here / "locales") is None
    ctx.register_context_engine(Engine("localeengine"))
'''

# A memory provider's locales do reach Hermes; one that cannot be read must not cost the provider.
_MEMORY = '''
from pathlib import Path
from agent.memory_provider import MemoryProvider

class Memory(MemoryProvider):
    def __init__(self, label):
        self.label = label
    @property
    def name(self):
        return self.label
    def is_available(self):
        return True
    def initialize(self, session_id, **kwargs):
        pass
    def get_tool_schemas(self):
        return []

def register(ctx):
    here = Path(__file__).parent
    assert ctx.register_locale("pl", here / "missing.yaml") is None
    assert ctx.register_locale_dir(None) is None
    assert len(ctx.register_locale_dir(here / "locales")) == 1
    ctx.register_memory_provider(Memory("localememory"))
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


@pytest.mark.platforms("any")
def test_a_hosted_context_engine_that_registers_locales_still_loads(tmp_path, monkeypatch):
    from hermes_cli.plugin_isolation import user_plugin_host
    from plugins.context_engine import load_context_engine

    home = _home_with_plugins(tmp_path, monkeypatch, {"localeengine": _ENGINE})
    locales = home / "plugins" / "localeengine" / "locales"
    locales.mkdir()
    (locales / "pl.yaml").write_text("approval:\n  denied: Odrzucono\n", encoding="utf-8")
    try:
        engine = load_context_engine("localeengine")
        assert engine is not None and engine.name == "localeengine"
        assert i18n_layers.pack_layer("pl") == {}
    finally:
        user_plugin_host().shutdown()


@pytest.mark.platforms("any")
def test_an_unreadable_locale_does_not_cost_a_hosted_memory_provider(tmp_path, monkeypatch):
    from hermes_cli.plugin_isolation import user_plugin_host
    from plugins.memory import load_memory_provider

    home = _home_with_plugins(tmp_path, monkeypatch, {"localememory": _MEMORY})
    locales = home / "plugins" / "localememory" / "locales"
    locales.mkdir()
    (locales / "de.yaml").write_text("- not a mapping\n", encoding="utf-8")
    (locales / "pl.yaml").write_text("approval:\n  denied: Odrzucono\n", encoding="utf-8")
    try:
        provider = load_memory_provider("localememory")
        assert provider is not None and provider.name == "localememory"
        assert i18n_layers.pack_layer("pl") == {"approval.denied": "Odrzucono"}
    finally:
        user_plugin_host().shutdown()
