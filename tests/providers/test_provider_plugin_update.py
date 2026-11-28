"""An updated ``$HERMES_HOME`` provider plugin is swapped in whole by the forced plugin sweep.

Regression for #153300: a provider plugin was imported once per process and never again, so an update reached
a running gateway only through files the plugin imported lazily (inside ``create_client``), which then ran
against siblings still loaded from the old tree ("cannot import name ..."). The update surfaces meanwhile said
nothing of the plugin needed a restart.
"""

from __future__ import annotations

import os
import shutil
import sys
import textwrap
from pathlib import Path

import pytest

_INIT = textwrap.dedent("""
    from providers import register_provider
    from providers.base import ProviderProfile
    from .setup import fn  # imported at load, like the DirectSDK plugin's directsdk_setup

    class Profile(ProviderProfile):
        def create_client(self, **kw):
            from .client import Client  # imported on first use, like `from .directsdk import Client`
            return Client(**kw)

    register_provider(Profile(name="demo-provider", aliases=ALIASES,
                              base_url="process://demo-provider", auth_type="external_process"))
""")


def _write(plugin: Path, version: int, *, extra: bool = False, broken: bool = False) -> None:
    """One release of the demo plugin; ``extra`` also registers a second profile and a second alias, ``broken``
    raises at import after loading its ``setup`` submodule."""
    plugin.mkdir(parents=True, exist_ok=True)
    (plugin / "plugin.yaml").write_text(f"name: demo-provider\nkind: model-provider\nversion: {version}.0\n")
    (plugin / "setup.py").write_text(f"def fn():\n    return 'v{version}'\n")
    # A client file from one release running against another release's ``setup`` reports "mixed".
    (plugin / "client.py").write_text(
        f"from .setup import fn\nclass Client:\n    def __init__(self, **kw):\n"
        f"        self.version = fn() if fn() == 'v{version}' else 'mixed'\n")
    tail = ""
    if extra:
        tail += ('register_provider(ProviderProfile(name="demo-extra", base_url="process://demo-extra", '
                 'auth_type="external_process"))\n')
    if broken:
        tail += "raise RuntimeError('broken release')\n"
    aliases = ("demo-alias", "demo-old") if extra else ("demo-alias",)
    (plugin / "__init__.py").write_text(f"ALIASES = {aliases!r}\n" + _INIT + tail)
    # Every release gets newer files than the last, as an update writes them.
    stamp = (version + 1) * 10**12
    for path in plugin.rglob("*"):
        if path.is_file():
            os.utime(path, ns=(stamp, stamp))
    shutil.rmtree(plugin / "__pycache__", ignore_errors=True)


def _reset_providers():
    import providers

    providers._REGISTRY.clear()
    providers._ALIASES.clear()
    providers._HOME_LAYERS.clear()
    providers._PROVIDER_LIST_CACHE = None
    providers._discovered = False
    for mod in [m for m in sys.modules if m.startswith("_hermes_user_provider")]:
        del sys.modules[mod]


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _reset_providers()
    yield tmp_path / "plugins" / "demo-provider"
    _reset_providers()


def _forced_sweep():
    """What the gateway's ``reload-plugins`` verb runs after an install / enable / update."""
    from hermes_cli.plugins import PluginManager

    manager = PluginManager()
    manager.discover_and_load(force=True)
    return manager


@pytest.mark.parametrize("isolation", ["in-process", "host"])
def test_an_update_serves_new_sessions_whole_while_old_clients_stay_on_their_version(plugin, isolation):
    # Under ``host`` the demo profile overrides create_client, so it is one of the profiles the plugin host
    # hands back to the gateway process: the same lazy import, through the hosted path.
    from providers import get_provider_profile

    (plugin.parent.parent / "config.yaml").write_text(f"plugins:\n  isolation: {isolation}\n", encoding="utf-8")
    _write(plugin, 1, extra=True)
    before = get_provider_profile("demo-provider")  # loaded, but its lazy ``client`` not imported yet
    assert get_provider_profile("demo-extra") is not None and get_provider_profile("demo-old") is before

    _write(plugin, 2)
    _forced_sweep()

    assert get_provider_profile("demo-provider").create_client().version == "v2"
    assert get_provider_profile("demo-alias") is get_provider_profile("demo-provider")
    # A profile and an alias the new release dropped are gone.
    assert get_provider_profile("demo-extra") is None and get_provider_profile("demo-old") is None
    # An agent still holding the old profile imports its lazy file for the first time now: still v1, no mix.
    assert before.create_client().version == "v1"


def test_the_frozen_copy_leaves_out_the_trees_the_provider_never_imports(plugin):
    # Regression for #159414: tests/ and evals/ were copied under the long snapshot prefix, so one deep test file
    # passed Windows' MAX_PATH and the plugin never staged ("Could not stage provider plugin").
    from providers import get_provider_profile

    _write(plugin, 1)
    for skipped in ("tests", "evals", "nested/tests"):
        (plugin / skipped).mkdir(parents=True)
        (plugin / skipped / "test_client.py").write_text("")
    (plugin / "nested" / "data.json").write_text("{}")

    profile = get_provider_profile("demo-provider")
    copy = Path(sys.modules[type(profile).__module__].__file__).parent

    assert copy != plugin and profile.create_client().version == "v1"
    assert (copy / "nested" / "data.json").is_file()
    assert not [p for p in copy.rglob("*") if p.is_dir() and p.name in ("tests", "evals")]


def test_the_frozen_copy_handles_long_non_test_paths_and_uses_long_root(plugin, monkeypatch):
    # Even without tests/ and evals/, a plugin with a long name and deep runtime assets can exceed
    # Windows' 260-char MAX_PATH during snapshot staging, fingerprinting, or cleanup.
    from providers import get_provider_profile, plugin_reload

    long_plugin = plugin.parent / "claude-subscription-directsdk-experimental"
    _write(long_plugin, 1)
    real_long_root = plugin_reload.long_root
    deep_rel = Path("a" * 50) / ("b" * 50) / ("c" * 50)
    (real_long_root(long_plugin) / deep_rel).mkdir(parents=True)
    (real_long_root(long_plugin) / deep_rel / ("d" * 50 + ".json")).write_text("{}")

    wrapped: list[Path] = []

    def _track_long_root(path: Path) -> Path:
        wrapped.append(Path(path))
        return real_long_root(path)

    monkeypatch.setattr(plugin_reload, "long_root", _track_long_root)

    try:
        profile = get_provider_profile("demo-provider")
        module = sys.modules[type(profile).__module__]
        copy = Path(module.__file__).parent

        assert profile.create_client().version == "v1"
        assert copy.name == long_plugin.name
        # Compact 16-hex slot avoids repeating the long module name in the snapshot path.
        assert len(copy.parent.name) == 16 and copy.parent.name != module.__name__
        assert (real_long_root(copy) / deep_rel / ("d" * 50 + ".json")).is_file()
        assert long_plugin in wrapped
        assert copy in wrapped

        # Exit cleanup also routes the snapshot root through long_root().
        root = plugin_reload._snapshot_root
        assert root is not None
        wrapped.clear()
        plugin_reload._release_root(root, None, os.getpid())
        monkeypatch.setattr(plugin_reload, "_snapshot_root", None)
        assert root in wrapped
        assert not root.exists()
    finally:
        shutil.rmtree(real_long_root(long_plugin), ignore_errors=True)


def test_a_broken_update_keeps_the_previous_version_and_says_so(plugin):
    from hermes_cli.plugins_activation import activation_hint, find_activation, plugin_activation_summary
    from providers import get_provider_profile
    from tui_gateway.contracts.tools_mcp_plugins import PluginActivation

    _write(plugin, 1)
    get_provider_profile("demo-provider")

    def update_to(version: int, **kw) -> dict:
        _write(plugin, version, **kw)
        manager = _forced_sweep()
        key = next(k for k in manager._plugins if k.endswith("demo-provider"))
        summary = find_activation([plugin_activation_summary(manager, key)], "demo-provider")
        PluginActivation.model_validate(summary)  # the shape Desktop / TUI clients receive
        return {"gateway_reloaded": True, "activation": summary}

    assert "model provider (new sessions use this version)" in activation_hint(update_to(2))

    hint = activation_hint(update_to(3, broken=True))
    assert "failed to load (RuntimeError: broken release)" in hint and "previous version keeps serving" in hint
    assert get_provider_profile("demo-provider").create_client().version == "v2"

    # The fixed release after it loads clean: nothing the broken one half-imported is reused.
    assert "new sessions use this version" in activation_hint(update_to(4))
    assert get_provider_profile("demo-provider").create_client().version == "v4"
