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


def test_an_update_serves_new_sessions_whole_while_old_clients_stay_on_their_version(plugin):
    from providers import get_provider_profile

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
    (plugin / "data").mkdir()
    for kept in ("tests", "evals"):  # regular runtime files that merely share a skipped dir's name
        (plugin / "data" / kept).write_text(kept)

    profile = get_provider_profile("demo-provider")
    copy = Path(sys.modules[type(profile).__module__].__file__).parent

    assert copy != plugin and profile.create_client().version == "v1"
    assert (copy / "nested" / "data.json").is_file()
    assert [(copy / "data" / n).read_text() for n in ("tests", "evals")] == ["tests", "evals"]
    assert not [p for p in copy.rglob("*") if p.is_dir() and p.name in ("tests", "evals")]


@pytest.mark.platforms("windows")
def test_the_frozen_copy_stages_and_cleans_up_paths_past_windows_max_path(plugin):
    # Even without tests/ and evals/, a long plugin name plus deep non-test modules exceeds Windows' 260-char
    # MAX_PATH during snapshot staging, import and cleanup unless every path, the one CPython imports from
    # included, uses long_root() (runs with LongPathsEnabled=0 in windows-venv-e2e).
    from pm.filesystem import long_root
    from providers import get_provider_profile, plugin_reload

    long_plugin = plugin.parent / "claude-subscription-directsdk-experimental"
    _write(long_plugin, 1)
    deep_rel = Path("a" * 50) / ("b" * 50) / ("c" * 50) / ("d" * 50 + ".py")
    for pkg in (deep_rel.parents[2], deep_rel.parents[1], deep_rel.parent):
        (long_root(long_plugin) / pkg).mkdir()
        (long_root(long_plugin) / pkg / "__init__.py").write_text("")
    (long_root(long_plugin) / deep_rel).write_text("VALUE = 'deep'\n")
    with (long_plugin / "__init__.py").open("a", encoding="utf-8") as init:  # imported at load
        init.write(f"from .{'.'.join(deep_rel.with_suffix('').parts)} import VALUE as DEEP\n")

    try:
        profile = get_provider_profile("demo-provider")
        copy = Path(sys.modules[type(profile).__module__].__file__).parent

        assert profile.create_client().version == "v1"
        assert sys.modules[type(profile).__module__].DEEP == "deep"
        assert copy.name == long_plugin.name
        assert len(str(copy / deep_rel)) > 260
        assert (long_root(copy) / deep_rel).is_file()

        # Release the staged slot directly (leaving the process's own root and owner.lock intact)
        # to verify _release_root's long_root() cleanup removes files past Windows MAX_PATH.
        plugin_reload._release_root(copy.parent, None, os.getpid())
        assert not long_root(copy.parent).exists()
    finally:
        shutil.rmtree(long_root(long_plugin), ignore_errors=True)


def test_a_rolled_back_release_serves_again_after_its_successor(plugin):
    # v1's exact files (bytes and mtimes) come back after v2, e.g. a rollback that preserves timestamps: the
    # tree's fingerprint is v1's again while v1's package is still loaded, so importing it is a no-op.
    from providers import get_provider_profile

    _write(plugin, 1, extra=True)
    v1 = get_provider_profile("demo-provider")
    _write(plugin, 2)
    _forced_sweep()
    assert get_provider_profile("demo-provider").create_client().version == "v2"

    _write(plugin, 1, extra=True)
    _forced_sweep()

    assert get_provider_profile("demo-provider") is v1  # v1's registrations, not none and not v2's
    assert v1.create_client().version == "v1"
    assert get_provider_profile("demo-alias") is v1 and get_provider_profile("demo-old") is v1
    assert get_provider_profile("demo-extra") is not None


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
