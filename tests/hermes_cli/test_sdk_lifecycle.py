"""A native provider keeps its release until the next successful scan or disable."""

import os
import shutil

import pytest

import providers
from hermes_cli import plugins
from tests._fixtures.provider_registry_isolation import isolated_provider_registry


_PROFILE = """
import os

class Local(ProviderProfile):
    def build_extra_body(self, **kwargs):
        return dict(window=WINDOW, pid=os.getpid())

profile = Local(name=NAME, aliases=ALIASES, display_name=str(WINDOW))
"""

_NATIVE = (
    "from providers import register_provider\nfrom providers.base import ProviderProfile\n"
    + _PROFILE
    + "register_provider(profile)\n"
)
_SDK = (
    "from hermes_sdk import Plugin\nfrom hermes_sdk.providers import ProviderProfile\n"
    + _PROFILE
    + "plugin = Plugin()\nplugin.provider(profile)\n"
)


@pytest.mark.parametrize("source", [_NATIVE, _SDK], ids=["native", "sdk"])
@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_provider_reload_and_disable(tmp_path, monkeypatch, mode, source):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(empty))
    monkeypatch.setattr(providers, "_BUNDLED_PLUGINS_DIR", empty)
    plugin = tmp_path / "plugins" / "example"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text(
        "name: example\nkind: model-provider\nversion: 1.0.0\n"
    )
    manager = plugins.get_plugin_manager()
    lookup = providers.get_provider_profile

    def profile(name):
        found = lookup(name)
        assert found is not None, providers.plugin_load_errors()
        return found

    def scan(state="enabled"):
        (tmp_path / "config.yaml").write_text(
            f"plugins:\n  isolation: {mode}\n  {state}: [example]\n"
        )
        manager.discover_and_load(force=True)

    def publish(window, aliases, name="u4-model", fault=""):
        entry = plugin / "__init__.py"
        entry.write_text(
            f"NAME = {name!r}\nWINDOW = {window}\nALIASES = {aliases!r}\n"
            + source
            + fault
        )
        # Equal-length revisions within one second also collide in timestamp-based bytecode caches.
        stamp = 1_700_000_000_000_000_000 + window * 1_000
        os.utime(entry, ns=(stamp, stamp))
        scan()

    with isolated_provider_registry():
        try:
            publish(8192, ("u4-short", "u4-old"))
            first = profile("u4-old")
            pid = first.build_extra_body()["pid"]
            assert (pid != os.getpid()) == (mode == "host")
            publish(16384, ("u4-short", "u4-v2"))
            second = profile("u4-short")
            assert second is lookup("u4-model") and second.display_name == "16384"
            assert lookup("u4-old") is None and lookup("u4-v2") is second
            assert second.build_extra_body() == {"window": 16384, "pid": pid}
            assert first.build_extra_body() == {"window": 8192, "pid": pid}

            publish(17, ("u4-bad",), fault="raise ValueError('broken release')")
            assert "broken release" in providers.plugin_load_error("example")
            assert lookup("u4-bad") is None
            assert profile("u4-short").build_extra_body() == {
                "window": 16384,
                "pid": pid,
            }
            publish(8192, ("u4-short",))
            assert (
                not providers.plugin_load_error("example") and lookup("u4-v2") is None
            )
            scan("disabled")
            assert lookup("u4-model") is lookup("u4-short") is None
            assert providers.provider_source("u4-short") is None
            assert "u4-model" not in {p.name for p in providers.list_providers()}
            scan()
            assert profile("u4-short").build_extra_body() == {
                "window": 8192,
                "pid": pid,
            }
            publish(4096, (), name="u4-replacement")
            assert lookup("u4-model") is lookup("u4-short") is None
            assert profile("u4-replacement").build_extra_body() == {
                "window": 4096,
                "pid": pid,
            }
        finally:
            manager.unload()
            if host := manager._running_plugin_host():
                host.shutdown()


@pytest.mark.parametrize("source", [_NATIVE, _SDK], ids=["native", "sdk"])
@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_companion_provider_follows_its_plugin(tmp_path, monkeypatch, mode, source):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(empty))
    monkeypatch.setattr(providers, "_BUNDLED_PLUGINS_DIR", empty)
    parent = tmp_path / "plugins" / "router-kit"
    replacement = tmp_path / "plugins" / "model-providers" / "kit-route"
    staged = tmp_path / "staged-replacement"
    for folder, manifest, window, aliases in (
        (parent / "route", "name: kit-route\nkind: model-provider\n", 1, ("kit",)),
        (staged, "name: kit-replacement\nkind: model-provider\n", 2, ()),
    ):
        folder.mkdir(parents=True)
        (folder / "plugin.yaml").write_text(manifest)
        (folder / "__init__.py").write_text(
            f"NAME = 'kit-route'\nWINDOW = {window}\nALIASES = {aliases!r}\n" + source
        )
    (parent / "plugin.yaml").write_text(
        "name: router-kit\nversion: 1.0.0\nprovides_model_providers: [route]\n"
    )
    (parent / "__init__.py").write_text("from hermes_sdk import Plugin\nplugin = Plugin()\n")
    # A settled directory stamp: only the plugin lists can tell the next lookup to rescan.
    settled = 1_700_000_000_000_000_000
    os.utime(tmp_path / "plugins", ns=(settled, settled))
    manager = plugins.get_plugin_manager()
    lookup = providers.get_provider_profile

    def configure(enabled):
        (tmp_path / "config.yaml").write_text(
            f"plugins:\n  isolation: {mode}\n  enabled: [{enabled}]\n"
        )

    def extracted():
        cache = tmp_path / "cache" / "plugin_host" / "model-providers"
        return sorted(p.name.split("-")[0] for p in cache.glob("*.json"))

    def served(name):
        found = lookup(name)
        assert found is not None, providers.plugin_load_errors()
        return found.build_extra_body()

    with isolated_provider_registry():
        try:
            configure("router-kit")
            manager.discover_and_load(force=True)
            held = lookup("kit")
            assert held is not None and held is lookup("kit-route")
            pid = held.build_extra_body()["pid"]
            assert (pid != os.getpid()) == (mode == "host")
            assert extracted() == (["route"] if mode == "host" else [])

            configure("")
            assert lookup("kit-route") is None
            assert lookup("kit-route") is None
            resolve = providers.bound_profile_resolver()
            assert resolve("kit") == resolve("kit-route") == (None, None)
            assert "kit-route" not in {p.name for p in providers.list_providers()}
            assert extracted() == []

            configure("router-kit")  # no reload: the lookup's miss rechecks the plugin lists
            assert served("kit-route") == {"window": 1, "pid": pid}
            assert extracted() == (["route"] if mode == "host" else [])

            moved = tmp_path / "retired"
            parent.rename(moved)
            providers.refresh_bound_home()
            assert lookup("kit-route") is None and extracted() == []
            moved.rename(parent)
            providers.refresh_bound_home()
            assert served("kit") == {"window": 1, "pid": pid}

            replacement.parent.mkdir()
            staged.rename(replacement)
            manager.discover_and_load(force=True)
            assert lookup("kit") is None
            shutil.rmtree(parent)
            manager.discover_and_load(force=True)
            assert served("kit-route") == {"window": 2, "pid": pid}
            assert held.build_extra_body() == {"window": 1, "pid": pid}
        finally:
            manager.unload()
            if host := manager._running_plugin_host():
                host.shutdown()


def test_activation_dispose_fences_retained_services_and_session(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from hermes_cli.plugin_sdk.activation import Activation

    home = tmp_path / "home"
    empty = tmp_path / "empty"
    empty.mkdir(parents=True)
    folder = home / "plugins" / "fenced"
    folder.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(empty))
    (home / "config.yaml").write_text("plugins:\n  enabled: [fenced]\n  isolation: in_process\n", encoding="utf-8")
    (folder / "plugin.yaml").write_text("name: fenced\nversion: 1.0.0\n", encoding="utf-8")
    (folder / "__init__.py").write_text(
        "from hermes_sdk import Plugin, SetupContext\n"
        "plugin = Plugin()\n"
        "retained = []\n"
        "cleanup_wrote = []\n"
        "@plugin.setup\n"
        "def start(ctx: SetupContext):\n"
        "    retained.append(ctx.services)\n"
        "    ctx.services.state.set('alive', True)\n"
        "    def stop():\n"
        "        ctx.services.state.set('stopped', True)\n"
        "        cleanup_wrote.append(ctx.services.state.get('stopped'))\n"
        "    return stop\n",
        encoding="utf-8",
    )
    plugins.discover_plugins(force=True)
    manager = plugins.get_plugin_manager()
    assert not manager.failed_loads()
    mod = manager._plugins["fenced"].module
    services = mod.retained[0]
    assert services.state.get("alive") is True
    assert services.profile_home == home
    assert manager.unload("fenced")
    assert mod.cleanup_wrote == [True]
    for call in (
        lambda: services.settings.get("x"),
        lambda: services.state.get("alive"),
        lambda: services.state.set("x", 1),
        lambda: services.state.delete("alive"),
        lambda: services.secrets.location(),
        lambda: services.redaction.redact("hi"),
        lambda: services.policy.version(),
        lambda: services.oauth.status("x"),
        lambda: services.data_dir,
        lambda: services.profile_home,
        lambda: services.media_dir("audio"),
        lambda: services.has_provider("tts", "x"),
    ):
        with pytest.raises(RuntimeError, match="plugin activation has been disposed"):
            call()

    act = Activation(SimpleNamespace(session_cwd=lambda: "/x", session_surface=lambda: "cli"))
    sess = act.session("s1")
    assert sess.cwd == "/x" and sess.surface == "cli"
    act.dispose()
    with pytest.raises(RuntimeError, match="plugin activation has been disposed"):
        _ = sess.cwd
    with pytest.raises(RuntimeError, match="plugin activation has been disposed"):
        _ = sess.surface

    # tools.calls keeps hermes_cli.middleware out of its top-level imports.
    import ast
    from pathlib import Path

    calls_src = (Path(__file__).resolve().parents[2] / "tools" / "calls.py").read_text(encoding="utf-8")
    tree = ast.parse(calls_src)
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module in ("hermes_cli", "hermes_cli.middleware"):
            assert all(alias.name != "middleware" for alias in node.names)
        elif isinstance(node, ast.Import):
            assert all(alias.name != "hermes_cli.middleware" for alias in node.names)
