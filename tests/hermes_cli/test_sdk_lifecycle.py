"""A native provider keeps its release until the next successful scan or disable."""

import os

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