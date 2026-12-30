"""A hosted category package can serve both a retained hook and a provider proxy."""

import pytest

from hermes_cli.plugin_host import let_go_of_object
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tests.waiting import wait_until


_ENGINE = """
import sys
from agent.context_engine import ContextEngine

def late_import(**kwargs):
    from .words import WORD
    return WORD

class Engine(ContextEngine):
    @property
    def name(self): return __name__
    def package_loaded(self, name):
        return any(key == name or key.startswith(name + ".") for key in list(sys.modules))
    def update_from_response(self, usage): pass
    def should_compress(self, prompt_tokens=None): return False
    def compress(self, messages, *args, **kwargs): return [late_import()]

def register(ctx):
    ctx.register_context_engine(Engine())
    ctx.register_hook("post_tool_call", late_import)
"""


@pytest.mark.parametrize("release_first", [True, False])
def test_category_package_lives_until_both_kept_hook_and_proxy_are_released(tmp_path, monkeypatch, release_first):
    home = _home_with_plugins(tmp_path, monkeypatch, {"engine": _ENGINE})
    directory = home / "plugins" / "engine"
    manager = PluginManager()
    host = manager._plugin_host()
    ctx = PluginContext(PluginManifest(name="engine", path=str(directory), source="user"), manager)
    deferred = []

    def defer(teardown):
        deferred.append(teardown)
        return True

    def load(word):
        (directory / "words.py").write_text(f"WORD = {word!r}\n", encoding="utf-8")
        return host.load_instance(directory, module_name="_hermes_user_context_engine.engine",
                                  capture="register_context_engine", base_ref="agent.context_engine:ContextEngine", ctx=ctx)

    try:
        old = load("old")
        old_name = old.name
        hook, = manager.hook_callbacks("post_tool_call")
        # Control when the sweep ends, leaving unload, release and teardown on the real host channel.
        with monkeypatch.context() as patch:
            patch.setattr(manager, "_after_kept_callbacks", defer)
            host._unload("register_context_engine:engine")
        current = load("new")
        assert old_name != current.name

        def released():
            try:
                return old.name is None
            except LookupError:
                return True

        if release_first:
            let_go_of_object(old)
            wait_until(released, what="the host to release its old engine")
        assert hook() == "old"
        finish, = deferred
        finish()
        with pytest.raises(LookupError, match="released"):
            hook()
        if not release_first:
            assert old.compress([]) == ["old"]
            let_go_of_object(old)
        wait_until(lambda: not current.package_loaded(old_name), what="the old package and its siblings to unload")
        assert current.compress([]) == ["new"]
    finally:
        host.shutdown()


_DECLARATIVE_NATIVE_ENGINE = """
import sys
from hermes_sdk import Plugin
from hermes_sdk.providers import ContextEngine

class Engine(ContextEngine):
    name = "decl_native"
    def update_from_response(self, usage): pass
    def should_compress(self, prompt_tokens=None): return False
    def compress(self, messages, *args, **kwargs): return messages
    def clone_for_agent(self): return Engine()

plugin = Plugin()
plugin.provider(Engine())
"""


def test_non_frozen_declarative_category_package_evicted_after_keep_unload_and_drop_stopped(tmp_path):
    import io
    import sys
    from hermes_cli.plugin_host_child import HostRuntime

    plugin_dir = tmp_path / "decl_native"
    plugin_dir.mkdir()
    (plugin_dir / "plugin.yaml").write_text("name: decl_native\nversion: '1.0'\n", encoding="utf-8")
    (plugin_dir / "native.pyd").write_bytes(b"fake-native-extension")
    (plugin_dir / "__init__.py").write_text(_DECLARATIVE_NATIVE_ENGINE, encoding="utf-8")

    runtime = HostRuntime(io.BytesIO(), io.BytesIO())
    try:
        result = runtime.op_load_instance({
            "plugin_key": "register_context_engine:decl_native",
            "path": str(plugin_dir),
            "module_name": "_hermes_user_context_engine.decl_native",
            "capture": "register_context_engine",
            "base": "agent.context_engine:ContextEngine",
            "load": 1,
            "name": "decl_native",
        })
        assert result is not None
        loaded_name = runtime.modules["register_context_engine:decl_native"]
        assert loaded_name in sys.modules
        assert getattr(sys.modules[loaded_name].__loader__, "revision", None) is None

        # Register a callable owned by this plugin so op_unload(keep=True) records kept_modules.
        runtime._remember(("register_context_engine:decl_native", 1), lambda: None)
        runtime.op_unload({"plugin_key": "register_context_engine:decl_native", "keep": True})
        assert loaded_name in runtime.kept_modules
        assert loaded_name in sys.modules

        # Release the engine proxy ref so only kept_modules holds the package, then end the reload.
        runtime.op_release({"refs": [(result["__object__"], True)]})
        runtime.op_drop_stopped({"kept": True})
        assert loaded_name not in sys.modules
    finally:
        runtime.loop.call_soon_threadsafe(runtime.loop.stop)
        runtime.channel.close("test done")
