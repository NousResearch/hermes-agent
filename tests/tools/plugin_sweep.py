"""A real, temporary plugin with a controllable gap in force discovery."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event

from hermes_cli import plugins

NAME = "sweep_probe"
TOOLSET = "sweep-probe"
PLUGIN = """
from tests.tools.plugin_sweep import answer

def register(ctx):
    ctx.register_tool(name="sweep_probe", toolset="sweep-probe", handler=answer,
                      schema={"name": "sweep_probe", "description": "Probe",
                              "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}}})
"""


def answer(args):
    return '{"ok": true}'


@contextmanager
def installed_probe(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(tmp_path / "none"))
    monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "0")
    folder = tmp_path / "plugins" / "probe"
    folder.mkdir(parents=True)
    (folder / "plugin.yaml").write_text("name: probe\nversion: 0.1.0\n")
    (folder / "__init__.py").write_text(PLUGIN)
    (tmp_path / "config.yaml").write_text("plugins:\n  enabled: [probe]\n")
    manager = plugins.PluginManager()
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: manager)
    manager.discover_and_load()
    try:
        yield manager
    finally:
        manager.unload()


@contextmanager
def paused_reload(manager, monkeypatch):
    entered, release = Event(), Event()
    discover = manager._discover_and_load_inner

    def pause():
        entered.set()
        assert release.wait(15)
        return discover()

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as pool:
        patch.setattr(manager, "_discover_and_load_inner", pause)
        sweep = pool.submit(manager.discover_and_load, force=True)
        try:
            assert entered.wait(10)
            yield release
        finally:
            release.set()
            sweep.result(timeout=10)
