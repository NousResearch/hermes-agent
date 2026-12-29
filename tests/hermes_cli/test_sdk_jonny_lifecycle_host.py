"""Plugin code that outlives its load: timed-out setup, stale hosted contexts, cached modules and bytecode."""

import json
import logging
import os
import py_compile
import threading
import time

import pytest

import hermes_yaml as yaml
from hermes_cli import plugins
from hermes_cli.plugin_host_wire import HostCallableReleased
from hermes_cli.plugins_loader import _evict_modules, load_package
from tests.hermes_cli.plugin_host_support import _home_with_plugins


def _wait(check, timeout: float = 20) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def _stop(manager) -> None:
    manager.unload()
    if host := manager._running_plugin_host():
        host.shutdown()


def _write(path, source: str, stamp: int) -> None:
    """Keep the same whole-second bytecode timestamp but distinct file revisions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    # Windows rounds 1 ns and 2 ns to the same tick. Milliseconds survive that rounding.
    ns = 1_700_000_000_000_000_000 + stamp * 1_000_000
    os.utime(path, ns=(ns, ns))


_SLOW = """
import asyncio, os, time
from pathlib import Path
from hermes_sdk import Plugin

BOX = Path(__file__).parent
plugin = Plugin()

def stall():
    (BOX / "stalled").touch()
    while not (BOX / "resume").exists():
        time.sleep(0.02)

async def beat():
    (BOX / "beating").touch()
    try:
        await asyncio.Event().wait()
    finally:
        (BOX / "stopped").touch()

@plugin.setup
def start(ctx):
    AT_START
    ctx.on_cleanup(lambda: (BOX / "released").touch())
    try:
        ctx.spawn(beat())
        (BOX / "spawned").touch()
        while not (BOX / "beating").exists():
            time.sleep(0.02)
    except RuntimeError:
        pass
    (BOX / "ready").touch()
    return lambda: (BOX / "cleaned").touch()

@plugin.tool
def slow_probe(): return "late"

AT_IMPORT
"""


def _load_stalling_plugin(manager, mode):
    # The deadline must expire inside the plugin, not during the host's startup handshake.
    if mode == "host":
        manager._plugin_host().ensure_started()
    manager.discover_and_load(force=True)


@pytest.mark.parametrize("mode", ["in_process", "host"])
@pytest.mark.parametrize("where", ["AT_IMPORT", "AT_START"])
def test_setup_that_outlives_its_deadline_leaves_nothing_running(tmp_path, monkeypatch, mode, where):
    source = _SLOW.replace(where, "stall()").replace("AT_IMPORT", "").replace("AT_START", "pass")
    home = _home_with_plugins(tmp_path, monkeypatch, {"slow": source}, isolation=mode)
    box = home / "plugins" / "slow"
    (home / "config.yaml").write_text(yaml.safe_dump(
        {"plugins": {"enabled": ["slow"], "isolation": mode, "load_timeout_seconds": 3}}), encoding="utf-8")
    manager = plugins.get_plugin_manager()
    try:
        _load_stalling_plugin(manager, mode)
        assert (box / "stalled").exists()
        [failed] = manager.failed_loads()
        assert "timed out" in failed.error
        workers = [t for t in threading.enumerate() if t.name == "plugin-load:slow"]
        (box / "resume").touch()
        for worker in workers:
            worker.join(20)
            assert not worker.is_alive()

        from tools.registry import registry
        assert registry.get_entry("slow_probe") is None
        ran = where == "AT_START"  # a load that times out before setup never runs it
        assert (box / "ready").exists() == ran
        if ran:  # to its end, after the deadline: everything it started is released
            assert (box / "released").exists() and (box / "cleaned").exists()
            if (box / "spawned").exists():
                _wait((box / "stopped").exists)
        assert not [t for t in threading.enumerate() if t.name == "plugin:slow" and t.is_alive()]
    finally:
        (box / "resume").touch()
        _stop(manager)


def test_hosted_setup_that_outlives_a_replacement_load_leaves_nothing_running(tmp_path, monkeypatch):
    home = _home_with_plugins(tmp_path, monkeypatch, {
        "slow": _SLOW.replace("AT_START", "stall()").replace("AT_IMPORT", "")})
    box = home / "plugins" / "slow"
    (home / "config.yaml").write_text(yaml.safe_dump(
        {"plugins": {"enabled": ["slow"], "isolation": "host", "load_timeout_seconds": 3}}), encoding="utf-8")
    manager = plugins.get_plugin_manager()
    try:
        _load_stalling_plugin(manager, "host")
        assert manager.failed_loads() and (box / "stalled").exists()
        (box / "__init__.py").write_text(
            "from hermes_sdk import Plugin\nplugin = Plugin()\n@plugin.tool\ndef slow_probe(): return 'new'\n",
            encoding="utf-8")
        manager.discover_and_load(force=True)
        assert not manager.failed_loads()
        (box / "resume").touch()
        _wait((box / "ready").exists)
        _wait((box / "released").exists)
        _wait((box / "cleaned").exists)
        if (box / "spawned").exists():
            _wait((box / "stopped").exists)
        from tools.calls import handle_function_call
        assert "new" in handle_function_call("slow_probe", {})
    finally:
        (box / "resume").touch()
        _stop(manager)


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_replacing_a_timed_out_load_releases_what_its_setup_registered_before_the_deadline(tmp_path, monkeypatch, mode):
    source = _SLOW.replace("AT_IMPORT", "").replace("AT_START", """(BOX / "started").touch()
    def check():
        while not (BOX / "check").exists():
            time.sleep(0.02)
        try:
            ctx.services.data_dir
        except RuntimeError:
            (BOX / "disposed").touch()
        (BOX / "checked").touch()
    import threading
    threading.Thread(target=check, daemon=True).start()""")
    source = source.replace("lambda: (BOX / \"released\").touch()", "lambda: (BOX / \"released\").open(\"a\").write(\"x\")")
    source = source.replace("    (BOX / \"ready\")", "    stall()\n    (BOX / \"ready\")")
    home = _home_with_plugins(tmp_path, monkeypatch, {"slow": source}, isolation=mode)
    box = home / "plugins" / "slow"
    (home / "config.yaml").write_text(yaml.safe_dump(
        {"plugins": {"enabled": ["slow"], "isolation": mode, "load_timeout_seconds": 3}}), encoding="utf-8")
    manager = plugins.get_plugin_manager()
    try:
        _load_stalling_plugin(manager, mode)
        assert manager.failed_loads() and (box / "stalled").exists()
        workers = [t for t in threading.enumerate() if t.name == "plugin-load:slow"]
        assert workers
        (box / "__init__.py").write_text(
            "from pathlib import Path\nfrom hermes_sdk import Plugin\nplugin = Plugin()\n"
            "@plugin.setup\ndef start(ctx): return lambda: (Path(__file__).parent / 'new-cleaned').touch()\n"
            "@plugin.tool\ndef slow_probe(): return 'new'\n", encoding="utf-8")
        manager.discover_and_load(force=True)
        assert not manager.failed_loads()
        (box / "resume").touch()
        for worker in workers:
            worker.join(20)
            assert not worker.is_alive()
        (box / "check").touch()
        _wait((box / "checked").exists)
        expected = ["started", "ready", "stopped", "released", "cleaned", "disposed"]
        assert [name for name in expected if (box / name).exists()] == expected
        assert not (box / "new-cleaned").exists()
        from tools.calls import handle_function_call
        assert "new" in handle_function_call("slow_probe", {})
        manager.unload("slow")
        assert (box / "new-cleaned").exists()
        assert (box / "released").read_text() == "x"  # once, although the unload holds it too
    finally:
        (box / "resume").touch()
        (box / "check").touch()
        _stop(manager)


def test_activation_of_an_abandoned_load_disposes_its_services_without_running_setup(tmp_path, monkeypatch):
    from hermes_cli.plugin_sdk.activation import Activation
    from hermes_sdk import Plugin

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    manager = plugins.PluginManager(scope_key=str(tmp_path), owner_home=tmp_path)
    ctx = plugins.PluginContext(plugins.PluginManifest(name="late", path=str(tmp_path)), manager)
    declaration, ran = Plugin(), []
    declaration.setup(lambda setup: ran.append(setup))
    activation = Activation(ctx)
    ctx._abandon_load()
    activation.start(declaration)
    assert ran == []
    with pytest.raises(RuntimeError):
        activation.services.state.get("k")


def test_abandoned_setup_waits_for_a_running_cleanup_before_disposing_its_services(tmp_path, monkeypatch):
    from hermes_cli.plugin_sdk.activation import Activation, _once
    from hermes_sdk import Plugin

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    manager = plugins.PluginManager(scope_key=str(tmp_path), owner_home=tmp_path)
    ctx = plugins.PluginContext(plugins.PluginManifest(name="late", path=str(tmp_path)), manager)
    declaration, activation, seen = Plugin(), Activation(ctx), []
    in_setup, finish_setup, in_cleanup, finish_cleanup = (threading.Event() for _ in range(4))

    @declaration.setup
    def start(setup):
        def save():
            in_cleanup.set()
            finish_cleanup.wait(20)
            setup.services.state.set("saved", True)
            seen.append({"saved": setup.services.state.get("saved")})

        setup.on_cleanup(save)
        in_setup.set()
        finish_setup.wait(20)

    worker = threading.Thread(target=activation.start, args=(declaration,), daemon=True)
    unload = threading.Thread(target=manager.unload, args=("late",), daemon=True)
    try:
        worker.start()
        assert in_setup.wait(20)
        ctx._abandon_load()
        unload.start()
        assert in_cleanup.wait(20)
        finish_setup.set()
        worker.join(0.5)  # returns early only when setup did not wait for the running cleanup
        finish_cleanup.set()
        for thread in (worker, unload):
            thread.join(20)
            assert not thread.is_alive()
    finally:
        finish_setup.set()
        finish_cleanup.set()
    assert seen == [{"saved": True}]
    with pytest.raises(RuntimeError):
        activation.services.state.get("saved")

    runs = []

    def reenter():
        runs.append("ran")
        release()

    release = _once(reenter)
    nested = threading.Thread(target=release, daemon=True)
    nested.start()
    nested.join(20)
    assert not nested.is_alive() and runs == ["ran"]


def test_a_cleanup_in_the_setup_thread_may_take_the_discovery_lock_the_unload_holds(tmp_path, monkeypatch):
    from hermes_cli.plugin_sdk.activation import Activation
    from hermes_sdk import Plugin

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    manager = plugins.PluginManager(scope_key=str(tmp_path), owner_home=tmp_path)
    ctx = plugins.PluginContext(plugins.PluginManifest(name="late", path=str(tmp_path)), manager)
    declaration, activation, seen = Plugin(), Activation(ctx), []
    in_setup, finish_setup, in_cleanup, unloaded = (threading.Event() for _ in range(4))

    @declaration.setup
    def start(setup):
        def save():
            in_cleanup.set()
            seen.append(manager.holds_stream())
            unloaded.wait(20)  # the unload has already asked for the services to be disposed
            setup.services.state.set("saved", True)
            seen.append(setup.services.state.get("saved"))

        setup.on_cleanup(save)
        in_setup.set()
        finish_setup.wait(20)

    def unload():
        with manager._discovery_lock:
            finish_setup.set()
            assert in_cleanup.wait(20)
            manager.unload("late")
        unloaded.set()

    worker = threading.Thread(target=activation.start, args=(declaration,), daemon=True)
    loader = threading.Thread(target=unload, daemon=True)
    worker.start()
    assert in_setup.wait(20)
    ctx._abandon_load()
    loader.start()
    for thread in (loader, worker):
        thread.join(2)
        assert not thread.is_alive()
    assert manager._discovery_lock.acquire(timeout=1)
    manager._discovery_lock.release()
    assert seen == [False, True]
    with pytest.raises(RuntimeError):
        activation.services.state.get("saved")


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_cleanup_can_save_state_and_later_calls_of_that_load_are_refused(tmp_path, monkeypatch, mode):
    home = _home_with_plugins(tmp_path, monkeypatch, {"bye": """
from hermes_sdk import Plugin
plugin = Plugin()

@plugin.setup
def start(ctx):
    ctx.on_cleanup(lambda: ctx.services.state.set("bye", True))
"""}, isolation=mode)
    manager = plugins.get_plugin_manager()
    try:
        manager.discover_and_load(force=True)
        assert not manager.failed_loads()
        host = manager._running_plugin_host()
        assert (host is not None) == (mode == "host")
        load = host._loads["bye"] if host else None
        manager.unload("bye")
        ctx = plugins.PluginContext(plugins.PluginManifest(name="bye", path=str(home / "plugins" / "bye")), manager)
        assert ctx.state.get("bye") is True
        if host:
            assert not host._retiring
            write = {"plugin": "bye", "load": load, "facade": "state", "method": "set", "args": ["bye", "stale"]}
            with pytest.raises(LookupError):
                host._serve_facade(write)
            manager.discover_and_load(force=True)
            assert host._loads["bye"] != load
            for stale in (load, None):
                with pytest.raises(HostCallableReleased):
                    host._serve_facade({**write, "load": stale})
            assert ctx.state.get("bye") is True
    finally:
        _stop(manager)


_LATE_REGISTRATIONS = """
import json
from pathlib import Path

BOX = Path(__file__).parent

def register(ctx):
    ctx.set_config("greeting", "hello")
    def bye():
        said = {
            "hook": ctx.register_hook("pre_tool_call", lambda **kw: None),
            "tool": ctx.register_tool(name="late_probe", toolset="late", handler=lambda args, **kw: "late",
                                      schema={"name": "late_probe", "description": "d",
                                              "parameters": {"type": "object", "properties": {}}}),
            "subscribe": ctx.subscribe("other:event", lambda payload: None),
            "read": ctx.get_config("greeting"),
        }
        ctx.set_config("greeting", "bye")
        ctx.state.set("bye", True)
        said["saved"] = [ctx.get_config("greeting"), ctx.state.get("bye")]
        (BOX / "said").write_text(json.dumps(said, default=repr))
    ctx.on_unload(bye)
"""


def test_hosted_cleanup_can_use_its_ctx_but_registers_nothing(tmp_path, monkeypatch, caplog):
    home = _home_with_plugins(tmp_path, monkeypatch, {"late": _LATE_REGISTRATIONS})
    manager = plugins.get_plugin_manager()
    try:
        manager.discover_and_load(force=True)
        assert not manager.failed_loads()
        manager.unload("late")
        assert not manager._hooks.get("pre_tool_call")
        assert not manager._subscriptions.get("other:event")
        from tools.registry import registry
        assert registry.get_entry("late_probe") is None
        caplog.clear()
        manager.invoke_hook("pre_tool_call", tool_name="read_file", args={})
        assert not caplog.records  # a hook left behind would fail here: its plugin is no longer loaded
        assert json.loads((home / "plugins" / "late" / "said").read_text()) == {
            "hook": None, "tool": None, "subscribe": None, "read": "hello", "saved": ["bye", True]}
    finally:
        _stop(manager)


_STALE = """
import threading, time
from pathlib import Path

BOX = Path(__file__).parent

def register(ctx):
    ctx.state.set("who", VERSION)
    if VERSION != "one":
        return
    ctx.state.get("who")  # the handle has already learned that ``get`` and ``set`` are methods
    def later():
        while not (BOX / "resume").exists():
            time.sleep(0.02)
        said = []
        for use in (lambda: ctx.state.set("who", "stale"), lambda: ctx.set_config("who", "stale"),
                    lambda: ctx.state.get("who")):
            try:
                said.append(repr(use()))
            except LookupError as exc:
                said.append(type(exc).__name__)
        (BOX / "said.tmp").write_text(",".join(said))
        (BOX / "said.tmp").rename(BOX / "said")
    threading.Thread(target=later, daemon=True).start()
"""


def test_context_of_a_replaced_hosted_load_cannot_write_state(tmp_path, monkeypatch):
    home = _home_with_plugins(tmp_path, monkeypatch, {"keeper": 'VERSION = "one"\n' + _STALE})
    box = home / "plugins" / "keeper"
    manager = plugins.get_plugin_manager()
    try:
        manager.discover_and_load(force=True)
        assert not manager.failed_loads()
        (box / "__init__.py").write_text('VERSION = "second"\n' + _STALE, encoding="utf-8")
        manager.discover_and_load(force=True)
        assert not manager.failed_loads()
        (box / "resume").touch()
        _wait((box / "said").exists)
        assert (box / "said").read_text() == "HostCallableReleased,None,HostCallableReleased"
        ctx = manager._plugin_host()._contexts["keeper"]
        assert ctx.state.get("who") == "second"
        assert ctx.get_config("who") is None
    finally:
        _stop(manager)


_ENGINE = """
from uuid import uuid4
from agent.context_engine import ContextEngine
from .words import WORD

IDENTITY = uuid4().hex

class Engine(ContextEngine):
    @property
    def name(self): return f"{WORD}:{IDENTITY}"
    def update_from_response(self, usage): pass
    def should_compress(self, prompt_tokens=None): return False
    def compress(self, messages, *args, **kwargs): return messages

def register(ctx):
    ctx.register_context_engine(Engine())
"""


def test_hosted_category_plugin_is_imported_again_after_an_update_or_unload(tmp_path, monkeypatch):
    home = _home_with_plugins(tmp_path, monkeypatch, {"engine": _ENGINE})
    box = home / "plugins" / "engine"
    _write(box / "words.py", "WORD = 'one'\n", 1)
    manager = plugins.get_plugin_manager()
    host = manager._plugin_host()

    def load():
        engine = host.load_instance(box, module_name="_hermes_user_context_engine.engine",
                                    capture="register_context_engine", base_ref="agent.context_engine:ContextEngine")
        return engine.name.split(":")

    try:
        word, identity = load()
        assert word == "one"
        assert load() == ["one", identity]  # a fresh instance of the same version: one module body
        _write(box / "words.py", "WORD = 'two'\n", 2)
        word, updated = load()
        assert word == "two" and updated != identity
        [key] = host._loads
        host._unload(key)
        word, reloaded = load()
        assert word == "two" and reloaded != updated
    finally:
        _stop(manager)


def test_reload_reads_every_submodule_from_source(tmp_path):
    box, name = tmp_path / "pack", "hermes_plugins.stale_bytecode"
    submodules = ["flat.py", "nested/__init__.py", "nested/deep.py", "loose/part.py"]  # loose/ has no __init__

    def publish(word: str, stamp: int) -> None:
        for relative in submodules:
            _write(box / relative, f"WORD = {word!r}\n", stamp)

    def words() -> list[str]:
        module = load_package(box, name)
        return [module.flat, module.nested, module.deep, module.part]

    _write(box / "__init__.py", (
        "from hermes_sdk import Plugin\nplugin = Plugin()\nfrom .flat import WORD as flat\n"
        "from .nested import WORD as nested\nfrom .nested.deep import WORD as deep\nfrom .loose.part import WORD as part\n"
    ), 0)
    try:
        publish("one", 1)
        for relative in submodules:
            py_compile.compile(str(box / relative), doraise=True)
        assert words() == ["one"] * 4
        publish("two", 2)
        assert words() == ["two"] * 4
    finally:
        _evict_modules(name)


def test_register_only_plugin_notice_stays_out_of_the_error_log(caplog):
    from hermes_cli.plugin_sdk import LegacyNotices

    with caplog.at_level(logging.INFO, logger="hermes_cli.plugins"):
        LegacyNotices().report("plain", "user")
    [record] = [r for r in caplog.records if "uses register(ctx)" in r.getMessage()]
    assert record.levelno == logging.INFO
