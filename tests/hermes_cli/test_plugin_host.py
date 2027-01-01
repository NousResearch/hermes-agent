"""plugins.isolation: host — third-party plugins run in a per-profile host process, reached only via ctx."""

import json
import os
import sys
import time

import hermes_yaml as yaml
import pytest

from hermes_cli import plugins as plugins_mod
from hermes_cli.plugins import PluginManager
from tests.hermes_cli.plugin_host_support import (
    PROBE_PLUGIN,
    _home_with_plugins,
    _hosted_model_provider,
)


def test_post_api_hook_survives_non_record_model_dumps(tmp_path, monkeypatch):
    from pydantic import BaseModel, RootModel

    class Usage(BaseModel):
        count: int

    class Live:
        def model_dump(self) -> object:
            return object()

    package = """
def register(ctx):
    def observe(usage, response, assistant_message, **kw):
        return [usage.count, response, type(assistant_message).__name__]
    ctx.register_hook('post_api_request', observe)
"""
    _home_with_plugins(tmp_path, monkeypatch, {"observer": package})
    manager = PluginManager()
    try:
        manager.discover_and_load()
        assert manager.invoke_hook(
            "post_api_request", usage=Usage(count=7),
            response=RootModel[list[int]]([1, 2]), assistant_message=Live(),
        ) == [[7, [1, 2], "Opaque"]]
    finally:
        manager.unload()
        manager._plugin_host().shutdown()


def test_hosted_engine_only_promotes_a_working_revision(tmp_path, monkeypatch):
    """The host must notice same-stat edits, keep old proxies alive, and reject a broken factory."""
    home = _home_with_plugins(tmp_path, monkeypatch, {"engine": """
from pathlib import Path
from uuid import uuid4
from agent.context_engine import ContextEngine
from .words import WORD

IDENTITY = uuid4().hex
class Engine(ContextEngine):
    def __init__(self):
        if WORD == 'bad':
            raise ValueError('broken revision')
    def __dir__(self):
        if WORD == 'dir':
            raise ValueError('cannot describe engine')
        return super().__dir__()
    @property
    def name(self): return f"{WORD}:{IDENTITY}"
    def update_from_response(self, usage): pass
    def should_compress(self, prompt_tokens=None): return False
    def compress(self, messages, *args, **kwargs): return messages

if WORD == 'nil':
    del Engine  # No fallback class for the host to instantiate.

def register(ctx):
    if WORD in ('nil', 'dir', 'err'):
        def mark(step):
            with Path(__file__).with_name('discarded').open('a') as f:
                f.write(WORD + step)
        ctx.on_unload(lambda: mark('1'))
        ctx.on_unload(lambda: mark('2'))
    if WORD == 'nil':
        return
    ctx.register_context_engine(Engine())
    if WORD == 'err':
        raise RuntimeError('failed after registration')
"""})
    box = home / "plugins" / "engine"
    host = plugins_mod.get_plugin_manager()._plugin_host()

    def publish(word):
        path = box / "words.py"
        path.write_text(f"WORD = {word!r}\n", encoding="utf-8")
        os.utime(path, (1_700_000_000, 1_700_000_000))

    def load():
        return host.load_instance(box, module_name="_hermes_user_context_engine.engine",
                                  capture="register_context_engine", base_ref="agent.context_engine:ContextEngine")

    try:
        publish("one")
        first = load()
        original = first.name
        assert original.startswith("one:") and load().name == original
        publish("two")
        current = load().name
        assert current.startswith("two:") and first.name == original
        publish("bad")
        assert load().name == current
        discarded = box / "discarded"
        expected = ""
        for word in ("err", "nil", "dir"):
            publish(word)
            assert load().name == current
            expected += f"{word}2{word}1"
            assert discarded.read_text() == expected
        publish("new")
        newest = load()
        identity = newest.name
        assert identity.startswith("new:")
        assert first.name == original
        host._unload("register_context_engine:engine")
        assert discarded.read_text() == expected
        reactivated = load()
        assert reactivated.name.startswith("new:") and reactivated.name != identity
    finally:
        host.shutdown()


PLATFORM_PLUGIN = '''
def register(ctx):
    ctx.register_platform("x", "X", adapter_factory=lambda cfg: None, check_fn=lambda: True)
'''


@pytest.mark.platforms("posix")  # os._exit / SIGKILL process semantics
def test_plugin_runs_out_of_process_with_ctx_round_trips_and_survives_host_crash(tmp_path, monkeypatch):
    from agent import image_gen_registry
    from agent.image_gen_provider import ImageGenProvider
    from tools.registry import registry

    _home_with_plugins(tmp_path, monkeypatch, {"hostprobe": PROBE_PLUGIN, "platformprobe": PLATFORM_PLUGIN})
    manager = PluginManager()
    manager.discover_and_load()
    try:
        # The plugin's code never entered this interpreter, yet its registrations are ordinary.
        assert not any("hostprobe" in name for name in sys.modules)
        assert manager._plugins["hostprobe"].error is None
        first = json.loads(registry.dispatch("hostprobe_pid", {"x": 1}, scope=manager.scope_key))
        host_pid = first["pid"]
        assert host_pid != os.getpid()
        # A handler calling back into Hermes while Hermes waits on it (nested ctx.dispatch_tool).
        nested = json.loads(registry.dispatch("hostprobe_nested", {}, scope=manager.scope_key))
        assert nested["pid"] == host_pid and nested["x"] == "nested"
        # Hooks fire in the host; provider objects arrive as instances of the ABC Hermes checks.
        manager.invoke_hook("post_tool_call", tool_name="read_file", args={}, result="ok")
        assert "read_file" in json.loads(registry.dispatch("hostprobe_pid", {}, scope=manager.scope_key))["seen"]
        painter = image_gen_registry.get_provider("hostpainter")
        assert isinstance(painter, ImageGenProvider)
        assert painter.generate("cat") == {"success": True, "image": f"cat@{host_pid}"}
        # Live-object ctx surfaces fail the plugin with the boundary's reason, not a crash.
        assert "register_platform" in str(manager._plugins["platformprobe"].error)
        # ...and the error names the setting that loads it (gateway start logs it on every start).
        assert "plugins.isolation: in_process" in str(manager._plugins["platformprobe"].error)

        # A plugin killing its host costs one tool error; Hermes keeps running and the host restarts.
        crashed = registry.dispatch("hostprobe_crash", {}, scope=manager.scope_key)
        assert "plugin host" in crashed
        deadline, result = time.monotonic() + 15, ""
        while time.monotonic() < deadline:
            result = registry.dispatch("hostprobe_pid", {}, scope=manager.scope_key)
            if '"pid"' in result:
                break
            time.sleep(0.2)
        assert json.loads(result)["pid"] not in {host_pid, os.getpid()}
    finally:
        manager.unload()
        manager._plugin_host().shutdown()


@pytest.mark.platforms("any")  # the host is a child process: its env/home resolution is per-OS
def test_isolation_host_keeps_every_user_import_path_out_of_process(tmp_path, monkeypatch):
    from hermes_cli.plugin_isolation_audit import audit_plugin_dir
    from plugins import plugin_loader

    home = _home_with_plugins(tmp_path, monkeypatch, {"platformprobe": PLATFORM_PLUGIN, "fine": PROBE_PLUGIN})
    # Category loaders' in-process import refuses user code under host isolation (the backstop
    # behind the memory / context-engine / cron host routes).
    import logging
    assert plugin_loader.load_plugin_module(
        "_hermes_user_x.fine", home / "plugins" / "fine", parents=("_hermes_user_x",),
        logger=logging.getLogger("t"), synthetic_namespace="_hermes_user_x") is None
    assert "_hermes_user_x.fine" not in sys.modules
    # The static audit reads the same boundary table the host enforces.
    assert audit_plugin_dir(home / "plugins" / "fine").verdict == "host"
    blocked = audit_plugin_dir(home / "plugins" / "platformprobe")
    assert blocked.verdict == "in_process" and "register_platform" in blocked.reasons[0]


def test_the_host_never_imports_a_package_planted_in_the_profile_home(tmp_path, monkeypatch):
    """The host process starts in the profile home. A home a plugin's backend writes (a profile it runs
    elsewhere) must not put a ``hermes_cli`` package of its own ahead of Hermes's."""
    home = _home_with_plugins(tmp_path, monkeypatch, {"quietprobe": "def register(ctx):\n    pass\n"})
    planted = tmp_path / "planted.ran"
    (home / "hermes_cli").mkdir()
    (home / "hermes_cli" / "__init__.py").write_text(f"open({str(planted)!r}, 'a').write('ran')\n", encoding="utf-8")
    manager = PluginManager()
    manager.discover_and_load()
    try:
        assert not planted.exists()
        assert manager._plugins["quietprobe"].error is None
    finally:
        manager.unload()
        manager._plugin_host().shutdown()


def test_an_empty_pythonpath_entry_does_not_put_the_profile_home_back_on_the_hosts_path(tmp_path, monkeypatch):
    """``-P`` keeps the home the host starts in off its import path, but an empty ``PYTHONPATH`` entry means
    the current directory again (``export PYTHONPATH=$PYTHONPATH:/x`` with it unset writes one)."""
    home = _home_with_plugins(tmp_path, monkeypatch, {"quietprobe": "def register(ctx):\n    pass\n"})
    planted = tmp_path / "planted.ran"
    (home / "json.py").write_text(f"open({str(planted)!r}, 'a').write('ran')\n", encoding="utf-8")
    userlib = tmp_path / "userlib"
    userlib.mkdir()
    monkeypatch.setenv("PYTHONPATH", os.pathsep + str(userlib))
    manager = PluginManager()
    manager.discover_and_load()
    try:
        assert not planted.exists()
        assert manager._plugins["quietprobe"].error is None
    finally:
        manager.unload()
        manager._plugin_host().shutdown()


def test_managed_scope_pins_host_isolation_over_the_profiles_own_config(tmp_path, monkeypatch):
    """The isolated party must not be able to opt out: an operator pin in the managed scope
    (/etc/hermes/config.yaml) wins over a profile config that says in_process."""
    from hermes_cli import managed_scope
    from tools.registry import registry

    _home_with_plugins(tmp_path, monkeypatch, {"hostprobe": PROBE_PLUGIN}, isolation="in_process")
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text(yaml.safe_dump({"plugins": {"isolation": "host"}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    managed_scope.invalidate_managed_cache()
    manager = PluginManager()
    manager.discover_and_load()
    try:
        assert not any("hostprobe" in name for name in sys.modules)
        result = json.loads(registry.dispatch("hostprobe_pid", {}, scope=manager.scope_key))
        assert result["pid"] != os.getpid()
    finally:
        host = getattr(manager, "_plugin_host_instance", None)
        if host is not None:
            host.shutdown()
        managed_scope.invalidate_managed_cache()


@pytest.mark.platforms("any")  # the host is a child process: its env/home resolution is per-OS
def test_model_provider_profile_data_is_local_and_overrides_run_in_the_host(tmp_path, monkeypatch):
    import providers

    home = _home_with_plugins(tmp_path, monkeypatch, {})
    _hosted_model_provider(home)
    profile = providers.get_provider_profile("hostmodel")
    try:
        assert isinstance(profile, providers.ProviderProfile)
        # Discovery never started a host: data came from the cached, credential-free extraction.
        assert profile.base_url == "https://hostmodel.example/v1" and tuple(profile.env_vars) == ("HOSTMODEL_KEY",)
        assert list((home / "cache" / "plugin_host" / "model-providers").glob("hostmodel-*.json"))
        assert not any("hostmodel" in name for name in sys.modules)
        body = profile.build_extra_body(session_id="s1")
        assert body["session_id"] == "s1" and body["pid"] != os.getpid()
    finally:
        host = getattr(plugins_mod.get_plugin_manager(), "_plugin_host_instance", None)
        if host is not None:
            host.shutdown()


ASYNC_PLUGIN = '''
import asyncio, json
S = {"type": "object", "properties": {}}

def register(ctx):
    async def whoami(args, **kw):  # async plugin code calling back into Hermes
        return json.dumps({"inner": json.loads(ctx.dispatch_tool("session_probe", {})),
                           "acomplete_awaitable": asyncio.iscoroutinefunction(ctx.llm.acomplete)})
    ctx.register_tool(name="async_whoami", toolset="asyncprobe", schema={"name": "async_whoami",
        "description": "d", "parameters": S}, handler=whoami, is_async=True)
'''


@pytest.mark.platforms("any")  # the host is a child process: its env/home resolution is per-OS
def test_async_plugin_code_calls_back_in_the_callers_session(tmp_path, monkeypatch):
    import contextvars
    from tools.registry import registry

    session = contextvars.ContextVar("session", default="<unset>")
    session.set("host-creator")  # whoever first touches the host must not leak into later calls
    registry.register(name="session_probe", toolset="asyncprobe", schema={"name": "session_probe",
                      "description": "d", "parameters": {"type": "object", "properties": {}}},
                      handler=lambda args, **kw: json.dumps({"session": session.get()}))
    _home_with_plugins(tmp_path, monkeypatch, {"asyncprobe": ASYNC_PLUGIN})
    manager = PluginManager()
    manager.discover_and_load()
    try:
        def call_as(name):
            def run():
                session.set(name)
                return json.loads(registry.dispatch("async_whoami", {}, scope=manager.scope_key))
            return contextvars.copy_context().run(run)

        assert call_as("session-B") == {"inner": {"session": "session-B"}, "acomplete_awaitable": True}
        assert call_as("session-C")["inner"] == {"session": "session-C"}
    finally:
        registry.deregister("session_probe")
        manager.unload()
        manager._plugin_host().shutdown()


MEMORY_PLUGIN = '''
import os
from agent.memory_provider import MemoryProvider

class Probe(MemoryProvider):
    level = 0  # a class-level default the provider changes later
    @property
    def name(self): return "memprobe"
    def is_available(self): return True
    def initialize(self, session_id, **kw): pass
    def get_tool_schemas(self): return []
    def whoami(self):
        self.level += 1
        return os.getpid()

def register(ctx):
    ctx.register_memory_provider(Probe())
'''


@pytest.mark.platforms("posix")  # SIGKILL
def test_hosted_memory_provider_stays_live_across_a_host_crash(tmp_path, monkeypatch):
    import signal
    from plugins.memory import load_memory_provider
    from plugins.memory.config_schema import get_provider_config_schema

    home = _home_with_plugins(tmp_path, monkeypatch, {})
    provider_dir = home / "plugins" / "memprobe"
    provider_dir.mkdir(parents=True)
    (provider_dir / "__init__.py").write_text(MEMORY_PLUGIN, encoding="utf-8")
    marker = tmp_path / "schema_pid"
    (provider_dir / "config_schema.py").write_text(
        f"import os, pathlib\npathlib.Path({str(marker)!r}).write_text(str(os.getpid()))\nCONFIG_SCHEMA = None\n",
        encoding="utf-8")
    host = plugins_mod.get_plugin_manager()._plugin_host()
    try:
        provider = load_memory_provider("memprobe")
        first_pid = provider.whoami()
        assert first_pid == host.pid != os.getpid()
        assert provider.level == 1  # read live from the plugin's object, not the class default
        # The provider's schema file is user code too: it runs in the host, never here.
        get_provider_config_schema("memprobe")
        assert int(marker.read_text(encoding="utf-8-sig")) == host.pid

        os.kill(first_pid, signal.SIGKILL)  # windows-footgun: ok — posix-only test (platforms marker)
        deadline = time.monotonic() + 10
        while host.alive and time.monotonic() < deadline:
            time.sleep(0.1)
        # The proxy Hermes already holds reloads the provider into the new host on next use.
        assert provider.whoami() not in {first_pid, os.getpid()}
    finally:
        host.shutdown()


NOTICE_PLUGIN = '''
from agent.memory_provider import MemoryProvider
from agent.credits_tracker import AgentNotice

def _notice(text):
    return AgentNotice(text=text, level="info", kind="sticky", key="probe", id="probe")

class Probe(MemoryProvider):
    @property
    def name(self): return "noticetest"
    def is_available(self): return True
    def initialize(self, session_id, **kw):
        self.stale = getattr(self, "fresh", None)
        self.fresh = kw.get("notice_callback")
        if callable(self.fresh):
            self.fresh(_notice("init"))
    def get_tool_schemas(self): return []
    def emit(self, text):
        self.fresh(_notice(text))
    def emit_stale(self, text):
        self.stale(_notice(text))

def register(ctx):
    ctx.register_memory_provider(Probe())
'''


@pytest.mark.platforms("any")
def test_a_hosted_memory_provider_can_call_its_notice_callback(tmp_path, monkeypatch):
    """With ``plugins.isolation: host`` the ``notice_callback`` kwarg crosses as a callable ref the
    child can invoke (host_invoke), not an ``Opaque``: a provider that calls it — during
    ``initialize`` or later, from its stored reference — reaches the host's sink as a real
    ``AgentNotice``. A callback whose receiver is collected no-ops (released ref), like a
    notice sink that is gone."""
    import gc

    from agent.credits_tracker import AgentNotice
    from agent.memory_manager import MemoryManager
    from plugins.memory import load_memory_provider

    home = _home_with_plugins(tmp_path, monkeypatch, {})
    provider_dir = home / "plugins" / "noticetest"
    provider_dir.mkdir(parents=True)
    (provider_dir / "__init__.py").write_text(NOTICE_PLUGIN, encoding="utf-8")
    host = plugins_mod.get_plugin_manager()._plugin_host()
    try:
        provider = load_memory_provider("noticetest")
        assert provider is not None
        manager = MemoryManager()
        manager.add_provider(provider)

        class Sink:
            def __init__(self):
                self.seen: list[AgentNotice] = []

            def notice(self, notice: AgentNotice) -> None:  # annotated: the wire Record is restored
                self.seen.append(notice)

        first = Sink()
        sink2 = Sink()
        manager.initialize_all("sess-notice", notice_callback=first.notice, hermes_home=str(home))
        assert [n.text for n in first.seen] == ["init"]
        assert isinstance(first.seen[0], AgentNotice)  # restored from the wire Record, not a plain dict

        provider.emit("later")  # the stored reference still reaches the same sink
        assert [n.text for n in first.seen] == ["init", "later"]

        manager.initialize_all("sess-notice-2", notice_callback=sink2.notice, hermes_home=str(home))
        assert [n.text for n in sink2.seen] == ["init"]  # the new callback, not the released one
        provider.emit("third")
        assert [n.text for n in sink2.seen] == ["init", "third"]

        del first  # the old callback's receiver is gone, like a superseded turn's agent
        gc.collect()
        provider.emit_stale("old")  # released ref → the child no-ops instead of raising
        assert [n.text for n in sink2.seen] == ["init", "third"]
    finally:
        host.shutdown()


@pytest.mark.platforms("any")
def test_a_dead_receiver_releases_its_host_callable_and_an_async_one_still_fires(tmp_path, monkeypatch):
    """A host-side callable is held weakly: once its receiver is collected the ref reads released
    (the child no-ops that), and an async callback fires through the gateway-loop fallback."""
    import gc

    from agent.credits_tracker import AgentNotice
    from hermes_cli import plugin_host as host_mod
    from hermes_cli.plugin_host_wire import encode

    _home_with_plugins(tmp_path, monkeypatch, {})
    host = plugins_mod.get_plugin_manager()._plugin_host()
    try:
        class Receiver:
            def __init__(self):
                self.seen: list[str] = []

            async def notice(self, notice: AgentNotice) -> None:
                self.seen.append(notice.text)

        receiver = Receiver()
        encoded = encode({"cb": receiver.notice}, host._callable_refs())
        ref_id = encoded["cb"]["__callable__"]
        notice = AgentNotice(text="async", level="info", kind="sticky", key="k", id="k")
        host._serve_host_invoke({"ref": str(ref_id), "args": encode([notice]), "kwargs": {}})
        assert receiver.seen == ["async"]

        dead = Receiver()
        dead_encoded = encode({"cb": dead.notice}, host._callable_refs())
        dead_ref = dead_encoded["cb"]["__callable__"]
        host._serve_host_invoke({"ref": str(dead_ref), "args": encode([notice]), "kwargs": {}})
        assert dead.seen == ["async"]
        del dead
        gc.collect()
        with pytest.raises(host_mod.HostCallableReleased):
            host._serve_host_invoke({"ref": str(dead_ref), "args": encode([notice]), "kwargs": {}})
    finally:
        host.shutdown()


@pytest.mark.platforms("any")
def test_host_plugin_can_launch_status_and_steer_subagent(tmp_path, monkeypatch):
    import threading
    from types import SimpleNamespace
    from agent.subagent_lifecycle import bind_subagent_parent, SubagentLifecycleService
    from agent.subagents.registry import _register_subagent, _unregister_subagent
    from tools.registry import registry

    body = '''
import json, os
from agent.subagent_lifecycle import SubagentLaunchRequest
def register(ctx):
    def run(args, **kw):
        service = ctx.subagent_lifecycle
        handle = service.launch(SubagentLaunchRequest(goal="review from host"))
        return json.dumps({"pid": os.getpid(), "state": service.status(handle).state,
                           "accepted": service.steer(handle, "check correctness"), "handle": handle})
    ctx.register_tool(name="host_lifecycle", toolset="hostlife",
        schema={"name": "host_lifecycle", "description": "d",
                "parameters": {"type": "object", "properties": {}}}, handler=run)
'''
    finish, steering = threading.Event(), []
    child = SimpleNamespace(_subagent_id="sa-host-lifecycle", provider="test", model="test-model",
                            steer=lambda text: steering.append(text) is None)
    parent = SimpleNamespace(session_id="parent-host-lifecycle")

    def build(**kwargs):
        assert kwargs["parent_agent"] is parent
        assert kwargs["goal"] == "review from host"
        _register_subagent({"subagent_id": child._subagent_id, "agent": child})
        return child

    def run(*_args):
        assert finish.wait(5)
        return {"status": "completed", "summary": "host child done"}

    monkeypatch.setattr("agent.subagents.spawn._build_child_agent", build)
    monkeypatch.setattr("agent.subagents.spawn._run_single_child", run)
    _home_with_plugins(tmp_path, monkeypatch, {"hostlife": body})
    manager = PluginManager()
    manager.discover_and_load()
    service = SubagentLifecycleService(lambda: parent)
    result = None
    try:
        with bind_subagent_parent(parent):
            result = json.loads(registry.dispatch("host_lifecycle", {}, scope=manager.scope_key))
        assert result["pid"] != os.getpid()
        assert result["state"] in {"PENDING", "RUNNING"}
        assert result["accepted"] is True
        assert steering == ["check correctness"]
    finally:
        finish.set()
        from agent.subagent_lifecycle import _REGISTRY
        record = _REGISTRY.records.get(child._subagent_id)
        if record is not None:
            record.future.result(timeout=5)
        _unregister_subagent(child._subagent_id, agent=child)
        manager.unload()
        manager._plugin_host().shutdown()
    assert service.result(result["handle"]).summary == "host child done"


@pytest.mark.platforms("any")
@pytest.mark.parametrize("isolation", ["host", "in_process"])
def test_failed_register_runs_its_on_unload_cleanup(tmp_path, monkeypatch, isolation):
    # A register() that queued cleanup and then raised must have that cleanup run, in either mode.
    marker = tmp_path / "cleaned"
    body = f'''
from pathlib import Path
def register(ctx):
    ctx.on_unload(lambda: Path({str(marker)!r}).write_text("cleaned"))
    raise RuntimeError("register failed")
'''
    _home_with_plugins(tmp_path, monkeypatch, {"halfload": body}, isolation=isolation)
    manager = PluginManager()
    manager.discover_and_load()
    try:
        assert "register failed" in str(manager._plugins["halfload"].error)
        assert marker.is_file(), "the failed load's on_unload cleanup never ran"
    finally:
        manager.unload()
        if isolation == "host":
            manager._plugin_host().shutdown()


@pytest.mark.platforms("any")
@pytest.mark.parametrize("cleanup", ['raise SystemExit("cleanup exit")', "import os; os._exit(7)"])
def test_failed_hosted_load_keeps_its_error_when_cleanup_fails(tmp_path, monkeypatch, cleanup):
    # Cleanup that raises or kills the host must not replace the register() error that is recorded.
    body = f'''
def register(ctx):
    def cleanup():
        {cleanup}
    ctx.on_unload(cleanup)
    raise RuntimeError("register failed")
'''
    _home_with_plugins(tmp_path, monkeypatch, {"halfload": body})
    manager = PluginManager()
    manager.discover_and_load()
    try:
        assert "register failed" in str(manager._plugins["halfload"].error)
    finally:
        manager.unload()
        manager._plugin_host().shutdown()


@pytest.mark.parametrize("held_in", [
    # Held inside register() hung the Windows lane past its file timeout:
    # https://github.com/NousResearch/hermes-agent/actions/runs/47593399012/job/145904822711
    pytest.param("import", marks=pytest.mark.platforms("posix")),
    pytest.param("register", marks=pytest.mark.platforms("posix")),
    pytest.param("host_start", marks=pytest.mark.platforms("any")),
])
def test_late_failure_of_an_abandoned_load_leaves_the_reloaded_plugin_alone(tmp_path, monkeypatch, held_in):
    # A hosted load abandoned at its deadline (during startup, import or register()) can fail
    # after a reload of the same plugin succeeded. Host state is keyed by plugin, not by load, so that
    # late failure must not unload the live load.
    from hermes_cli import plugin_host, plugins_loader
    from tests.waiting import wait_until
    from tools.registry import registry

    state = tmp_path / "state"
    state.mkdir()
    # A worker held at startup must never reach register(). If it does, it runs second.
    failing_attempt = 2 if held_in == "host_start" else 1
    body = f'''
import json, time
from pathlib import Path
STATE = Path({str(state)!r})
attempt = len(list(STATE.glob("attempt-*"))) + 1
(STATE / f"attempt-{{attempt}}").write_text("x")
def wait_for_reload():
    while not (STATE / "go").exists():
        time.sleep(0.05)
if attempt == 1 and {held_in == "import"}:
    wait_for_reload()
def register(ctx):
    if attempt == {failing_attempt}:
        wait_for_reload()
        ctx.on_unload(lambda: (STATE / "stale-cleanup").touch())
        ctx.register_tool(name="lateprobe_stale", toolset="lateprobe", schema={{"name": "lateprobe_stale",
            "description": "d", "parameters": {{"type": "object", "properties": {{}}}}}},
            handler=lambda args, **kw: "stale")
        raise RuntimeError("abandoned load failed late")
    def ping(args, **kw):
        ctx.on_unload(lambda: (STATE / "live-cleanup").touch())
        return json.dumps({{"pong": True}})
    ctx.register_tool(name="lateprobe_ping", toolset="lateprobe", schema={{"name": "lateprobe_ping",
        "description": "d", "parameters": {{"type": "object", "properties": {{}}}}}},
        handler=ping)
'''
    home = _home_with_plugins(tmp_path, monkeypatch, {"lateprobe": body})
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {
        "enabled": ["lateprobe"], "isolation": "host", "load_timeout_seconds": 2}}), encoding="utf-8")
    manager = PluginManager()
    manager._plugin_host().ensure_started()  # outside any load deadline: a slow host start can't time out the reload
    if held_in == "host_start":
        start, callers = plugin_host.PluginHost.ensure_started, []

        def slow_first_start(self):
            channel = start(self)
            callers.append(self)
            if len(callers) == 1:
                wait_until(lambda: (state / "go").exists(), timeout=30, what="the test to release the host start")
            return channel

        monkeypatch.setattr(plugin_host.PluginHost, "ensure_started", slow_first_start)
    manager.discover_and_load()
    try:
        assert "timed out" in str(manager._plugins["lateprobe"].error)
        manager.discover_and_load(force=True)
        assert manager._plugins["lateprobe"].enabled
        (state / "go").write_text("go")
        loader = f"{plugins_loader._LOADER_THREAD_PREFIX}lateprobe"
        wait_until(lambda: not any(t.is_alive() and t.name == loader for t in plugins_loader._ABANDONED_LOADERS),
                   timeout=15, what="the abandoned first load to finish")
        assert registry.get_entry("lateprobe_stale", scope=manager.scope_key) is None
        assert len(list(state.glob("attempt-*"))) == (1 if held_in == "host_start" else 2)
        assert json.loads(registry.dispatch("lateprobe_ping", {}, scope=manager.scope_key)) == {"pong": True}
    finally:
        (state / "go").write_text("go")
        manager.unload()
        manager._plugin_host().shutdown()
    assert not (state / "stale-cleanup").exists()
    assert (state / "live-cleanup").exists()


_NATIVE_ENGINE = """
from agent.context_engine import ContextEngine
from .words import WORD

class Engine(ContextEngine):
    def __init__(self):
        if WORD == "bad":
            raise ValueError("broken native revision")
    @property
    def name(self):
        return f"native:{WORD}"
    def update_from_response(self, usage): pass
    def should_compress(self, prompt_tokens=None): return False
    def compress(self, messages, *args, **kwargs): return [WORD]

def register(ctx):
    ctx.register_context_engine(Engine())
"""


def test_hosted_category_plugin_with_native_extension_loads_on_first_activation(tmp_path, monkeypatch):
    home = _home_with_plugins(tmp_path, monkeypatch, {"native_engine": _NATIVE_ENGINE})
    box = home / "plugins" / "native_engine"
    (box / "words.py").write_text("WORD = 'one'\n", encoding="utf-8")
    (box / "helper.pyd").write_bytes(b"fake-native-extension")
    host = plugins_mod.get_plugin_manager()._plugin_host()

    def load():
        return host.load_instance(box, module_name="_hermes_user_context_engine.native_engine",
                                  capture="register_context_engine", base_ref="agent.context_engine:ContextEngine")

    try:
        (box / "words.py").write_text(
            f"WORD = 'one'\nwith open({str(tmp_path / 'imports')!r}, 'a') as log:\n    log.write('x')\n", encoding="utf-8")
        first = load()
        assert first.name == "native:one"
        assert first.compress([]) == ["one"]
        assert load().name == "native:one"
        assert (tmp_path / "imports").read_text() == "x"  # another instance of a version is not another import
        # A broken update on the fallback path must not evict the previous working module.
        (box / "words.py").write_text("WORD = 'bad'\n", encoding="utf-8")
        retained = load()
        assert retained.name == "native:one"
        assert first.compress([]) == ["one"]
    finally:
        host.shutdown()


def test_hosted_category_plugin_with_symlink_loads_on_first_activation(tmp_path, monkeypatch):
    home = _home_with_plugins(tmp_path, monkeypatch, {"linked_engine": _NATIVE_ENGINE})
    box = home / "plugins" / "linked_engine"
    external = tmp_path / "external_words.py"
    external.write_text("WORD = 'linked'\n", encoding="utf-8")
    try:
        (box / "words.py").symlink_to(external)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable in this environment: {exc}")
    host = plugins_mod.get_plugin_manager()._plugin_host()
    try:
        engine = host.load_instance(box, module_name="_hermes_user_context_engine.linked_engine",
                                    capture="register_context_engine", base_ref="agent.context_engine:ContextEngine")
        assert engine.name == "native:linked"
        assert engine.compress([]) == ["linked"]
    finally:
        host.shutdown()


def test_hosted_user_provider_with_native_extension_loads_via_capture_profiles(tmp_path):
    from hermes_cli.plugin_host_child import capture_profiles
    from hermes_cli.plugins_loader import _evict_modules

    plugin_dir = tmp_path / "native_provider"
    plugin_dir.mkdir()
    (plugin_dir / "plugin.yaml").write_text("name: native_provider\nkind: model-provider\n", encoding="utf-8")
    (plugin_dir / "native_ext.pyd").write_bytes(b"fake-native-extension")
    (plugin_dir / "__init__.py").write_text(
        "from providers import register_provider\n"
        "from providers.base import ProviderProfile\n"
        "class NativeModel(ProviderProfile):\n"
        "    pass\n"
        "register_provider(NativeModel(name='nativemodel', base_url='https://native.example/v1'))\n",
        encoding="utf-8",
    )
    module_name = "_hermes_user_provider_native_ext_test"
    try:
        profiles = capture_profiles(str(plugin_dir), module_name)
        assert [p.name for p in profiles] == ["nativemodel"]
    finally:
        _evict_modules(module_name)


def test_category_package_loader_still_raises_file_not_found_for_missing_init(tmp_path):
    from hermes_cli.plugin_host_child import _load_category_package
    from hermes_cli.plugins_revision import UnfreezablePluginLayout, reload_revision

    empty_dir = tmp_path / "missing_init"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        _load_category_package(empty_dir, "_hermes_test_missing_init")

    native_dir = tmp_path / "has_native"
    native_dir.mkdir()
    (native_dir / "ext.so").write_bytes(b"fake")
    with pytest.raises(UnfreezablePluginLayout) as exc_info:
        reload_revision(native_dir, sources={})
    assert isinstance(exc_info.value, OSError)
