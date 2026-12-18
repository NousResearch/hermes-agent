"""Exercise dual-kind plugins through the real general and memory loaders, and the hooks of the
memory provider ``memory.provider`` selects from plugin discovery on (each in its own process: the
plugin managers and the discovery state are per process)."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from hermes_cli.plugins import get_plugin_manager
from plugins.memory import load_memory_provider


def _install(home, monkeypatch, *, label="first", enabled=True):
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(home / "empty"))
    monkeypatch.delenv("HERMES_ENABLE_PROJECT_PLUGINS", raising=False)
    monkeypatch.chdir(home)
    (home / "config.yaml").write_text(
        f"plugins:\n  enabled: {'[dual]' if enabled else '[]'}\nmemory:\n  provider: dual\n"
    )
    plugin = home / "plugins" / "dual"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: dual\nversion: 1.0.0\nkind: standalone\n")
    (plugin / "values.py").write_text(f"LABEL = {label!r}\n")
    (plugin / "__init__.py").write_text(textwrap.dedent('''\
        from agent.memory_provider import MemoryProvider
        from .values import LABEL

        class Provider(MemoryProvider):
            name = "dual"
            def is_available(self): return True
            def initialize(self, session_id, **kwargs): pass
            def get_tool_schemas(self): return []

        def make_hook(label):
            def callback(**kwargs):
                return {"context": label}
            return callback

        def register(ctx):
            ctx.register_memory_provider(Provider())
            ctx.register_hook("pre_llm_call", make_hook(LABEL))
            ctx.register_hook("pre_llm_call", make_hook("second"))
    '''))
    return get_plugin_manager()


def _contexts(manager):
    return manager.invoke_hook("pre_llm_call", session_id="")


@pytest.mark.parametrize("order", ["plugin-first", "memory-first", "memory-only"])
def test_dual_kind_plugin_hooks_run_once(tmp_path, monkeypatch, order):
    manager = _install(tmp_path, monkeypatch, enabled=order != "memory-only")
    try:
        if order == "plugin-first":
            manager.discover_and_load()
        provider = load_memory_provider("dual")
        assert provider is not None and provider.name == "dual"
        if order == "memory-first":
            manager.discover_and_load()
        expected = [{"context": "first"}, {"context": "second"}]
        assert _contexts(manager) == expected
        # New provider instances must not append another fallback hook group.
        assert load_memory_provider("dual") is not provider
        assert _contexts(manager) == expected
        manager.unload()
        assert _contexts(manager) == []
        assert not manager._memory_hook_registrations
        if order != "memory-only":
            manager.discover_and_load(force=True)
        assert load_memory_provider("dual") is not None
        assert _contexts(manager) == expected
    finally:
        manager.unload()


def test_same_name_different_sources_are_not_suppressed(tmp_path, monkeypatch):
    import shutil

    home = tmp_path / "home"
    manager = _install(home, monkeypatch)
    project = tmp_path / "project"
    source = project / ".hermes" / "plugins" / "dual"
    shutil.copytree(home / "plugins" / "dual", source)
    (source / "values.py").write_text('LABEL = "project"\n')
    monkeypatch.chdir(project)
    monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")
    try:
        assert load_memory_provider("dual") is not None
        manager.discover_and_load()
        assert _contexts(manager) == [
            {"context": "first"}, {"context": "second"},
            {"context": "project"}, {"context": "second"},
        ]
    finally:
        manager.unload()


@pytest.mark.parametrize("order", ["plugin-first", "memory-first"])
def test_reexported_register_uses_plugin_source(tmp_path, monkeypatch, order):
    manager = _install(tmp_path, monkeypatch)
    plugin = tmp_path / "plugins" / "dual"
    original = plugin / "__init__.py"
    (plugin / "implementation.py").write_text(original.read_text())
    original.write_text("from .implementation import register, Provider  # MemoryProvider\n")
    try:
        if order == "plugin-first":
            manager.discover_and_load()
        assert load_memory_provider("dual") is not None
        if order == "memory-first":
            manager.discover_and_load()
        assert _contexts(manager) == [{"context": "first"}, {"context": "second"}]
    finally:
        manager.unload()


_ROOT = Path(__file__).resolve().parents[2]

# A memory provider answering ``pre_llm_call`` (with the process it ran in) and ``pre_gateway_dispatch``.
_PROVIDER = '''\
import os

from agent.memory_provider import MemoryProvider

NAME = {name!r}


class Provider(MemoryProvider):
    name = NAME

    def is_available(self):
        return True

    def initialize(self, session_id, **kwargs):
        pass

    def get_tool_schemas(self):
        return []


def _context(session_id=None, **kwargs):
    return {{"context": NAME, "session_id": session_id, "pid": os.getpid()}}


def _dispatch(event=None, **kwargs):
    return {{"action": "rewrite", "text": NAME + " saw " + event.text}}


def register(ctx):
    ctx.register_memory_provider(Provider())
    ctx.register_hook("pre_llm_call", _context)
    ctx.register_hook("pre_gateway_dispatch", _dispatch)
'''

_PLAIN_PLUGIN = '''\
import os


def register(ctx):
    ctx.register_hook("pre_llm_call", lambda session_id=None, **kwargs: {
        "context": "plain", "session_id": session_id, "pid": os.getpid()})
'''

# A provider whose prompt section reads what initialize() set on its instance.
_SECTION_PROVIDER = '''\
from agent.memory_provider import MemoryProvider


class Provider(MemoryProvider):
    name = "chosen"
    session = None

    def is_available(self):
        return True

    def initialize(self, session_id, **kwargs):
        self.session = session_id

    def get_tool_schemas(self):
        return []

    def section(self, info):
        return "chosen:" + str(self.session)


def register(ctx):
    provider = Provider()
    ctx.register_memory_provider(provider)
    ctx.register_system_prompt_section("chosen-state", provider.section)
'''

_SLOW_PROVIDER = _PROVIDER + '''

_register = register


def register(ctx):
    import time
    _register(ctx)
    time.sleep(60)
'''

_CHILD = '''\
import asyncio
import json
import logging
import os
import sys
import threading

from hermes_cli import plugins

warnings = []


class _Collect(logging.Handler):
    def emit(self, record):
        warnings.append(record.getMessage())


logging.getLogger().addHandler(_Collect(logging.WARNING))


def contexts():
    """Who answers pre_llm_call through the module entry, which discovers the home on first use."""
    results = plugins.invoke_hook("pre_llm_call", session_id="s1", user_message="hi", platform="discord")
    return [r["context"] + ("" if r["pid"] == os.getpid() else "@host")
            for r in results if isinstance(r, dict) and r.get("session_id") == "s1"]


def first_message():
    from gateway.config import Platform
    from gateway.platforms.event import MessageEvent
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource
    event = MessageEvent(text="hello", message_id="m1", source=SessionSource(
        platform=Platform.DISCORD, chat_id="c1", user_id="u1", chat_type="group"))
    runner = object.__new__(GatewayRunner)
    return {"text": asyncio.run(runner._hm_pre_gateway_dispatch_hook(event, event.source)).text}


def force():
    from plugins.memory import load_memory_provider
    plugins.discover_plugins()
    load_memory_provider("chosen")  # what the first agent build does
    before = contexts()
    plugins.discover_plugins(force=True)
    return {"before": before, "after": contexts()}


def listing():
    from plugins.memory import discover_memory_providers, load_memory_provider
    plugins.discover_plugins()
    listed = sorted(name for name, _description, _available in discover_memory_providers())
    load_memory_provider("other")  # a dashboard panel reading another provider's settings
    return {"listed": listed, "contexts": contexts()}


def selected_later():
    from plugins.memory import load_memory_provider
    plugins.discover_plugins()
    with open(os.path.join(os.environ["HERMES_HOME"], "config.yaml"), "w") as config:
        config.write("memory:\\n  provider: chosen\\n")
    load_memory_provider("chosen", register_skills=False)  # the gateway's identity-signature read
    return {"contexts": contexts()}


def homes():
    from agent.runtime_scope import bind_profile_scope
    first = contexts()
    with bind_profile_scope(sys.argv[2], hydrate_secrets=False):
        other = contexts()
    return {"a": first, "b": other, "a_again": contexts()}


def failing():
    plugins.discover_plugins()
    return {"contexts": contexts(), "warned": any("broken" in w for w in warnings)}


def hosted():
    done = threading.Event()
    threading.Thread(target=lambda: (plugins.discover_plugins(), done.set()), daemon=True).start()
    if not done.wait(90):
        print(json.dumps({"deadlock": True}), flush=True)
        os._exit(0)
    try:
        return {"deadlock": False, "contexts": contexts()}
    finally:
        for manager in plugins._known_plugin_managers():
            host = getattr(manager, "_plugin_host_instance", None)
            if host is not None:
                host.shutdown()


def agent_build():
    from plugins.memory import load_memory_provider
    plugins.discover_plugins()
    load_memory_provider("chosen").initialize("S1")  # what an agent build does
    sections = [s.content for s in plugins.render_system_prompt_sections({})]
    return {"sections": sections, "clashed": any("already registered" in w for w in warnings)}


def slow():
    import time
    started = time.monotonic()
    plugins.discover_plugins()
    return {"returned_early": time.monotonic() - started < 30, "warned": any("chosen" in w for w in warnings)}


def unselected():
    plugins.discover_plugins()
    imported = os.path.exists(os.path.join(os.environ["HERMES_HOME"], "plugins", "idle", "imported"))
    return {"contexts": contexts(), "imported": imported}


def go_live():
    import time
    from hermes_cli.plugins_activation import go_live_outcome
    plugins.discover_plugins()
    in_the_pass = []  # who answers when the go-live pass reports the reloaded plugin, its lock still held
    plugins.get_plugin_manager().on_plugins_reloaded(lambda keys: in_the_pass.append(contexts()))
    started = time.monotonic()
    go_live_outcome("plain")  # what installing, enabling or updating a plugin runs
    returned_early = time.monotonic() - started < 10
    for thread in threading.enumerate():
        if thread.name.startswith("memory-provider-hooks-"):
            thread.join(60)
    try:
        return {"returned_early": returned_early, "in_the_pass": in_the_pass, "after": contexts(),
                "warned": any("did not load" in w for w in warnings)}
    finally:
        for manager in plugins._known_plugin_managers():
            host = getattr(manager, "_plugin_host_instance", None)
            if host is not None:
                host.shutdown()


SCENARIOS = {"first_message": first_message, "force": force, "listing": listing,
             "selected_later": selected_later, "homes": homes, "failing": failing, "hosted": hosted,
             "agent_build": agent_build, "slow": slow, "unselected": unselected, "go_live": go_live}
print(json.dumps(SCENARIOS[sys.argv[1]]()), flush=True)
'''


def _home(path: Path, *, selected=None, config="", **sources) -> Path:
    """A Hermes home whose user plugins dir holds ``sources`` (directory name -> ``__init__.py``) and
    whose config selects ``selected`` as ``memory.provider``."""
    for name, source in sources.items():
        (path / "plugins" / name).mkdir(parents=True)
        (path / "plugins" / name / "__init__.py").write_text(source)
    if "plain" in sources:
        (path / "plugins" / "plain" / "plugin.yaml").write_text("name: plain\nversion: 1.0.0\n")
        config += "plugins:\n  enabled: [plain]\n"
    if selected:
        config += f"memory:\n  provider: {selected}\n"
    (path / "config.yaml").write_text(config)
    return path


def _run(home: Path, scenario: str, *args: str) -> dict:
    """Run one scenario of ``_CHILD`` in a fresh process under ``home``."""
    (home.parent / "os-home").mkdir(exist_ok=True)
    (home.parent / "no-bundled").mkdir(exist_ok=True)
    env = {**os.environ, "HERMES_HOME": str(home), "HOME": str(home.parent / "os-home"),
           "HERMES_BUNDLED_PLUGINS": str(home.parent / "no-bundled")}
    env.pop("HERMES_ENABLE_PROJECT_PLUGINS", None)
    proc = subprocess.run([sys.executable, "-c", _CHILD, scenario, *args], cwd=_ROOT, env=env,
                          capture_output=True, text=True, timeout=240, stdin=subprocess.DEVNULL, check=False)
    returncode, stderr = proc.returncode, proc.stderr[-4000:]
    assert returncode == 0, stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_selected_provider_hook_sees_the_first_gateway_message(tmp_path):
    """No agent was built yet: ``pre_gateway_dispatch`` of the first message still reaches the provider."""
    home = _home(tmp_path / "home", selected="chosen", chosen=_PROVIDER.format(name="chosen"))
    assert _run(home, "first_message") == {"text": "chosen saw hello"}


def test_forced_rediscovery_keeps_the_selected_provider_hooks(tmp_path):
    home = _home(tmp_path / "home", selected="chosen", chosen=_PROVIDER.format(name="chosen"))
    assert _run(home, "force") == {"before": ["chosen"], "after": ["chosen"]}


def test_listing_or_reading_other_providers_hooks_none_of_them_in(tmp_path):
    home = _home(tmp_path / "home", selected="chosen", chosen=_PROVIDER.format(name="chosen"),
                 other=_PROVIDER.format(name="other"))
    assert _run(home, "listing") == {"listed": ["chosen", "other"], "contexts": ["chosen"]}


def test_selected_provider_hooks_in_whatever_register_skills_says(tmp_path):
    """Selected after this home's discovery ran: the first load of it registers its hooks, even one
    that registers no skills."""
    home = _home(tmp_path / "home", chosen=_PROVIDER.format(name="chosen"))
    assert _run(home, "selected_later") == {"contexts": ["chosen"]}


def test_each_home_hooks_in_its_own_selected_provider(tmp_path):
    home_a = _home(tmp_path / "a", selected="pa", pa=_PROVIDER.format(name="pa"),
                   pb=_PROVIDER.format(name="pb"))
    home_b = _home(tmp_path / "b", selected="pb", pa=_PROVIDER.format(name="pa"),
                   pb=_PROVIDER.format(name="pb"))
    assert _run(home_a, "homes", str(home_b)) == {"a": ["pa"], "b": ["pb"], "a_again": ["pa"]}


@pytest.mark.parametrize("broken", [
    "# MemoryProvider\nraise ImportError('fails to import')\n",
    "from agent.memory_provider import MemoryProvider\n\n\ndef register(ctx):\n    raise SystemExit(3)\n",
], ids=["import-error", "exit-in-register"])
def test_failing_selected_provider_warns_and_discovery_completes(tmp_path, broken):
    home = _home(tmp_path / "home", selected="broken", broken=broken, plain=_PLAIN_PLUGIN)
    assert _run(home, "failing") == {"contexts": ["plain"], "warned": True}


def test_selected_provider_under_host_isolation_hooks_in_without_deadlock(tmp_path):
    """Loaded inline (no load deadline), so only the lock placement keeps discovery from hanging."""
    home = _home(tmp_path / "home", selected="chosen",
                 config="plugins:\n  isolation: host\n  load_timeout_seconds: 0\n",
                 chosen=_PROVIDER.format(name="chosen"))
    assert _run(home, "hosted") == {"deadlock": False, "contexts": ["chosen@host"]}


def test_without_a_selected_provider_discovery_imports_none(tmp_path):
    idle = ("import os\nopen(os.path.join(os.path.dirname(__file__), 'imported'), 'w').close()\n"
            + _PROVIDER.format(name="idle"))
    home = _home(tmp_path / "home", idle=idle)
    assert _run(home, "unselected") == {"contexts": [], "imported": False}


def test_discovery_load_leaves_the_rest_to_the_agent_build(tmp_path):
    """Only hooks come from discovery's load: a prompt section still renders from the agent's instance."""
    home = _home(tmp_path / "home", selected="chosen", chosen=_SECTION_PROVIDER)
    assert _run(home, "agent_build") == {"sections": ["chosen:S1"], "clashed": False}


def test_slow_selected_provider_does_not_hold_discovery(tmp_path):
    home = _home(tmp_path / "home", selected="chosen", config="plugins:\n  load_timeout_seconds: 2\n",
                 chosen=_SLOW_PROVIDER.format(name="chosen"))
    assert _run(home, "slow") == {"returned_early": True, "warned": True}


def _go_live_home(path: Path, isolation: str, timeout: int = 20) -> Path:
    home = _home(path, plain=_PLAIN_PLUGIN, chosen=_PROVIDER.format(name="chosen"))
    (home / "config.yaml").write_text(f"plugins:\n  enabled: [plain]\n  isolation: {isolation}\n"
                                      f"  load_timeout_seconds: {timeout}\nmemory:\n  provider: chosen\n")
    return home


def test_plugin_go_live_hooks_in_the_selected_provider_within_its_pass(tmp_path):
    """A go-live re-discovers under the discovery lock it holds: the provider's load cannot wait for it."""
    assert _run(_go_live_home(tmp_path / "home", "in_process"), "go_live") == {
        "returned_early": True, "in_the_pass": [["plain", "chosen"]], "after": ["plain", "chosen"], "warned": False}


@pytest.mark.parametrize("timeout", [20, 0], ids=["bounded", "inline"])
def test_plugin_go_live_under_host_isolation_hooks_in_the_provider_once_it_ends(tmp_path, timeout):
    """The host's registrations need the lock the go-live holds: they follow its pass, which does not wait."""
    outcome = _run(_go_live_home(tmp_path / "home", "host", timeout), "go_live")
    assert (outcome["returned_early"], outcome["after"], outcome["warned"]) == (
        True, ["plain@host", "chosen@host"], False)
