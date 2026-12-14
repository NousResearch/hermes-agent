"""Exercise plugin discovery, dispatch and teardown with an SDK-only interpreter."""

from __future__ import annotations

import importlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import venv
from zipfile import ZipFile

import pytest

import hermes_yaml as yaml

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("sdk_first", [True, False])
@pytest.mark.parametrize(
    "module,exports",
    {
        "provider_base": "ProviderBase CatalogProviderBase",
        "tts_provider": "TTSProvider DEFAULT_OUTPUT_FORMAT VALID_OUTPUT_FORMATS",
        "transcription_provider": "TranscriptionProvider TranscriptionStreamSession",
        "browser_provider": "BrowserProvider",
        "delegation_provider": "DelegationProvider DelegationRouteError RESERVED_TASK_PARAMETERS ROUTE_KEYS",
        "terminal_env_provider": "TerminalEnvironmentProvider",
        "memory_provider": "MemoryProvider RecallStatus CORE_MEMORY_PROVIDER_SENTINELS TRIVIAL_PROMPT_RE",
    }.items(),
)
def test_provider_ownership_in_fresh_interpreter(sdk_first, module, exports):
    # Each facade must also be safe as the *first* import in a fresh process.
    program = """
from importlib import import_module
import sys
_, first, module, exports = sys.argv
if first == 'True':
    import_module('hermes_sdk.providers')
legacy = import_module('agent.' + module)
sdk = import_module('hermes_sdk.providers')
for name in exports.split():
    assert getattr(legacy, name) is getattr(sdk, name), (module, name)
"""
    subprocess.run(
        [sys.executable, "-c", program, str(sdk_first), module, exports], cwd=ROOT, check=True, timeout=30
    )


@pytest.mark.parametrize(
    "role, predicate, legacy",
    [
        ("memory", "_is_memory_provider_dir", "MemoryProvider"),
        ("context_engine", "_is_context_engine_dir", "ContextEngine"),
        ("cron_providers", "_is_cron_provider_dir", "CronScheduler"),
        ("computer_use", "_is_computer_use_dir", "ComputerUseProvider"),
    ],
)
def test_specialized_discovery_without_import(tmp_path, role, predicate, legacy):
    matches = getattr(importlib.import_module(f"plugins.{role}"), predicate)
    source = tmp_path / "__init__.py"
    manifest = tmp_path / "plugin.yaml"
    source.write_text("raise AssertionError('imported')\nregister = bind(factory)\n", encoding="utf-8")
    assert not matches(tmp_path)
    manifest.write_text(f"kind: exclusive\nsdk_provider_role: {role}\n", encoding="utf-8")
    assert matches(tmp_path)
    source.write_text(f"class Legacy({legacy}): ...\n", encoding="utf-8")
    manifest.write_text("sdk_provider_role: tts\n", encoding="utf-8")
    assert not matches(tmp_path)
    manifest.write_text("kind: exclusive\n", encoding="utf-8")
    assert matches(tmp_path)


_TOOLS = """
from hermes_sdk import Plugin, current, hooks, middleware

def register(ctx):
    plugin = Plugin(ctx.plugin_id)

    @plugin.tool(description="Echo settings")
    def sdk_echo(text: str):
        api = current()
        api.settings.set("record", text)
        return [text, api.settings.get("nested.value"), api.settings.get("off", True),
                api.settings.get("nil", 1), api.settings.get("missing", "absent"),
                api.settings.get("old")]

    @plugin.on(hooks.on_tool_start)
    def started(event):
        if event.tool_name == "sdk_echo":
            state = current().state
            state.set("calls", state.get("calls", 0) + 1)

"""
_REGISTER = "    plugin.register(ctx)\n"
_SDK = (
    _TOOLS
    + """
    @plugin.rewrite(middleware.tool_request)
    def rewrite(event):
        if event.tool_name == "sdk_echo":
            return middleware.ReplaceArgs({"text": event.args["text"] + "+rewrite"})

    @plugin.around(middleware.tool_execution)
    def surround(event, next_call):
        if event.tool_name != "sdk_echo":
            return next_call()
        result = next_call({"text": event.args["text"] + "+around"})
        current().state.set("last", result.value)
        return result

"""
    + _REGISTER
)

_LEGACY = """
import json

def register(ctx):
    def echo(args, **kwargs):
        return json.dumps([args["text"], ctx.get_config("nested.value"), ctx.get_config("off", True),
                           ctx.get_config("nil", 1), ctx.get_config("missing", "absent"),
                           ctx.get_config("old")])
    schema = {"name": "legacy_echo", "description": "Echo settings", "parameters": {
        "type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"],
        "additionalProperties": False}}
    ctx.register_tool(name="legacy_echo", toolset="legacy-notes", schema=schema, handler=echo)
    ctx.register_hook("kanban_task_claimed", lambda task_id: seen.append(("claim", task_id)))
    ctx.register_hook("on_stream_delta", lambda delta: seen.append(("delta", delta)))

seen = []
"""


@pytest.fixture
def home(tmp_path, monkeypatch):
    from hermes_cli import plugins

    bundled = tmp_path / "empty"
    bundled.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(bundled))
    entries = {}
    for name, source, tool in [
        ("sdk-notes", _SDK, "sdk_echo"),
        ("legacy-notes", _LEGACY, "legacy_echo"),
    ]:
        folder = tmp_path / "plugins" / name
        folder.mkdir(parents=True)
        manifest = {
            "name": name,
            "version": "1.0.0",
            "description": "Echo settings",
            "provides_tools": [tool],
        }
        if name == "sdk-notes":
            manifest.update(
                provides_hooks=["on_tool_start"],
                provides_middleware=["tool_request", "tool_execution"],
            )
        else:
            manifest["provides_hooks"] = ["kanban_task_claimed", "on_stream_delta"]
        (folder / "__init__.py").write_text(source, encoding="utf-8")
        (folder / "plugin.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
        entries[name] = {
            "settings": {"nested": {"value": "new"}, "off": False, "nil": None},
            "config": {
                "nested": {"value": "old"},
                "off": True,
                "nil": "old",
                "old": "fallback",
            },
        }
    shutil.copytree(
        Path(__file__).parent / "fixtures/conformance_surface",
        tmp_path / "plugins/conformance-surface",
    )
    config = {"plugins": {"entries": entries, "enabled": [*entries, "conformance-surface"]}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    plugins._reset_plugin_managers_for_tests()
    try:
        yield tmp_path
    finally:
        plugins._reset_plugin_managers_for_tests()


def test_deprecated_hooks_still_load_and_fire(home):
    from hermes_cli import plugins

    plugins.discover_plugins()
    manager = plugins.get_plugin_manager()
    legacy = manager._plugins["legacy-notes"]
    assert legacy.enabled and legacy.module is not None
    manager.invoke_hook("kanban_task_claimed", task_id="ticket")
    manager.invoke_hook("on_stream_delta", delta="text")
    assert legacy.module.seen == [("claim", "ticket"), ("delta", "text")]


def test_validated_plugin_keeps_registry_key_on_load(home, monkeypatch):
    from hermes_cli import sdk_host
    from hermes_cli.plugin_validate import validate_plugin_dir
    from hermes_cli.plugins import PluginManager
    from hermes_cli.plugins_manifest import parse_manifest_file
    from hermes_cli.plugins_state import PluginState
    from tools.registry import registry

    folder = home / "plugins/team/demo"
    folder.mkdir(parents=True)
    path = folder / "plugin.yaml"
    path.write_text(
        "name: demo\nversion: 1.0.0\ndescription: Demo\nprovides_tools: [demo_key]\n",
        encoding="utf-8",
    )
    (folder / "__init__.py").write_text(
        """from hermes_sdk import Plugin, current
plugin = Plugin("demo")
@plugin.tool
def demo_key():
    key = current().setting("key")
    current().state.set("seen", key)
    return key
register = plugin.register
""",
        encoding="utf-8",
    )
    report = validate_plugin_dir(folder, require_sdk=True)
    assert report.ok, report.failures
    entries = {key: {"settings": {"key": key}} for key in ("demo", "team/demo")}
    (home / "config.yaml").write_text(
        yaml.safe_dump({"plugins": {"entries": entries}}), encoding="utf-8"
    )
    monkeypatch.delattr(sdk_host, "broker", raising=False)
    monkeypatch.delitem(sys.modules, "hermes_cli.sdk_host.broker", raising=False)
    manager = PluginManager()
    try:
        for prefix, key in [("", "demo"), ("team", "team/demo")]:
            manifest = parse_manifest_file(path, folder, "user", prefix)
            assert manifest is not None and manifest.key == key
            manager._load_plugin(manifest)
            loaded = manager._plugins[key]
            assert loaded.enabled and loaded.error is None, loaded.error
            assert registry.dispatch("demo_key", {}, scope=manager.scope_key) == key
            assert PluginState(key).get("seen") == key
            assert manager.unload(key)
            assert registry.get_entry("demo_key", scope=manager.scope_key) is None
        assert "hermes_cli.sdk_host.broker" not in sys.modules
    finally:
        manager.unload()


@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_session_env_and_idle_task_across_isolation_modes(home, isolation):
    from hermes_cli.plugins import PluginManager, PluginManifest
    from hermes_cli.plugins_idle_tasks import IdleTaskRun, registered_idle_tasks
    from hermes_cli.plugins_session_env import resolve_session_env

    (home / "config.yaml").write_text(
        f"plugins:\n  isolation: {isolation}\n", encoding="utf-8"
    )
    folder = home / "plugins/team/demo"
    folder.mkdir(parents=True)
    (folder / "__init__.py").write_text(
        """from hermes_sdk import Plugin
plugin = Plugin("demo")
@plugin.session_env(names=["DEMO"])
def env(session): return {"DEMO": session}
@plugin.session_env
def BARE(session): return {"BARE": "bare-" + session}
@plugin.idle_task("task", interval_seconds=3600)
def idle(run): return "done"
register = plugin.register
""",
        encoding="utf-8",
    )
    manager = PluginManager()
    manifest = PluginManifest(
        name="demo", key="team/demo", path=str(folder), source="user"
    )
    try:
        manager._load_plugin(manifest)
        loaded = manager._plugins[manifest.key]
        assert loaded.enabled and loaded.error is None, loaded.error
        assert (loaded.module is None) == (isolation == "host")
        assert resolve_session_env("s") == {"DEMO": "s", "BARE": "bare-s"}
        task = registered_idle_tasks(manager)["team/demo:task"]
        assert (
            task.interval_hours == 1
            and task.fn(IdleTaskRun("task", 7200, None, 1)) == "done"
        )
    finally:
        manager.unload()
        if manager._running_plugin_host():
            manager._plugin_host().shutdown()
    assert not resolve_session_env("s") and not registered_idle_tasks(manager)


@pytest.mark.parametrize(
    "role", ["context_engine", "secret_source", "web_search", "image_gen", "video_gen"]
)
def test_native_registrars_still_require_concrete_bases(home, role):
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
    from hermes_sdk.providers import PROVIDER_ROLES

    view = PROVIDER_ROLES[role]
    partial = type("Partial", (view,), {"name": "partial", "api_version": 1})()
    assert isinstance(partial, view)
    manager = PluginManager()
    ctx = PluginContext(PluginManifest(name="demo"), manager)
    try:
        if role in {"context_engine", "secret_source"}:
            assert getattr(ctx, f"register_{role}")(partial) is None
        else:
            assert getattr(ctx, f"register_{role}_provider")(partial) is None
            registry = importlib.import_module(f"agent.{role}_registry")
            with pytest.raises(TypeError):
                registry.register_provider(partial, scope=manager.scope_key)
    finally:
        manager.unload()


def test_validate_sdk_opt_in(home):
    for name, flags, expected in [
        ("sdk-notes", ["--require-sdk"], 0),
        ("legacy-notes", ["--require-sdk"], 1),
        ("legacy-notes", [], 0),
    ]:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "hermes_cli.main",
                "plugins",
                "validate",
                *flags,
                str(home / "plugins" / name),
            ],
            cwd=home,
            env={
                **os.environ,
                "PYTHONPATH": str(ROOT),
                "HOME": str(home),
                "USERPROFILE": str(home),
            },
            text=True,
            capture_output=True,
            timeout=90,
            check=False,
        )
        if proc.returncode != expected:
            pytest.fail(f"{name} exit {proc.returncode}: {proc.stdout} {proc.stderr}")
        if expected:
            assert "no runtime import of hermes_sdk" in proc.stderr


@pytest.fixture(scope="module")
def interpreter(tmp_path_factory):
    from scripts.build_sdk_wheel import build

    root = tmp_path_factory.mktemp("sdk-worker")
    wheel, _ = build(root)
    env = root / "venv"
    venv.EnvBuilder(with_pip=False).create(env)
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    site = subprocess.check_output(
        [
            str(python),
            "-I",
            "-c",
            "import sysconfig; print(sysconfig.get_path('purelib'))",
        ],
        text=True,
        timeout=30,
    ).strip()
    with ZipFile(wheel) as archive:
        # Local pure-Python SDK wheel built above; no pip or network.
        archive.extractall(site)
    return python


@pytest.fixture
def peers(monkeypatch):
    from hermes_cli.sdk_host import broker

    created = []
    original = broker.Broker

    def capture(*args, **kwargs):
        peer = original(*args, **kwargs)
        created.append(peer)
        return peer

    monkeypatch.setattr(broker, "Broker", capture)
    try:
        yield created
    finally:
        broker.clear_admissions()
        for peer in created:
            peer.close()


def _admit(home, interpreter, **options):
    from hermes_cli.sdk_host import broker
    from hermes_sdk._runner import digest

    root = home / "plugins/sdk-notes"
    broker.admit(broker.Admission(root, digest(root), str(interpreter), **options))
    return root


@pytest.mark.parametrize(
    "worker",
    [
        False,
        pytest.param(True, marks=pytest.mark.skipif(os.name == "nt", reason="pass_fds")),
    ],
)
def test_native_and_worker_conformance(home, monkeypatch, worker, request, peers):
    from hermes_cli import plugins
    from hermes_cli.plugins_state import PluginState
    from hermes_cli.sdk_host import settings
    from hermes_sdk import StaleGenerationError, current
    from tools.calls import handle_function_call
    from tools.registry import registry

    seen = []
    original = settings.read_setting

    def record(facade, plugin_id, segments, default):
        seen.append((plugin_id, segments))
        return original(facade, plugin_id, segments, default)

    monkeypatch.setattr(settings, "read_setting", record)
    if worker:
        _admit(home, request.getfixturevalue("interpreter"))
    plugins.discover_plugins()
    manager = plugins.get_plugin_manager()
    assert manager._plugins["sdk-notes"].enabled, manager.list_plugins()
    assert len(peers) == int(worker)
    assert (manager._plugins["sdk-notes"].module is None) == worker
    assert handle_function_call("conformance_echo", {"text": "hello"}) == (
        'transformed:{"echo": {"text": "hello+mw"}}'
    )
    legacy = json.dumps(registry.get_schema("legacy_echo")).replace("legacy_echo", "sdk_echo").encode()
    assert legacy == json.dumps(registry.get_schema("sdk_echo")).encode()
    from hermes_cli.middleware import run_tool_execution_middleware

    error = ValueError("downstream failed")

    def fail(args):
        raise error

    with pytest.raises(ValueError) as caught:
        run_tool_execution_middleware("legacy_echo", {"text": "hello"}, fail)
    assert caught.value is error
    message = "hello+rewrite+around"
    sdk_result = handle_function_call("sdk_echo", {"text": "hello"})
    legacy_result = handle_function_call("legacy_echo", {"text": message})
    assert sdk_result == legacy_result == json.dumps([message, "new", False, None, "absent", "fallback"])
    assert seen == [
        (name, key)
        for name in ("sdk-notes", "legacy-notes")
        for key in [("nested", "value"), ("off",), ("nil",), ("missing",), ("old",)]
    ]
    state = PluginState("sdk-notes")
    assert state.get("last") == sdk_result and state.get("calls") == 1
    cfg = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["plugins"]["entries"]["sdk-notes"]["settings"]["record"] == message
    with pytest.raises(StaleGenerationError):
        current()
    entry = registry.get_entry("sdk_echo")
    assert entry is not None
    saved = entry.handler
    assert manager.unload("sdk-notes")
    assert registry.get_entry("sdk_echo") is None and registry.get_entry("legacy_echo") is not None
    with pytest.raises(StaleGenerationError):
        saved({"text": "stale"})
    if worker:
        [peer] = peers
        assert peer.process.returncode == 0
        assert peer.audit == {
            "pid": peer.process.pid,
            "packages": ["nous-hermes-plugin-sdk"],
            "core": [],
        }
        assert peer.process.pid != os.getpid()


@pytest.mark.skipif(os.name == "nt", reason="pass_fds")
@pytest.mark.parametrize("reason", ["protocol mismatch", "artifact changed"])
def test_refused_handshake_never_falls_back(home, interpreter, peers, reason):
    from hermes_cli import plugins
    from tools.registry import registry

    root = _admit(home, interpreter, version=0 if reason == "protocol mismatch" else 1)
    if reason == "artifact changed":
        (root / "extra").touch()
    plugins.discover_plugins()
    assert reason in (plugins.get_plugin_manager()._plugins["sdk-notes"].error or "")
    assert registry.get_entry("sdk_echo") is None
    assert registry.get_entry("legacy_echo") is not None
    assert all(p.process.poll() is not None for p in peers)


@pytest.mark.skipif(os.name == "nt", reason="pass_fds")
def test_disconnect_fences_old_generation(home, interpreter, peers):
    from hermes_cli import plugins
    from hermes_cli.sdk_host import broker
    from hermes_sdk import StaleGenerationError
    from tools.registry import registry

    # Also cover the plain SDK runner path (no middleware extension).
    folder = home / "plugins/sdk-notes"
    source = _TOOLS + _REGISTER
    (folder / "__init__.py").write_text(source, encoding="utf-8")
    path = folder / "plugin.yaml"
    manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
    del manifest["provides_middleware"]
    path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    root = _admit(home, interpreter)
    plugins.discover_plugins()
    [old] = peers
    entry = registry.get_entry("sdk_echo")
    assert entry is not None
    saved = entry.handler
    with pytest.raises(broker.RemoteError):
        saved({"text": 3})
    assert old.active
    old.process.kill()
    old.process.wait(timeout=5)
    with pytest.raises((OSError, EOFError)):
        saved({"text": "gone"})
    assert not old.active
    plugins.discover_plugins(force=True)
    assert len(peers) == 2 and peers[-1].generation != old.generation
    with pytest.raises(StaleGenerationError):
        saved({"text": "gone"})
    fresh = registry.get_entry("sdk_echo")
    assert fresh is not None and json.loads(fresh.handler({"text": "fresh"}))[0] == "fresh"
    broker.unadmit(root)
    plugins.discover_plugins(force=True)
    assert peers[-1].process.poll() is not None and len(peers) == 2
    assert plugins.get_plugin_manager()._plugins["sdk-notes"].module is not None


def test_admissions_do_not_override_host_isolation(home, peers):
    from types import SimpleNamespace
    from hermes_cli.sdk_host import broker
    from hermes_sdk import HostRefusedError

    root = home / "plugins/sdk-notes"
    ctx = SimpleNamespace(manifest=SimpleNamespace(path=root, source="user"))
    assert not broker.bind(ctx, True)
    _admit(home, sys.executable)
    with pytest.raises(HostRefusedError, match="host isolation"):
        broker.bind(ctx, True)
    broker.clear_admissions()
    assert not broker.bind(ctx, False) and not peers


@pytest.fixture
def wheel_host(monkeypatch):
    # Test checkouts deliberately advertise "unknown"; use an explicit release for floor comparisons.
    from hermes_cli import plugins_manifest

    monkeypatch.setattr(plugins_manifest, "running_hermes_version", lambda: "1.0.0")


def _wheel_site(site, name, floor=">=0.0.0"):
    info = site / f"{name}-1.2.3.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.2.3\n", encoding="utf-8")
    (info / "entry_points.txt").write_text(
        "[hermes_agent.sdk_plugins]\nnotes = notes_pkg.entry:install\n",
        encoding="utf-8",
    )
    (info / "hermes_sdk.json").write_text(
        json.dumps(
            {
                "key": "notes",
                "target": "notes_pkg.entry:install",
                "requires_hermes": floor,
            }
        ),
        encoding="utf-8",
    )
    package = site / "notes_pkg"
    package.mkdir()
    (package / "__init__.py").write_text(
        'from pathlib import Path\nPath(__file__).with_name("loaded").touch()\n',
        encoding="utf-8",
    )
    (package / "entry.py").write_text(f"def install(ctx): ctx.append({name!r})\n", encoding="utf-8")
    return site


def test_wheel_exact_resolution_never_uses_legacy_scanner(tmp_path, monkeypatch, wheel_host):
    from hermes_cli.plugins_discovery import discover_entrypoint_manifests
    from hermes_cli.sdk_host import resolver

    a = _wheel_site(tmp_path / "a", "alpha")
    b = _wheel_site(tmp_path / "b", "beta")
    # A different distribution owns the same dotted module here.
    monkeypatch.syspath_prepend(str(b))
    assert all(m.name != "notes" for m in discover_entrypoint_manifests())
    pin = resolver.resolve([a], "notes")
    assert (pin.distribution, pin.version, pin.target, pin.requires_hermes) == (
        "alpha",
        "1.2.3",
        "notes_pkg.entry:install",
        ">=0.0.0",
    )
    with pytest.raises(resolver.Refused, match="ambiguous"):
        resolver.resolve([a, b], "notes")
    assert not list(tmp_path.rglob("loaded"))
    ctx = []
    resolver.activate(pin, ctx)
    assert ctx == ["alpha"]
    assert (a / "notes_pkg/loaded").exists() and not (b / "notes_pkg/loaded").exists()
    assert str(a) not in sys.path


def test_wheel_changed_after_resolution(tmp_path, wheel_host):
    from hermes_cli.sdk_host import resolver

    site = _wheel_site(tmp_path, "alpha")
    pin = resolver.resolve([site], "notes")
    (site / "notes_pkg/entry.py").write_text("raise AssertionError()\n", encoding="utf-8")
    with pytest.raises(resolver.Refused, match="digest"):
        resolver.activate(pin, [])
    assert not (site / "notes_pkg/loaded").exists()


@pytest.mark.parametrize("floor", [">=9999.0.0", "invalid"])
def test_wheel_version_floor_before_import(tmp_path, floor, wheel_host):
    from hermes_cli.sdk_host import resolver

    site = _wheel_site(tmp_path, "alpha", floor)
    with pytest.raises(resolver.Refused, match="requires"):
        resolver.resolve([site], "notes")
    assert not (site / "notes_pkg/loaded").exists()
