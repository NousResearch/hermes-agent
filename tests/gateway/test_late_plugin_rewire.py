"""#87770 — plugins loaded after the gateway started get their platform handlers wired.

Invariants (each red on base):
* ``PluginManager.on_plugin_loaded`` fires after a discovery pass with an activation summary per plugin
  (what is live now vs deferred), through the real discovery path.
* ``rewire_plugin_handlers()`` is idempotent: a factory runs once per native client, however often
  the loaded event fires (a force re-discovery hands back NEW factory objects for the same plugin).
* Telegram: a late plugin handler is hoisted ahead of core's catch-all ``filters.COMMAND`` handler, and
  ahead of the group-99 observer in its own group, as at connect.
* Slack: a late ``register_slack_action_handler`` registers one Bolt listener, never two.
* The runner subscribes at boot and re-wires every live adapter on the loop.
"""

from __future__ import annotations

import asyncio
import gc
import os
import sys
import textwrap
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from gateway.config import PlatformConfig, Platform
from gateway.platforms import base
from gateway.run_plugin_rewire import GatewayPluginRewireMixin, reload_plugins_verb
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest, discover_plugins, get_plugin_manager
from plugins.platforms.telegram.adapter import TelegramAdapter


def _write_plugin(home: Path, name: str = "late_cmd") -> None:
    d = home / "plugins" / name
    d.mkdir(parents=True)
    (d / "plugin.yaml").write_text(f"name: {name}\nversion: '0.1'\ndescription: t\nprovides_tools: [late_tool]\n")
    (d / "__init__.py").write_text(textwrap.dedent('''
        def register(ctx):
            ctx.register_command("late", lambda raw: "hi", description="late")
            ctx.register_platform_handler("telegram", lambda app, adapter: None)
    '''))
    (home / "config.yaml").write_text(f"plugins:\n  enabled: [{name}]\n")


def test_on_plugin_loaded_fires_with_activation_summary_after_a_late_load():
    home = Path(os.environ["HERMES_HOME"])
    manager = get_plugin_manager()
    discover_plugins()  # boot: plugin not on disk yet
    events: list = []
    unsubscribe = manager.on_plugin_loaded(events.append)
    _write_plugin(home)
    discover_plugins(force=True)  # the mid-run load
    late = [e for e in events[-1] if e["name"] == "late_cmd"]
    assert late == [{"name": "late_cmd", "key": "late_cmd",
                     "activated_now": {"gateway_commands": ["late"], "callbacks": ["telegram"]},
                     "deferred": {"tools": ["late_tool"]}}]
    assert len(events) == 1  # only the sweep that added it fires — and only for the newcomer
    discover_plugins(force=True)  # nothing new: no event (the gateway re-wire is not spammed)
    assert len(events) == 1
    unsubscribe()


def _factory_manager(calls: list, plugin: str = "p") -> PluginManager:
    mgr = PluginManager()
    ctx = PluginContext(manifest=PluginManifest(name=plugin, version="0", description=""), manager=mgr)

    def factory(native, adapter):
        calls.append(native)
    ctx.register_platform_handler("telegram", factory)
    return mgr


def test_rewire_is_idempotent_per_native_client():
    calls: list = []
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={}))
    with patch("hermes_cli.plugins.get_plugin_manager", return_value=_factory_manager(calls)):
        adapter.rewire_plugin_handlers()  # before connect wired anything: nothing to do
        assert calls == []
        adapter._wire_plugin_handlers("app-1")
        adapter.rewire_plugin_handlers()
        adapter.rewire_plugin_handlers()
        assert calls == ["app-1"]
        # A force re-discovery re-registers a NEW factory object for the same plugin: still once.
        with patch("hermes_cli.plugins.get_plugin_manager", return_value=_factory_manager(calls)):
            adapter.rewire_plugin_handlers()
        assert calls == ["app-1"]
        adapter._wire_plugin_handlers("app-2")  # rebuilt native client: wired again, once
        assert calls == ["app-1", "app-2"]


class _PtbApp:
    """PTB 22.8 ``Application.add_handler`` table semantics (tests/gateway mocks the real SDK): a new group
    is keyed on the current dict, then ``handlers`` is replaced by a new sorted one; PTB dispatches the
    first matching handler per group in list order."""

    def __init__(self):
        self.handlers: dict = {}

    def add_handler(self, handler, group: int = 0):
        if group not in self.handlers:
            self.handlers[group] = []
            self.handlers = dict(sorted(self.handlers.items()))
        self.handlers[group].append(handler)


def test_telegram_late_plugin_handler_precedes_core_catch_all():
    app = _PtbApp()
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={}))
    plugin_handler = object()
    mgr = PluginManager()
    ctx = PluginContext(manifest=PluginManifest(name="p", version="0", description=""), manager=mgr)
    with patch("hermes_cli.plugins.get_plugin_manager", return_value=mgr):
        adapter._wire_plugin_handlers(app)  # connect(): plugins first (none yet), then core
        adapter._register_handlers(app)
        core = list(app.handlers[0])  # text catch-all, COMMAND catch-all, ..., CallbackQueryHandler
        ctx.register_platform_handler("telegram", lambda a, _adapter: a.add_handler(plugin_handler))
        adapter.rewire_plugin_handlers()
        adapter.rewire_plugin_handlers()
    group0 = app.handlers[0]
    assert group0 == [plugin_handler] + core  # ahead of every core catch-all, core order untouched
    assert app.handlers[99] and plugin_handler not in app.handlers[99]  # the group-99 observer stays alone


@pytest.mark.parametrize("loaded", ["before_connect", "after_connect"])
def test_telegram_plugin_group_99_handler_precedes_the_observer(loaded):
    """Core's group-99 observer is a catch-all ``TypeHandler(Update)``: a handler behind it never runs. A
    late plugin's group-99 handler sits where connect would have put it, ahead of the observer."""
    app = _PtbApp()
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={}))
    plugin_handler = object()
    mgr = PluginManager()
    ctx = PluginContext(manifest=PluginManifest(name="p", version="0", description=""), manager=mgr)
    with patch("hermes_cli.plugins.get_plugin_manager", return_value=mgr):
        if loaded == "before_connect":
            ctx.register_platform_handler("telegram", lambda a, _adapter: a.add_handler(plugin_handler, group=99))
        adapter._wire_plugin_handlers(app)
        adapter._register_handlers(app)
        core = [h for h in app.handlers[99] if h is not plugin_handler]
        if loaded == "after_connect":
            ctx.register_platform_handler("telegram", lambda a, _adapter: a.add_handler(plugin_handler, group=99))
            adapter.rewire_plugin_handlers()
    assert core and app.handlers[99] == [plugin_handler] + core


def test_telegram_late_plugin_handler_follows_plugin_handlers_wired_at_connect():
    app = _PtbApp()
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={}))
    early, late = object(), object()
    mgr = PluginManager()

    def load(name, handler):
        ctx = PluginContext(manifest=PluginManifest(name=name, version="0", description=""), manager=mgr)
        ctx.register_platform_handler("telegram", lambda a, _adapter: a.add_handler(handler, group=99))
    with patch("hermes_cli.plugins.get_plugin_manager", return_value=mgr):
        load("early", early)
        adapter._wire_plugin_handlers(app)
        adapter._register_handlers(app)
        core = [h for h in app.handlers[99] if h is not early]
        load("late", late)
        adapter.rewire_plugin_handlers()
    assert core and app.handlers[99] == [early, late] + core


def test_slack_late_action_handler_registers_one_listener():
    from plugins.platforms.slack.adapter import SlackAdapter
    adapter = SlackAdapter(PlatformConfig(enabled=True, token="xoxb-t", extra={}))
    adapter._app = MagicMock()
    mgr = PluginManager()
    ctx = PluginContext(manifest=PluginManifest(name="p", version="0", description=""), manager=mgr)
    with patch("hermes_cli.plugins.get_plugin_manager", return_value=mgr):
        adapter._register_plugin_action_handlers()  # connect
        async def cb(ack, body, action):
            pass
        ctx.register_slack_action_handler("late_btn", cb)
        adapter.rewire_plugin_handlers()
        adapter.rewire_plugin_handlers()
    assert [c.args[0] for c in adapter._app.action.call_args_list] == ["late_btn"]


def test_runner_rewires_live_adapters_on_the_loop_when_plugins_load():
    class Runner(GatewayPluginRewireMixin):
        adapters = {Platform.TELEGRAM: MagicMock()}

    _write_plugin(Path(os.environ["HERMES_HOME"]))  # something must actually load for the event to fire
    mgr = PluginManager()

    async def scenario():
        runner = Runner()
        runner._subscribe_plugin_rewire(mgr)
        runner._subscribe_plugin_rewire(mgr)  # a served-profile rescan re-enters: one listener
        await asyncio.to_thread(mgr.discover_and_load, True)  # fires on another thread
        await asyncio.sleep(0)
        return runner.adapters[Platform.TELEGRAM].rewire_plugin_handlers.call_count

    assert asyncio.run(scenario()) == 1


def test_republish_under_served_profile_scope_keeps_launch_home(tmp_path, monkeypatch):
    """#164491: ``_record_served_profiles`` must always publish the process launch home in
    ``host-gateway.json``, even if invoked while a served profile's ``_profile_runtime_scope`` is active."""
    from types import SimpleNamespace

    from gateway import host_rendezvous as hr, run as gateway_run
    from gateway.run_adapters import GatewayAdapterLifecycleMixin

    launch = tmp_path / "home"
    served = launch / "profiles" / "x"
    served.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setenv("HERMES_GATEWAY_LOCK_DIR", str(tmp_path / "locks"))
    assert hr.claim_host_lock(hr.ROLE_GATEWAY)[0] is hr.HostLockOutcome.ACQUIRED
    try:
        hr.publish_record(hr.ROLE_GATEWAY, profiles=(), home=str(launch))
        runner = SimpleNamespace(
            _note_served_profiles=lambda homes: None,
            pairing_stores={"default": None, "x": None},
            pairing_store=None,
        )
        with gateway_run._profile_runtime_scope(served, hydrate_secrets=False):
            GatewayAdapterLifecycleMixin._record_served_profiles(runner, "default", [("x", served)])
        record = hr.read_record(hr.ROLE_GATEWAY)
        assert record is not None
        assert Path(record.home).resolve() == launch.resolve()
    finally:
        hr.release_host_lock(hr.ROLE_GATEWAY)


def test_on_plugin_loaded_schedules_loop_callbacks_in_clean_context(tmp_path, monkeypatch):
    """#164491: when ``reload-plugins`` discovers a plugin under a served profile's
    ``_profile_runtime_scope``, ``_on_loaded`` must hop to the event loop with a clean Context so
    the served profile's override does not leak into ``_schedule_platform_reconcile`` or loop logs."""
    from gateway import run as gateway_run
    from hermes_constants import get_hermes_home, get_hermes_home_override

    launch = tmp_path / "home"
    served = launch / "profiles" / "x"
    served.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch))
    _write_plugin(served, name="served_late_cmd")

    seen_reconcile: list[tuple[str | None, str, str | None, Path]] = []
    seen_rewire_entry: list[tuple[str | None, Path]] = []

    class Runner(GatewayPluginRewireMixin):
        _profile_adapters = {"x": {}}

        def _rewire_plugin_handlers(self, profile_name=None, profile_home=None):
            seen_rewire_entry.append((get_hermes_home_override(), get_hermes_home()))
            return super()._rewire_plugin_handlers(profile_name, profile_home)

        def _schedule_platform_reconcile(self, profile_name, reason):
            seen_reconcile.append((profile_name, reason, get_hermes_home_override(), get_hermes_home()))

    async def scenario():
        runner = Runner()
        with gateway_run._profile_runtime_scope(served, hydrate_secrets=False):
            mgr = get_plugin_manager()
            runner._subscribe_plugin_rewire(mgr, "x", served)

        def _discover_under_served_scope():
            with gateway_run._profile_runtime_scope(served, hydrate_secrets=False):
                discover_plugins(force=True)

        await asyncio.to_thread(_discover_under_served_scope)
        await asyncio.sleep(0)

    asyncio.run(scenario())

    assert seen_rewire_entry == [(None, launch)]
    assert seen_reconcile == [("x", "plugin-loaded", None, launch)]


def test_discovery_between_snapshot_and_wire_does_not_skip_fresh_factory():
    """#166360: a sweep finishing after the factories are read must not pair the old factory with the new
    module in ``_plugin_handlers_wired``; the follow-up rewire installs the fresh generation exactly once."""
    home = Path(os.environ["HERMES_HOME"])
    _write_state_capture_plugin(home)
    discover_plugins(force=True)
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={}))
    app = _PtbApp()
    wire = base.wire_platform_handlers

    def reload_before_wire(*args):
        discover_plugins(force=True)
        wire(*args)

    with patch.object(base, "wire_platform_handlers", reload_before_wire):
        adapter._wire_plugin_handlers(app)
    fresh = sys.modules["hermes_plugins.capture_demo"]
    adapter.rewire_plugin_handlers()
    adapter.rewire_plugin_handlers()
    assert fresh._state["calls"] == 1
    assert len(app.handlers[0]) == 1 and app.handlers[0][0]() is fresh.__dict__


class _MautrixClient:
    """mautrix 0.21.1 ``Syncer`` handler storage: ``event_handlers`` is ``dict[EventType, dict[handler,
    props]]`` and ``EventType.ALL`` handlers live in the flat ``global_event_handlers`` dict."""

    def __init__(self):
        self.global_event_handlers: dict = {}
        self.event_handlers: dict = {}

    def add_event_handler(self, event_type, handler, wait_sync=False, sync_stream=None):
        target = self.global_event_handlers if event_type == "ALL" else self.event_handlers.setdefault(event_type, {})
        target[handler] = (wait_sync, sync_stream)


def test_matrix_reload_retires_prior_mautrix_event_handlers():
    """#166360: Matrix connect() hands plugins a mautrix Client; repeated reloads must leave exactly one
    plugin callback per event type (the newest module's) beside core's, never stacked generations."""
    from plugins.platforms.matrix.adapter import MatrixAdapter

    home = Path(os.environ["HERMES_HOME"])
    d = home / "plugins" / "matrix_demo"
    d.mkdir(parents=True)
    (d / "plugin.yaml").write_text("name: matrix_demo\nversion: '0.1'\ndescription: t\n")
    (d / "__init__.py").write_text(textwrap.dedent('''
        async def _on_reaction(evt):
            return globals()
        async def _on_any(evt):
            return globals()
        def register(ctx):
            ctx.register_platform_handler("matrix", lambda client, adapter: (
                client.add_event_handler("m.reaction", _on_reaction), client.add_event_handler("ALL", _on_any)))
    '''))
    (home / "config.yaml").write_text("plugins:\n  enabled: [matrix_demo]\n")
    discover_plugins(force=True)
    client = _MautrixClient()
    adapter = MatrixAdapter(PlatformConfig(enabled=True, token="syt_test_token", extra={
        "homeserver": "https://matrix.example.org", "user_id": "@bot:example.org"}))
    adapter._wire_plugin_handlers(client)
    core = object()
    client.add_event_handler("m.reaction", core)
    for _ in range(2):
        discover_plugins(force=True)
        adapter.rewire_plugin_handlers()
    mod = sys.modules["hermes_plugins.matrix_demo"]
    assert list(client.event_handlers["m.reaction"]) == [core, mod._on_reaction]
    assert list(client.global_event_handlers) == [mod._on_any]


def _write_state_capture_plugin(home: Path, name: str = "capture_demo") -> None:
    d = home / "plugins" / name
    d.mkdir(parents=True)
    (d / "plugin.yaml").write_text(f"name: {name}\nversion: '0.1'\ndescription: t\nprovides_tools: [{name}_tool]\n")
    (d / "__init__.py").write_text(textwrap.dedent(f'''
        _state = {{"bot": None, "calls": 0}}
        def _dispatch():
            return globals()
        def _capture(native, _adapter):
            _state["bot"] = native
            _state["calls"] += 1
            if hasattr(native, "add_handler"):
                native.add_handler(_dispatch)
        def _available():
            return _state["bot"] is not None
        def register(ctx):
            ctx.register_platform_handler("telegram", _capture)
            ctx.register_tool(
                name="{name}_tool",
                toolset="{name}",
                schema={{"name": "{name}_tool", "description": "t", "parameters": {{"type": "object", "properties": {{}}}}}},
                handler=lambda args, **kw: "ok",
                check_fn=_available,
            )
    '''))
    (home / "config.yaml").write_text(f"plugins:\n  enabled: [{name}]\n")


def test_reloaded_directory_plugin_rewires_factory_into_fresh_module_state():
    """#166360: a forced reload evicts and re-imports directory plugins with fresh globals; re-wiring
    must invoke the re-imported factory once against the live native client so captured state survives."""
    from tools.registry import registry as tool_registry

    home = Path(os.environ["HERMES_HOME"])
    _write_state_capture_plugin(home)
    discover_plugins(force=True)
    mod_v1 = sys.modules["hermes_plugins.capture_demo"]

    native_bot = object()
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={}))
    adapter._wire_plugin_handlers(native_bot)
    assert mod_v1._state == {"bot": native_bot, "calls": 1}
    assert tool_registry.is_toolset_available("capture_demo") is True

    # Release strong references to v1 before reload so GC / address reuse is exercised too.
    del mod_v1
    gc.collect()

    discover_plugins(force=True)
    mod_v2 = sys.modules["hermes_plugins.capture_demo"]
    adapter.rewire_plugin_handlers()
    adapter.rewire_plugin_handlers()  # idempotent for the newly loaded module instance

    assert mod_v2._state == {"bot": native_bot, "calls": 1}
    assert tool_registry.is_toolset_available("capture_demo") is True


def test_reload_plugins_verb_rewires_existing_directory_plugin_without_new_plugins():
    """#166360: ``reload-plugins`` with no brand-new plugin still re-imports directory plugins, so it
    must re-wire live adapters even though ``on_plugin_loaded`` only fires for newcomers."""
    home = Path(os.environ["HERMES_HOME"])
    _write_state_capture_plugin(home)
    discover_plugins(force=True)
    mod_v1 = sys.modules["hermes_plugins.capture_demo"]

    native_bot = object()
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={}))
    adapter._wire_plugin_handlers(native_bot)
    assert mod_v1._state == {"bot": native_bot, "calls": 1}

    class Runner(GatewayPluginRewireMixin):
        adapters = {Platform.TELEGRAM: adapter}

    async def scenario():
        runner = Runner()
        runner._subscribe_plugin_rewire(get_plugin_manager())
        loop = asyncio.get_running_loop()
        return await asyncio.to_thread(reload_plugins_verb(runner, loop))

    answer = asyncio.run(scenario())
    mod_v2 = sys.modules["hermes_plugins.capture_demo"]

    assert answer["reloaded"] is True
    assert answer["adapters_rewired"] == 1
    assert mod_v2 is not mod_v1
    assert mod_v2._state == {"bot": native_bot, "calls": 1}


def test_reloaded_directory_plugin_replaces_prior_native_handler_without_duplicates():
    """#166360: reloading a directory plugin must retire its prior native handler before installing the
    new generation's handler, keeping one handler ahead of core catch-alls and dispatching to the new module."""
    home = Path(os.environ["HERMES_HOME"])
    _write_state_capture_plugin(home)
    discover_plugins(force=True)
    mod_v1 = sys.modules["hermes_plugins.capture_demo"]

    app = _PtbApp()
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={}))
    adapter._wire_plugin_handlers(app)
    adapter._register_handlers(app)
    core = list(app.handlers[0][1:])
    assert app.handlers[0][0]() is mod_v1.__dict__

    discover_plugins(force=True)
    mod_v2 = sys.modules["hermes_plugins.capture_demo"]
    adapter.rewire_plugin_handlers()
    adapter.rewire_plugin_handlers()  # idempotent for the newly loaded generation

    assert mod_v2 is not mod_v1
    assert len(app.handlers[0]) == 1 + len(core)
    assert app.handlers[0][1:] == core
    assert app.handlers[0][0]() is mod_v2.__dict__


def test_load_and_go_live_rewires_live_adapter_without_new_plugins():
    """#166360: unattended auto-update (``load_and_go_live`` -> ``discover_and_load(force=True)``)
    bypasses ``reload_plugins_verb``; ``on_plugins_reloaded`` must still re-wire live adapters while
    keeping ``on_plugin_loaded`` strictly newcomer-only."""
    from hermes_cli.plugins_activation import load_and_go_live

    home = Path(os.environ["HERMES_HOME"])
    _write_state_capture_plugin(home)
    discover_plugins(force=True)
    mod_v1 = sys.modules["hermes_plugins.capture_demo"]

    app = _PtbApp()
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={}))
    adapter._wire_plugin_handlers(app)
    assert mod_v1._state == {"bot": app, "calls": 1}
    assert len(app.handlers[0]) == 1

    class Runner(GatewayPluginRewireMixin):
        adapters = {Platform.TELEGRAM: adapter}

    loaded_events: list = []

    async def scenario():
        runner = Runner()
        mgr = get_plugin_manager()
        unsub = mgr.on_plugin_loaded(loaded_events.append)
        try:
            runner._subscribe_plugin_rewire(mgr)
            await asyncio.to_thread(load_and_go_live, "capture_demo")
            await asyncio.sleep(0)
        finally:
            unsub()

    asyncio.run(scenario())
    mod_v2 = sys.modules["hermes_plugins.capture_demo"]

    assert loaded_events == []
    assert mod_v2 is not mod_v1
    assert mod_v2._state == {"bot": app, "calls": 1}
    assert len(app.handlers[0]) == 1
    assert app.handlers[0][0]() is mod_v2.__dict__
