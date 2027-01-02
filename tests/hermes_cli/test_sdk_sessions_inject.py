"""Targeted turns from SDK plugins, with and without a plugin host."""

import asyncio
import json
import os
import threading
from queue import SimpleQueue
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gateway import run as gateway_run
from gateway.config import GatewayConfig, Platform
from gateway.session import SessionSource, SessionStore
from gateway.session_context import scoped_session_key
from hermes_cli import plugins
from hermes_cli.plugin_command_dispatch import invoke_plugin_command
from hermes_sdk.testing import FakeServices
from tests.hermes_cli.plugin_host_support import _home_with_plugins

_PLUGIN = """
import asyncio
import json
import os

from hermes_sdk import CommandContext, Plugin

plugin = Plugin()
saved_key = ""

@plugin.command("save-route")
def save_route(ctx: CommandContext, args: str):
    global saved_key
    saved_key = ctx.session.key
    return saved_key

@plugin.command("forget")
def forget(ctx: CommandContext, args: str):
    return json.dumps(ctx.services.sessions.delete(args))

@plugin.command("remind")
def remind(ctx: CommandContext, args: str):
    assert ctx.session.key == ""
    mode, key, text = json.loads(args)
    if key == "saved":
        key = saved_key
    inject = ctx.services.sessions.inject

    async def later():
        if mode == "thread":
            return await asyncio.to_thread(inject, key, text)
        return inject(key, text)

    try:
        accepted = asyncio.run(later()) if mode else inject(key, text)
    except (ValueError, TypeError) as error:
        accepted = type(error).__name__
    return json.dumps([os.getpid(), accepted])
"""

_KEY = "agent:main:telegram:dm:42"


@pytest.fixture(params=["in_process", pytest.param("host", marks=pytest.mark.platforms("posix"))])
def loaded(request, tmp_path, monkeypatch):
    home = _home_with_plugins(tmp_path, monkeypatch, {"reminder": _PLUGIN}, isolation=request.param)
    with (home / "config.yaml").open("a", encoding="utf-8") as config:
        config.write("  entries: {reminder: {allow_gateway_injection: true}}\n")
    manager = plugins.get_plugin_manager()
    manager.discover_and_load(force=True)
    try:
        assert not manager.failed_loads()

        def inject(key, text="Reminder", *, mode=""):
            command = plugins.get_plugin_command_handler("remind")
            assert command is not None
            pid, result = json.loads(invoke_plugin_command(command, json.dumps([mode, key, text])))
            assert (pid == os.getpid()) == (request.param == "in_process")
            return result

        yield home, manager, inject
    finally:
        manager.unload()
        if host := manager._running_plugin_host():
            host.shutdown()


@pytest.mark.asyncio
async def test_reminder_uses_saved_route_from_thread_and_async_task(loaded, monkeypatch):
    home, manager, inject = loaded
    runner = _gateway(home)
    entry = _chat(runner.session_store, "42")
    save_route = plugins.get_plugin_command_handler("save-route")
    with scoped_session_key(entry.session_key):
        assert invoke_plugin_command(save_route, "", session_id=entry.session_id) == entry.session_key
    pending = _track_dispatch(monkeypatch)
    manager.set_gateway_message_injector(runner, runner._schedule_plugin_message_injection)

    for mode, text in (("thread", "Reminder"), ("async", "/approve always")):
        assert await asyncio.to_thread(inject, "saved", text, mode=mode) is True
        await asyncio.wait_for(asyncio.wrap_future(pending.pop()), timeout=5)

    events = [call.args[0] for call in runner.adapters[Platform.TELEGRAM].handle_message.await_args_list]
    assert [event.text for event in events] == ["Reminder", "/approve always"]
    assert all(event.get_command() is None and not event.allow_gateway_control for event in events)
    assert all(event.metadata["gateway_session_id"] == entry.session_id for event in events)


@pytest.mark.asyncio
async def test_unknown_and_foreign_routes_leave_sessions_and_delivery_alone(loaded, monkeypatch):
    home, manager, inject = loaded
    runner = _gateway(home, multiplex=True)
    runner.config._runtime_profile_homes = [("default", home), ("other", home / "profiles" / "other")]
    own = _chat(runner.session_store, "42", profile="default")
    foreign = _chat(runner.session_store, "43", profile="other")
    assert foreign.session_key.startswith("agent:other:")
    pending = _track_dispatch(monkeypatch)
    manager.set_gateway_message_injector(runner, runner._schedule_plugin_message_injection)

    assert await asyncio.to_thread(inject, foreign.session_key) is False
    assert await asyncio.to_thread(inject, "agent:main:telegram:dm:999") is False
    assert pending == []
    runner.adapters[Platform.TELEGRAM].handle_message.assert_not_awaited()
    assert {row.session_id for row in runner.session_store.list_sessions()} == {own.session_id, foreign.session_id}


@pytest.mark.asyncio
async def test_a_deleted_chat_is_refused_and_a_restarted_gateway_still_knows_the_others(loaded, monkeypatch):
    home, manager, inject = loaded
    first = _gateway(home)
    kept, gone, pruned = (_chat(first.session_store, chat_id).session_key for chat_id in ("42", "43", "44"))
    runner = _gateway(home)
    pending = _track_dispatch(monkeypatch)
    manager.set_gateway_message_injector(runner, runner._schedule_plugin_message_injection)

    assert await asyncio.to_thread(inject, gone) is True
    await asyncio.wait_for(asyncio.wrap_future(pending.pop()), timeout=5)
    store, forget = runner.session_store, plugins.get_plugin_command_handler("forget")
    gone_id = store.peek_session_id(gone)
    assert json.loads(await asyncio.to_thread(invoke_plugin_command, forget, gone_id)) == [gone_id]
    assert store.peek_session_id(gone) == gone_id  # the running gateway still routes to it
    assert await asyncio.to_thread(inject, gone) is False
    # A call on the gateway loop itself must not wait for the store: dispatch asks it off the loop.
    asked_on = []
    with monkeypatch.context() as patched:
        deleted = store.is_session_deleted
        patched.setattr(store, "is_session_deleted", lambda *args: asked_on.append(threading.current_thread()) or deleted(*args))
        assert runner._schedule_plugin_message_injection(
            session_key=gone, content="Reminder", plugin_id="reminder", plugin_home=home, known_only=True) is True
        assert asked_on == []
        assert await asyncio.gather(*runner._background_tasks) == [False]
    assert len(asked_on) == 1 and asked_on[0] is not threading.current_thread()
    assert store.remove_by_session_id(store.peek_session_id(pruned)) == 1
    assert await asyncio.to_thread(inject, pruned) is False
    assert pending == []
    # An ended chat is not a deleted one: its next message reopens or replaces the session.
    store._persistence_for_key(kept).sessions.end(store.peek_session_id(kept), "agent_close")
    assert await asyncio.to_thread(inject, kept) is True
    await asyncio.wait_for(asyncio.wrap_future(pending.pop()), timeout=5)
    assert runner.adapters[Platform.TELEGRAM].handle_message.await_count == 2


@pytest.mark.asyncio
async def test_ctx_inject_message_still_leaves_an_unknown_key_to_dispatch(tmp_path, monkeypatch):
    manager = plugins.PluginManager()
    context = plugins.PluginContext(plugins.PluginManifest(name="reminder"), manager)
    monkeypatch.setattr(context, "_gateway_injection_allowed", lambda: True)
    runner = _gateway(tmp_path)
    pending = _track_dispatch(monkeypatch)
    manager.set_gateway_message_injector(runner, runner._schedule_plugin_message_injection)

    assert await asyncio.to_thread(context.inject_message, "Reminder", session_key="agent:main:telegram:dm:999") is True
    assert await asyncio.wait_for(asyncio.wrap_future(pending.pop()), timeout=5) is False


def _gateway(home, *, multiplex=False):
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.config = GatewayConfig(multiplex_profiles=multiplex)
    runner.session_store = SessionStore(sessions_dir=home / "sessions", config=runner.config)
    runner.adapters = {Platform.TELEGRAM: SimpleNamespace(handle_message=AsyncMock())}
    runner._profile_adapters = {}
    runner._gateway_loop = asyncio.get_running_loop()
    runner._running = True
    runner._draining = False
    runner._background_tasks = set()
    runner._is_user_authorized = Mock(return_value=True)
    return runner


def _chat(store, chat_id, *, profile=None):
    return store.get_or_create_session(SessionSource(
        platform=Platform.TELEGRAM, chat_id=chat_id, chat_type="dm", user_id=chat_id, profile=profile))


def _track_dispatch(monkeypatch):
    """Wait for the real scheduler's off-loop dispatch before inspecting its effects."""
    schedule = gateway_run.safe_schedule_threadsafe
    pending = []

    def track(*args, **kwargs):
        future = schedule(*args, **kwargs)
        if future is not None:
            pending.append(future)
        return future

    monkeypatch.setattr(gateway_run, "safe_schedule_threadsafe", track)
    return pending


def test_missing_permission_refuses_even_with_gateway(loaded):
    home, manager, inject = loaded
    config = home / "config.yaml"
    config.write_text(config.read_text(encoding="utf-8").replace(
        "  entries: {reminder: {allow_gateway_injection: true}}\n", ""), encoding="utf-8")
    gateway = Mock(return_value=True)
    manager.set_gateway_message_injector(object(), gateway)
    assert inject(_KEY) is False
    gateway.assert_not_called()


def test_bad_keys_and_blank_text_never_reach_gateway(loaded):
    _, manager, inject = loaded
    gateway = Mock(return_value=True)
    manager.set_gateway_message_injector(object(), gateway)
    for key, error in (("", "ValueError"), ("   ", "ValueError"), (None, "TypeError"), (3, "TypeError")):
        assert inject(key) == error
    for text in ("", " \n"):
        assert inject(_KEY, text) == "ValueError"
    gateway.assert_not_called()


def test_cli_refuses_even_its_own_route(loaded, caplog):
    _, manager, inject = loaded
    manager._cli_ref = SimpleNamespace(
        _pending_input=SimpleQueue(), _interrupt_queue=SimpleQueue(), _agent_running=False)
    gateway = Mock(return_value=True)
    manager.set_gateway_message_injector(object(), gateway)
    save_route = plugins.get_plugin_command_handler("save-route")
    cli_key = "agent:main:local:dm:cli"
    with scoped_session_key(cli_key):
        assert invoke_plugin_command(save_route, "", session_id="cli") == cli_key
    try:
        assert inject("saved") is False
        manager._cli_ref._agent_running = True
        assert inject(_KEY) is False
        assert manager._cli_ref._pending_input.empty()
        assert manager._cli_ref._interrupt_queue.empty()
        gateway.assert_not_called()
        assert sum("CLI REPL is attached" in record.message for record in caplog.records) == 2
    finally:
        manager._cli_ref = None


def test_without_any_live_host_it_refuses(loaded):
    _, _, inject = loaded
    assert inject(_KEY) is False


def test_desktop_chat_of_the_own_profile_only_and_messaging_beside_it(loaded, monkeypatch):
    from tui_gateway import server

    home, manager, inject = loaded

    def chat(key, **extra):
        return {"session_key": key, "history_lock": threading.Lock(), "running": True, "transport": None, **extra}

    foreign = chat("desktop-1", profile_home=str(home / "profiles" / "other"))
    own = chat("desktop-1")
    monkeypatch.setattr(server, "_sessions", {"ui-foreign": foreign})
    gateway = Mock(return_value=True)
    server.install_tui_message_injector(manager)
    try:
        assert inject("desktop-1") is False
        server._sessions["ui-own"] = own
        assert inject("desktop-1", "/approve always") is True
        assert own["queued_prompt"]["text"] == "/approve always"
        assert own["queued_prompt"]["_automatic"] is True
        assert "queued_prompt" not in foreign

        manager.set_gateway_message_injector(object(), gateway)
        assert inject(_KEY) is True
        gateway.assert_called_once_with(
            session_key=_KEY, plugin_home=manager.home_path, known_only=True, content="Reminder", plugin_id="reminder")
    finally:
        server.clear_tui_message_injector(manager)


def test_fake_requires_an_explicit_injector_and_preserves_feature_detection():
    class Older:
        pass

    class Reminder:
        def inject(self, session_key: str, text: str) -> bool:
            return (session_key, text) == (_KEY, "Reminder")

    with FakeServices(sessions=Older()) as fake:  # ty: ignore[invalid-argument-type] -- old service shape
        assert not hasattr(fake.to_services().sessions, "inject")
    with FakeServices(sessions=Reminder()) as fake:  # ty: ignore[invalid-argument-type] -- partial fake
        assert fake.to_services().sessions.inject(_KEY, "Reminder") is True
    with FakeServices() as fake, pytest.raises(RuntimeError, match="Supply a test implementation"):
        fake.to_services().sessions.inject(_KEY, "Reminder")
