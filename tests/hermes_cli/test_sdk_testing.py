"""The same plugin must observe the same values offline and in both loaders."""

import asyncio
import json
import runpy

import pytest

from hermes_cli import plugins
from hermes_cli.plugins_state import PluginState
from hermes_sdk import CliArgument, Plugin, ToolCall, tool
from hermes_sdk.hooks import ModifyArgs
from hermes_sdk.testing import FakeServices, FakeState, TestHost
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.calls import handle_function_call


_PROBE = """
from hermes_sdk import Plugin, ToolCall
plugin = Plugin()

@plugin.setup
def start(ctx):
    ctx.services.settings.set('retry.policy', ['once'])

@plugin.tool
def settings_probe(ctx: ToolCall, paths: list[str]):
    settings = ctx.services.settings
    accepted = []
    for key in paths:
        for action in (settings.get, settings.set):
            try:
                action(key, 'value')
            except (ValueError, RuntimeError):
                continue
            accepted.append(key)
    return [ctx.session.session_id, settings.get('retry.policy'), accepted]
"""


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_settings_match_both_hosts(tmp_path, monkeypatch, mode):
    home = _home_with_plugins(tmp_path, monkeypatch, {"probe": _PROBE}, isolation=mode)
    plugin = runpy.run_path(str(home / "plugins/probe/__init__.py"))["plugin"]
    valid = ["a-b_1.settings", "a" * 128]
    invalid = ["", "Model.x", "plugins", "security.x", "SETTINGS", "a..b", "a._x", "a/b", "a." + "b" * 129]
    args = {"paths": valid + invalid}
    expected = ["chat", ["once"], [key for key in valid for _ in range(2)]]
    with TestHost(plugin, services=FakeServices(session_id="chat")) as host:
        assert host.call_tool("settings_probe", args) == expected
    manager = plugins.get_plugin_manager()
    manager.discover_and_load(force=True)
    try:
        assert json.loads(handle_function_call("settings_probe", args, session_id="chat")) == expected
    finally:
        manager.unload()


def test_only_explicit_state_writes_persist(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for store in (PluginState("probe"), FakeState()):
        value = {"ids": [1]}
        store.set("queue", value)
        value["ids"].append(2)
        saved = store.get("queue")
        assert isinstance(saved, dict) and saved == {"ids": [1]}
        saved["ids"].clear()
        assert store.get("queue") == {"ids": [1]}


def test_watch_and_calls_share_one_activation():
    plugin = Plugin()
    closed = []

    @plugin.setup
    def start(ctx):
        ctx.on_cleanup(lambda: closed.append("unload"))
        return lambda: closed.append("stop")

    @plugin.cli_command("watch", arguments=(CliArgument("--seconds", kind=int),))
    def watch(ctx, args):
        for _ in range(4):
            if ctx.wait(args["seconds"]):
                return "stopped"
            ctx.echo(ctx.services.profile)
        pytest.fail("watch did not stop")

    @plugin.on(tool.edit_args)
    def change(ctx, event):
        return ModifyArgs({"count": event.args["count"] + 1})

    @plugin.tool
    def tally(ctx: ToolCall, count: int):
        ctx.session.post("working").edit(str(count))
        return ctx.services.process_role

    fake = FakeServices(profile="work", process_role="gateway")
    with TestHost(plugin, services=fake, interrupt_after=2) as host:
        directory = fake.data_dir
        assert host.run_command("watch", ["--seconds", "60"]) == "stopped"
        assert host.echoed == ["work", "work"]
        assert host.run_command("watch") == "stopped" and len(host.echoed) == 2
        assert host.fire_hook(tool.edit_args, {"tool_name": "tally", "args": {"count": 2}}) == [
            {"action": "modify", "args": {"count": 3}}
        ]
        with pytest.raises(TypeError, match="count"):
            host.call_tool("tally", {"count": True})
        assert host.call_tool("tally", {"count": 3}) == "gateway"
        assert list(fake.session.posts.values()) == ["3"]
    assert closed == ["stop", "unload"] and not directory.exists()


def test_async_teardown_finishes_setup_tasks_before_disposing_services():
    plugin = Plugin()
    fake = FakeServices()
    directory = fake.data_dir
    cleaned = []

    async def exercise():
        started = asyncio.Event()

        async def work(services):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)  # Cleanup that yields must still finish.
                services.state.set("cleaned", True)
                services.data_dir.mkdir(parents=True)
                (services.data_dir / "done").write_text("ok")
                cleaned.append((services.state.get("cleaned"), (directory / "done").read_text()))

        @plugin.setup
        def start(ctx):
            ctx.spawn(work(ctx.services))

        async with TestHost(plugin, services=fake) as host:
            await started.wait()
            assert not host.disposed and not cleaned
        assert host.disposed
        await host.aclose()

    asyncio.run(exercise())
    assert cleaned == [(True, "ok")] and not directory.exists()
    with pytest.raises(RuntimeError, match="disposed"):
        fake.state.get("cleaned")


def test_async_teardown_runs_cleanup_callbacks_before_waiting_for_tasks():
    plugin = Plugin()
    cleaned = []

    async def exercise():
        started, release = asyncio.Event(), asyncio.Event()

        async def work():
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                await release.wait()
                cleaned.append("finished")

        @plugin.setup
        def start(ctx):
            ctx.spawn(work())
            ctx.on_cleanup(release.set)

        async with asyncio.timeout(5):
            async with TestHost(plugin) as host:
                await started.wait()
        assert host.disposed and release.is_set()

    asyncio.run(exercise())
    assert cleaned == ["finished"]


def test_async_teardown_refuses_new_setup_tasks():
    plugin = Plugin()
    seen = []

    async def exercise():
        started = asyncio.Event()

        async def child():
            seen.append("child ran")

        async def parent(ctx):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                late = child()
                with pytest.raises(RuntimeError, match="closing"):
                    ctx.spawn(late)
                seen.append((late.cr_frame, ctx.services.state.get("missing")))

        @plugin.setup
        def start(ctx):
            ctx.spawn(parent(ctx))

        async with TestHost(plugin) as host:
            await started.wait()
        await host.aclose()
        host.dispose()

    asyncio.run(exercise())
    assert seen == [(None, None)]  # A closed coroutine has no frame, and the services were still live.
