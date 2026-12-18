"""Plugin activity: real use (hooks, invoked commands, owned tools) counts under the owner's key;
lookups, core tools and the user's own MCP servers never do; storage survives concurrent processes,
BOMs and malformed content; no observation window is unknown, never idle."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

from hermes_cli import plugin_activity
from hermes_cli.plugins import PluginManager

DAY = 86400.0
REPO = Path(__file__).resolve().parents[2]


def _write_plugin(home, name, body):
    pdir = home / "plugins" / name
    pdir.mkdir(parents=True)
    (pdir / "plugin.yaml").write_text(f"name: {name}\nversion: 0.1.0\ndescription: fixture\n", encoding="utf-8")
    (pdir / "__init__.py").write_text(textwrap.dedent(body), encoding="utf-8")


def _components(key):
    return set(plugin_activity.load()["plugins"].get(key, {}).get("components", {}))


def test_hook_only_plugin_fired_in_background_is_active_not_idle(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    _write_plugin(home, "hookonly", """
        def register(ctx):
            ctx.register_hook("on_session_start", lambda **kw: None)
    """)
    _write_plugin(home, "quiet", """
        def register(ctx):
            pass
    """)
    (home / "config.yaml").write_text("plugins:\n  enabled: [hookonly, quiet]\n", encoding="utf-8")

    # Both plugins were observed for 60 days before this run; neither was ever invoked by name.
    old = 1_000_000.0
    plugin_activity.reconcile(["hookonly", "quiet"], now=old)

    manager = PluginManager()
    manager.discover_and_load()
    manager.invoke_hook("on_session_start", session_id="s1")  # background hook, no slash invocation

    data = plugin_activity.load()
    hook_row = data["plugins"]["hookonly"]
    assert set(hook_row["components"]) == {"hook:on_session_start"}
    # Content-free: the stored record names components and times, never the hook payload.
    assert "s1" not in (home / plugin_activity.FILE_NAME).read_text(encoding="utf-8")

    hooked = plugin_activity.classify("hookonly", data=data, now=hook_row["components"]["hook:on_session_start"] + DAY)
    assert hooked["state"] == "active"
    now = old + 60 * DAY
    assert plugin_activity.classify("quiet", data=data, now=now)["state"] == "idle"
    assert plugin_activity.classify("quiet", data=data, now=now, required=True)["state"] == "required"


def test_gateway_and_stream_hooks_count_under_the_callers_profile(tmp_path, monkeypatch):
    """Event-loop gateway hooks and queued stream observers are use too; the stream worker thread
    records into the profile that enqueued the delta, not the process's launch home."""
    import asyncio

    from agent import plugin_stream_hooks
    from hermes_cli import plugins
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    launch, served = tmp_path / "launch", tmp_path / "served"
    launch.mkdir()
    served.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(launch))
    _write_plugin(served, "bg", """
        async def _dispatch(**kw):
            return None
        def register(ctx):
            ctx.register_hook("pre_gateway_dispatch", _dispatch)
            ctx.register_hook("post_gateway_admission", lambda **kw: None)
            async def delta(**kw):
                import asyncio
                from hermes_constants import get_hermes_home
                await asyncio.sleep(0)
                (get_hermes_home() / "delta-ran").touch()
            async def failed(**kw):
                raise ValueError("observer failed")
            ctx.register_hook("on_stream_delta", delta)
            ctx.register_hook("on_stream_end", failed)
    """)
    (served / "config.yaml").write_text("plugins:\n  enabled: [bg]\n", encoding="utf-8")
    plugins._reset_plugin_managers_for_tests()
    token = set_hermes_home_override(str(served))
    try:
        manager = plugins.get_plugin_manager()
        manager.discover_and_load()
        asyncio.run(manager.ainvoke_hook("pre_gateway_dispatch", event="secret-msg"))
        asyncio.run(manager.ainvoke_hook("post_gateway_admission", event="secret-msg"))
        saves = []
        real_save = plugin_activity._save
        monkeypatch.setattr(plugin_activity, "_save", lambda *a: (saves.append(1), real_save(*a)))
        for _ in range(50):  # per-delta calls: only the first one may touch disk
            plugin_stream_hooks.enqueue_plugin_stream_hook("on_stream_delta", text="secret-token")
        plugin_stream_hooks.enqueue_plugin_stream_hook("on_stream_end")
        for dispatcher in list(plugin_stream_hooks._dispatchers.values()):
            dispatcher.events.join()
        components = _components("bg")
    finally:
        reset_hermes_home_override(token)
        plugin_stream_hooks.shutdown_plugin_stream_hook_dispatcher()
        plugins._reset_plugin_managers_for_tests()

    assert (served / "delta-ran").exists()
    assert components == {"hook:pre_gateway_dispatch", "hook:post_gateway_admission", "hook:on_stream_delta"}
    assert len(saves) == 1  # 50 deltas, one disk write
    assert not (launch / plugin_activity.FILE_NAME).exists()
    assert "secret" not in (served / plugin_activity.FILE_NAME).read_text(encoding="utf-8")


def test_command_lookup_is_not_use_but_invocation_is_under_the_owner_key(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    _write_plugin(home, "cmdplug", """
        def register(ctx):
            ctx.register_command("ping-me", lambda raw: "pong", description="d")
    """)
    (home / "config.yaml").write_text("plugins:\n  enabled: [cmdplug]\n", encoding="utf-8")

    from hermes_cli.observability.shared_metrics_catalog import slash_command_metric_name
    from hermes_cli.plugin_command_dispatch import invoke_plugin_command
    from hermes_cli.plugins import get_plugin_command_handler, get_plugin_manager, registered_plugin_command

    # Every lookup path (metrics catalog naming, the typed-spelling resolver, handler resolution).
    assert slash_command_metric_name("ping-me") == "plugin"
    assert registered_plugin_command("ping_me") == "ping-me"
    handler = get_plugin_command_handler("ping-me")
    assert handler is not None
    assert not plugin_activity.load()["plugins"]  # looked up three ways, never run: no use recorded

    assert invoke_plugin_command(handler, "") == "pong"
    owner = next(key for key, loaded in get_plugin_manager()._plugins.items() if loaded.manifest.name == "cmdplug")
    assert _components(owner) == {"command:ping-me"}


def test_cli_activity_is_recorded_only_at_dispatch(tmp_path, monkeypatch):
    import argparse

    from hermes_cli.main import _attach_plugin_cli_command
    from hermes_cli.main_ignored_config import run_command

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_plugin(tmp_path, "cliowner", """
        def register(ctx):
            ctx.register_cli_command("example", "demo", lambda parser: None, lambda args: 42)
    """)
    (tmp_path / "config.yaml").write_text("plugins: {enabled: [cliowner]}", encoding="utf-8")
    manager = PluginManager()
    manager.discover_and_load()
    parser = argparse.ArgumentParser()
    _attach_plugin_cli_command(parser.add_subparsers(dest="command"), manager._cli_commands["example"])
    args = parser.parse_args(["example"])
    assert not _components("cliowner")
    plugin_activity.reconcile(["cliowner"], now=1_000_000.0)
    measured = plugin_activity.observable(manager, "cliowner")
    assert plugin_activity.classify("cliowner", now=7_000_000.0, measured=measured)["state"] == "idle"
    assert run_command(args) == 42
    assert _components("cliowner") == {"command:example"}


def test_only_plugin_owned_tools_are_recorded(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    _write_plugin(home, "toolplug", """
        def _h(args, **_kw):
            return "{}"

        def register(ctx):
            ctx.register_tool(name="toolplug_go", toolset="toolplug", handler=_h,
                              schema={"name": "toolplug_go", "description": "d",
                                      "parameters": {"type": "object", "properties": {}}})
    """)
    (home / "config.yaml").write_text("plugins:\n  enabled: [toolplug]\n", encoding="utf-8")

    from hermes_cli.plugins import _note_plugin_tool_dispatch, discover_plugins, get_plugin_manager
    from tools.registry import registry

    discover_plugins()
    owner = next(key for key, loaded in get_plugin_manager()._plugins.items() if loaded.manifest.name == "toolplug")
    registry.dispatch("toolplug_go", {})
    assert plugin_activity.load()["plugins"].keys() == {owner}
    assert _components(owner) == {"tool:toolplug_go"}

    # The user's own MCP server and a core-looking name nobody's plugin registered credit nobody.
    _note_plugin_tool_dispatch("mcp__mine__do", "mcp-mine")
    _note_plugin_tool_dispatch("web_search", "web")
    assert plugin_activity.load()["plugins"].keys() == {owner}


def test_storage_tolerates_bom_and_malformed_parts(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = tmp_path / plugin_activity.FILE_NAME
    good = {"observed_since": 1.0, "components": {"hook:x": 5.0, "tool:bad": "yesterday", "tool:flag": True}}
    good["components"]["hook:overflow"] = 10**400
    payload = {"plugins": {"ok": good, "junk": [1, 2], "": good, "nan": {"observed_since": 10**400, "components": 3}}}
    path.write_bytes(b"\xef\xbb\xbf" + json.dumps(payload).encode("utf-8"))

    data = plugin_activity.load()
    assert data["plugins"] == {"ok": {"observed_since": 1.0, "components": {"hook:x": 5.0}},
                               "nan": {"observed_since": None, "components": {}}}
    assert plugin_activity.classify("nan", data=data, now=600 * DAY)["state"] == "unknown"
    # A list at the top level, or a malformed row handed straight in, reads as empty.
    path.write_text("[1, 2, 3]", encoding="utf-8")
    assert plugin_activity.load()["plugins"] == {}
    assert plugin_activity.classify("x", data={"plugins": {"x": "oops"}}, now=DAY)["state"] == "unknown"
    plugin_activity.record_hook("ok", "on_session_start", now=7.0)  # rewrite over garbage keeps working
    assert _components("ok") == {"hook:on_session_start"}


def test_concurrent_processes_keep_every_observation(tmp_path):
    script = ("import sys; from hermes_cli import plugin_activity as a\n"
              "for i in range(5): a.record_hook('p', f'h{sys.argv[1]}_{i}', now=1000.0 + i)\n")
    env = {**os.environ, "HERMES_HOME": str(tmp_path), "PYTHONPATH": str(REPO)}
    procs = [subprocess.Popen([sys.executable, "-c", script, str(n)], cwd=str(REPO), env=env) for n in range(6)]
    assert [p.wait(timeout=120) for p in procs] == [0] * 6

    data = json.loads((tmp_path / plugin_activity.FILE_NAME).read_text(encoding="utf-8"))
    assert len(data["plugins"]["p"]["components"]) == 30  # no writer's observations lost


def test_disable_and_reenable_start_a_fresh_window(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    plugin_activity.reconcile(["a", "b"], now=DAY)
    plugin_activity.record_hook("a", "on_session_start", now=2 * DAY)
    plugin_activity.record_hook("b", "on_session_start", now=2 * DAY)

    plugin_activity.forget(["a"])  # the enable/disable write path
    plugin_activity.reconcile(["a"], now=100 * DAY)  # listing after re-enable; b was removed/disabled
    data = plugin_activity.load()
    assert set(data["plugins"]) == {"a"}
    fresh = plugin_activity.classify("a", data=data, now=101 * DAY)
    assert fresh == {"state": "unknown", "last_used": None, "observed_since": 100 * DAY,
                     "window_days": 30, "components": []}
