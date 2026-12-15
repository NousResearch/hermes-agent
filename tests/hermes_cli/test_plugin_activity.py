"""Plugin activity: background hooks count as use; no observation window is unknown, not idle."""

import textwrap

from hermes_cli import plugin_activity
from hermes_cli.plugins import PluginManager

DAY = 86400.0


def _write_plugin(home, name, body):
    pdir = home / "plugins" / name
    pdir.mkdir(parents=True)
    (pdir / "plugin.yaml").write_text(f"name: {name}\nversion: 0.1.0\ndescription: fixture\n", encoding="utf-8")
    (pdir / "__init__.py").write_text(textwrap.dedent(body), encoding="utf-8")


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
    plugin_activity.note_present(["hookonly", "quiet"], now=old)

    manager = PluginManager()
    manager.discover_and_load()
    manager.invoke_hook("on_session_start", session_id="s1")  # background hook, no slash invocation

    now = old + 60 * DAY
    data = plugin_activity.load()
    hook_row = data["plugins"]["hookonly"]
    assert set(hook_row["components"]) == {"hook:on_session_start"}
    # Content-free: the stored record names components and times, never the hook payload.
    assert "s1" not in (home / plugin_activity.FILE_NAME).read_text(encoding="utf-8")

    hooked = plugin_activity.classify("hookonly", data=data, now=hook_row["components"]["hook:on_session_start"] + DAY)
    assert hooked["state"] == "active"
    assert plugin_activity.classify("quiet", data=data, now=now)["state"] == "idle"
    assert plugin_activity.classify("quiet", data=data, now=now, required=True)["state"] == "required"


def test_new_install_without_observation_window_is_unknown(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    plugin_activity.note_present(["fresh"], now=5 * DAY)
    data = plugin_activity.load()
    assert plugin_activity.classify("fresh", data=data, now=6 * DAY)["state"] == "unknown"
    # Never seen at all (no record): also unknown, never idle.
    assert plugin_activity.classify("ghost", data=data, now=600 * DAY)["state"] == "unknown"
    # An owned tool call attributes use to the plugin even though the tool record is keyed by name.
    plugin_activity.record_tool("fresh_tool", now=40 * DAY)
    data = plugin_activity.load()
    used = plugin_activity.classify("fresh", tools=["fresh_tool"], data=data, now=41 * DAY)
    assert used["state"] == "active" and used["components"][0]["component"] == "tool:fresh_tool"
