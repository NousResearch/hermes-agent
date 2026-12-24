"""A plugin slash command belongs to the plugin that registered it first. Regression for #160166."""

import logging

from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest


def test_a_second_plugin_cannot_take_another_plugins_slash_command(caplog):
    """Plugin B registering ``/demo`` after plugin A used to replace A's handler silently.
    A keeps it and B gets a warning; A may still replace its own command, and once A's
    registration is disposed B can take the name."""
    mgr = PluginManager()
    a = PluginContext(PluginManifest(name="plugin-a"), mgr)
    b = PluginContext(PluginManifest(name="plugin-b"), mgr)
    first = a.register_command("demo", lambda raw: "a")
    with caplog.at_level(logging.WARNING):
        assert b.register_command("demo", lambda raw: "b") is None
    assert mgr._plugin_commands["demo"]["handler"]("") == "a"
    assert "already registered" in caplog.text and "plugin-b" in caplog.text
    second = a.register_command("demo", lambda raw: "a2")
    assert mgr._plugin_commands["demo"]["handler"]("") == "a2"
    second.dispose()
    first.dispose()
    assert "demo" not in mgr._plugin_commands
    assert b.register_command("demo", lambda raw: "b") is not None
    assert mgr._plugin_commands["demo"]["handler"]("") == "b"
