"""Guards for CLI startup performance regression.

``hermes_cli.main`` skips eager plugin discovery at argparse-setup time
when the invocation is clearly targeting a known built-in subcommand.
This saves 500-650ms on ``hermes --help``, ``hermes --version``,
``hermes logs``, etc., by not importing ``google.cloud.pubsub_v1``,
``aiohttp``, ``grpc``, and friends.

Invariants: ``_plugin_cli_discovery_needed()`` classifies flag/positional argv
correctly, and deferred platforms register their CLI command before argparse
builds the plugin subparsers (issue #54678).
"""

from __future__ import annotations

import sys
from unittest.mock import patch

from hermes_cli.main import (
    _resolve_deferred_platform_cli_command,
)


# ── _resolve_deferred_platform_cli_command (issue #54678) ──────────────────




def test_deferred_platform_loader_registers_cli_command_before_parser_table():
    """Fake deferred loader must resolve through real registry + register CLI
    before argparse builds plugin command subparsers (issue #54678 review).

    Existing unit tests mock ``platform_registry.get`` and only assert the
    helper calls it. This regression exercises the full chain hermes-sweeper
    asked for:

    1. a deferred platform loader is pending on a real ``PlatformRegistry``
    2. that loader materializes a ``register_cli_command`` side effect on the
       plugin manager (no Photon SDK import)
    3. ``_resolve_deferred_platform_cli_command`` runs the pending loader
    4. the registered command is present on the manager, where ``main()`` reads it
    """
    from gateway.platform_registry import PlatformRegistry
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

    mgr = PluginManager()
    manifest = PluginManifest(name="fake-photon-platform")
    command_name = "fakephoton"

    def _fake_loader():
        # Mirrors what a real platform adapter does on import: register its
        # top-level hermes <name> CLI command via PluginContext.
        ctx = PluginContext(manifest, mgr)
        ctx.register_cli_command(
            name=command_name,
            help="Fake deferred platform CLI (test-only)",
            setup_fn=lambda p: None,
            description="Hermetic stand-in for deferred platform CLI registration",
        )

    registry = PlatformRegistry()
    registry.register_deferred(command_name, _fake_loader)

    # Precondition: deferred is known, but CLI command is not yet registered.
    assert registry.is_registered(command_name)
    assert command_name not in mgr._cli_commands
    assert command_name in registry._deferred

    fake_module = type(sys)("gateway.platform_registry")
    fake_module.platform_registry = registry
    with patch.dict(sys.modules, {"gateway.platform_registry": fake_module}):
        _resolve_deferred_platform_cli_command(command_name)

    # Loader resolution must promote deferred -> concrete and fire CLI register.
    assert command_name not in registry._deferred
    assert command_name in mgr._cli_commands
    cmd_info = mgr._cli_commands[command_name]
    assert cmd_info["name"] == command_name
    assert cmd_info["plugin"] == "fake-photon-platform"


def test_plugin_command_named_like_a_builtin_leaves_other_plugin_commands_working(monkeypatch):
    """argparse raises on a duplicate name, so one clash used to stop every plugin command."""
    from hermes_cli import main as cli_main, plugins

    mgr = plugins.PluginManager()
    ctx = plugins.PluginContext(plugins.PluginManifest(name="clashing"), mgr)
    # ``chat`` is built before plugin commands attach and ``version`` after: both orders clash.
    for name in ("chat", "version", "buildinfo"):
        ctx.register_cli_command(name=name, help="plugin", setup_fn=lambda p: None, handler_fn=print)
    monkeypatch.setattr(plugins, "discover_plugins", lambda *a, **k: None)
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: mgr)
    monkeypatch.setattr(sys, "argv", ["hermes", "buildinfo"])

    parser, _ = cli_main._build_cli_parser()

    assert parser.parse_args(["buildinfo"]).func is print
    assert parser.parse_args(["version"]).version is True
    assert parser.parse_args(["chat"]).func is cli_main.cmd_chat
