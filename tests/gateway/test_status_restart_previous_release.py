"""``gateway.status`` and ``gateway.restart`` load against v0.23.6-cached boot modules.

A v0.23.6 kanban worker client caches ``pm.environments`` and ``hermes_constants`` at boot (via
``hermes_bootstrap``), before ``cli_launcher_names`` and ``GATEWAY_FATAL_CONFIG_EXIT_CODE`` moved
there. When the worker reconnects across a post-update gateway restart, it lazily imports
``gateway.status`` and ``gateway.restart`` from the updated checkout.
"""

from __future__ import annotations

import importlib
import sys
import types

import gateway
import pm


def test_gateway_status_imports_against_v0236_pm_environments(monkeypatch):
    current = importlib.import_module("gateway.status")
    monkeypatch.setattr(gateway, "status", current)
    monkeypatch.delitem(sys.modules, "gateway.status")

    legacy_pm_env = types.ModuleType("pm.environments")
    monkeypatch.setitem(sys.modules, "pm.environments", legacy_pm_env)
    monkeypatch.setattr(pm, "environments", legacy_pm_env)

    status = importlib.import_module("gateway.status")
    status._gateway_command_subcommand.cache_clear()
    try:
        assert status.cli_launcher_names() == frozenset({"hermes", "hermes.exe"})
        assert status.looks_like_gateway_command_line("hermes gateway run") is True
        assert status.looks_like_gateway_command_line("hermes-canary.exe gateway run") is False
    finally:
        status._gateway_command_subcommand.cache_clear()


def test_gateway_status_v0236_fallback_recognizes_named_channel_install(monkeypatch):
    current = importlib.import_module("gateway.status")
    monkeypatch.setattr(gateway, "status", current)
    monkeypatch.delitem(sys.modules, "gateway.status")

    legacy_pm_env = types.ModuleType("pm.environments")
    legacy_pm_env.cli_command_name = lambda _root: "hermes-canary"
    monkeypatch.setitem(sys.modules, "pm.environments", legacy_pm_env)
    monkeypatch.setattr(pm, "environments", legacy_pm_env)

    status = importlib.import_module("gateway.status")
    status._gateway_command_subcommand.cache_clear()
    try:
        assert status.cli_launcher_names() == frozenset({"hermes", "hermes.exe", "hermes-canary", "hermes-canary.exe"})
        assert status.looks_like_gateway_command_line("hermes-canary gateway run") is True
        assert status.looks_like_gateway_command_line("hermes-canary.exe gateway run") is True

        def broken(_root):
            raise RuntimeError("unreadable manifest")

        monkeypatch.setattr(legacy_pm_env, "cli_command_name", broken)
        status.cli_launcher_names.cache_clear()
        status._gateway_command_subcommand.cache_clear()
        assert status.cli_launcher_names() == frozenset({"hermes", "hermes.exe"})
        assert status.looks_like_gateway_command_line("hermes-canary gateway run") is False
    finally:
        status.cli_launcher_names.cache_clear()
        status._gateway_command_subcommand.cache_clear()


def test_gateway_status_binds_real_cli_launcher_names_on_current_tree():
    from gateway import status
    from pm import environments

    assert status.cli_launcher_names is environments.cli_launcher_names


def test_gateway_restart_imports_against_v0236_hermes_constants(monkeypatch):
    current = importlib.import_module("gateway.restart")
    monkeypatch.setattr(gateway, "restart", current)
    monkeypatch.delitem(sys.modules, "gateway.restart")

    real_constants = importlib.import_module("hermes_constants")
    legacy_constants = types.ModuleType("hermes_constants")
    for name, value in vars(real_constants).items():
        if name != "GATEWAY_FATAL_CONFIG_EXIT_CODE":
            setattr(legacy_constants, name, value)
    monkeypatch.setitem(sys.modules, "hermes_constants", legacy_constants)

    restart = importlib.import_module("gateway.restart")

    assert restart.GATEWAY_FATAL_CONFIG_EXIT_CODE == 78
    assert restart.map_fatal_config_exit_for_launchd(78) == 0
    assert restart.map_fatal_config_exit_for_launchd(75) == 75
