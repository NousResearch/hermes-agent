"""Gateway runtime launch helpers load against v0.23.6-cached boot modules.

A v0.23.6 client reconnecting during an update caches ``hermes_cli._subprocess_compat`` (without
``reap_in_background``) and ``pm.environments`` (without ``committed_venv_under`` or
``own_cli_command_name``) before lazily importing ``hermes_cli.gateway_runtime_start`` or
``hermes_cli.gateway_windows_store`` from the updated checkout.
"""

from __future__ import annotations

import importlib
import json
import sys
import types

import hermes_cli
import pm


def _legacy_subprocess_compat(monkeypatch) -> None:
    real_compat = importlib.import_module("hermes_cli._subprocess_compat")
    legacy = types.ModuleType("hermes_cli._subprocess_compat")
    for name, value in vars(real_compat).items():
        if name != "reap_in_background":
            setattr(legacy, name, value)
    monkeypatch.setitem(sys.modules, "hermes_cli._subprocess_compat", legacy)
    monkeypatch.setattr(hermes_cli, "_subprocess_compat", legacy)


def _legacy_pm_environments(monkeypatch) -> types.ModuleType:
    real_env = importlib.import_module("pm.environments")
    legacy = types.ModuleType("pm.environments")
    for name, value in vars(real_env).items():
        if name not in {"committed_venv_under", "own_cli_command_name", "cli_launcher_names"}:
            setattr(legacy, name, value)
    monkeypatch.setitem(sys.modules, "pm.environments", legacy)
    monkeypatch.setattr(pm, "environments", legacy)
    return legacy


def test_gateway_runtime_start_imports_against_v0236_subprocess_compat(monkeypatch):
    current = importlib.import_module("hermes_cli.gateway_runtime_start")
    monkeypatch.setattr(hermes_cli, "gateway_runtime_start", current)
    monkeypatch.delitem(sys.modules, "hermes_cli.gateway_runtime_start")
    _legacy_subprocess_compat(monkeypatch)

    start = importlib.import_module("hermes_cli.gateway_runtime_start")

    assert start.reap_in_background(object()) is None


def test_daemon_python_resolves_committed_env_against_v0236_pm_environments(tmp_path, monkeypatch):
    from hermes_cli import gateway as gw_cli
    from hermes_cli import gateway_runtime_start as start

    legacy_pm = _legacy_pm_environments(monkeypatch)
    monkeypatch.setattr(gw_cli, "get_python_path", lambda: "/store/python3")

    root = tmp_path / "repo"
    root.mkdir()
    daemon_home = tmp_path / "daemon-home"
    daemon_home.mkdir()
    assert start._daemon_python(root, daemon_home) == sys.executable

    state = daemon_home / "installs" / legacy_pm.install_key(root)
    gen = state / "environments" / "g1"
    gen.mkdir(parents=True)
    (gen / "pyvenv.cfg").write_text(f"version = {sys.version_info[0]}.{sys.version_info[1]}.0\n", encoding="utf-8")
    (state / "facts.json").write_text(json.dumps({"packages": {"venv": {"environment": str(gen)}}}), encoding="utf-8")
    assert start._daemon_python(root, daemon_home) == "/store/python3"


def test_gateway_windows_store_alias_name_works_against_v0236_pm_environments(monkeypatch):
    legacy_pm = _legacy_pm_environments(monkeypatch)
    monkeypatch.setattr(legacy_pm, "cli_command_name", lambda _root: "hermes-canary")

    from hermes_cli import gateway_windows_store as store

    assert store._alias_name() == "hermes-canary"

    def broken(_root):
        raise RuntimeError("unreadable manifest")

    monkeypatch.setattr(legacy_pm, "cli_command_name", broken)
    assert store._alias_name() == "hermes"
