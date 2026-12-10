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


def test_venv_sync_unbootable_exit_code_survives_v0236_hermes_constants(tmp_path, monkeypatch):
    real_constants = importlib.import_module("hermes_constants")
    legacy_constants = types.ModuleType("hermes_constants")
    for name, value in vars(real_constants).items():
        if name != "GATEWAY_FATAL_CONFIG_EXIT_CODE":
            setattr(legacy_constants, name, value)
    monkeypatch.setitem(sys.modules, "hermes_constants", legacy_constants)

    from hermes_cli import venv_sync

    monkeypatch.setattr(venv_sync, "_supervised_child", lambda: True)
    monkeypatch.setattr(
        venv_sync,
        "completion_retry_state",
        lambda _root: (False, venv_sync.COMPLETION_RETRY_MAX_ATTEMPTS, 60),
    )
    assert venv_sync.unbootable_launch_exit_code(tmp_path) == 78


def test_default_plugins_spawn_install_survives_v0236_subprocess_compat(tmp_path, monkeypatch):
    _legacy_subprocess_compat(monkeypatch)
    from hermes_cli import default_plugins

    monkeypatch.setattr("pm.environments.dependency_home_root", lambda: tmp_path)
    monkeypatch.setattr("hermes_cli.memory_provider_migration._failed_recently", lambda _r, _b: False)
    monkeypatch.setattr(default_plugins, "_pass_in_flight", lambda _r: False)
    spawned: list[list[str]] = []
    monkeypatch.setattr(default_plugins, "_popen_detached", lambda argv: spawned.append(list(argv)) or object())

    assert default_plugins.spawn_install() is True
    assert len(spawned) == 1


def test_web_server_gateway_and_git_commit_graph_import_against_v0236_subprocess_compat(monkeypatch):
    for mod_name, attr in (
        ("hermes_cli.web_server_gateway", "web_server_gateway"),
        ("hermes_cli.git_commit_graph", "git_commit_graph"),
    ):
        current = importlib.import_module(mod_name)
        monkeypatch.setattr(hermes_cli, attr, current)
        monkeypatch.delitem(sys.modules, mod_name)

    _legacy_subprocess_compat(monkeypatch)

    wsg = importlib.import_module("hermes_cli.web_server_gateway")
    gcg = importlib.import_module("hermes_cli.git_commit_graph")
    assert wsg.reap_in_background(object()) is None
    assert gcg.reap_in_background(object()) is None


def test_auth_codex_imports_against_v0236_utils_files(tmp_path, monkeypatch):
    import contextlib
    import utils

    current = importlib.import_module("hermes_cli.auth_codex")
    monkeypatch.setattr(hermes_cli, "auth_codex", current)
    monkeypatch.delitem(sys.modules, "hermes_cli.auth_codex")

    real_files = importlib.import_module("utils.files")
    legacy = types.ModuleType("utils.files")
    for name, value in vars(real_files).items():
        if name != "probe_atomic_write":
            setattr(legacy, name, value)
    monkeypatch.setitem(sys.modules, "utils.files", legacy)
    monkeypatch.setattr(utils, "files", legacy)

    auth_codex = importlib.import_module("hermes_cli.auth_codex")
    auth_path = tmp_path / "auth.json"
    entry = {"id": "row-1", "access_token": "tok-old", "refresh_token": "ref-single-use"}
    store = {"credential_pool": {"openai-codex": [dict(entry)]}}
    refresh_calls: list[tuple[str, str]] = []
    monkeypatch.setattr("hermes_cli.auth._auth_file_path", lambda: auth_path)
    monkeypatch.setattr("hermes_cli.auth._auth_store_lock", lambda *_a, **_kw: contextlib.nullcontext())
    monkeypatch.setattr("hermes_cli.auth._load_auth_store", lambda _target=None: store)
    monkeypatch.setattr(auth_codex, "_codex_pool_owner_store", lambda: auth_path)
    monkeypatch.setattr(auth_codex, "_codex_access_token_is_expiring", lambda _tok, _skew: True)
    monkeypatch.setattr(
        auth_codex,
        "_refresh_expired_codex_probe_token",
        lambda acc, ref: refresh_calls.append((acc, ref)) or {"access_token": "tok-new"},
    )

    assert auth_codex._rotate_expired_codex_pool_entry(entry) is None
    assert refresh_calls == []
