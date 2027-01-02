"""Every place that starts a Hermes process hands on the ``HERMES_ALLOW_PRIVATE_URLS`` this one was started
with, never the value its ``.env`` put into ``os.environ``. ``tests/utils/test_url_safety.py`` runs the
started process and asks it what it allows; here each remaining place is checked for what it passes."""

import contextlib
import os
import subprocess
from types import SimpleNamespace

import pytest

from hermes_cli import private_urls_env

NAME = private_urls_env.NAME


class _Spawned(Exception):
    pass


@pytest.fixture
def spawned(monkeypatch):
    """The environments handed to a spawn; the first spawn ends the call under test."""
    seen = []

    def spawn(*_args, env=None, **_kwargs):
        if env is None:
            return SimpleNamespace(returncode=0)  # the updater's sudo preflight, which is no Hermes process
        seen.append(dict(env))
        raise _Spawned

    for name in ("Popen", "call", "run"):
        monkeypatch.setattr(subprocess, name, spawn)
    monkeypatch.setattr(os, "execvp", lambda *_args: spawn(env=os.environ))
    monkeypatch.setattr(os, "execvpe", lambda _file, _args, env: spawn(env=env))
    return seen


def _relaunch(_homes, _monkeypatch):
    from hermes_cli.relaunch import relaunch
    relaunch(["update"], preserve_inherited=False)


def _update_completion(homes, _monkeypatch):
    from hermes_cli.update_completion import run_completion
    run_completion({"source": str(homes.root), "home": str(homes.root)})


def _abort_recovery(_homes, _monkeypatch):
    from hermes_cli.update_abort_recovery import _run_fresh_recovery_process
    _run_fresh_recovery_process([], {}, gateway_mode=False, recover_serve=False, skip_units=())


def _owning_install(homes, monkeypatch):
    from hermes_cli import update_owning_install
    monkeypatch.setattr(update_owning_install, "owning_install_root", lambda _root: homes.root)
    update_owning_install.retarget_to_owning_install(homes.root)


def _update_command(homes, _monkeypatch):
    from gateway.slash_commands import _spawn_detached_update
    _spawn_detached_update(["hermes"], homes.root / "out", homes.root / "code")


def _dashboard_after_update(_homes, _monkeypatch):
    from hermes_cli.main_dashboard import _respawn_dashboard_processes
    _respawn_dashboard_processes([["hermes", "dashboard"]])


def _named_profile_dashboard(homes, monkeypatch):
    from hermes_cli.main_dashboard import _route_named_profile_dashboard
    monkeypatch.setenv("HERMES_HOME", str(homes.served))
    monkeypatch.delenv("HERMES_DESKTOP", raising=False)
    _route_named_profile_dashboard(SimpleNamespace(port=1, host="127.0.0.1", no_open=True), False, "", "")


def _backend_migration(homes, monkeypatch):
    from hermes_cli.gateway_migrate_backends_host import SystemHost
    monkeypatch.setattr(SystemHost, "gateway_kind", lambda _self: None)
    monkeypatch.setattr(SystemHost, "own_unit", lambda _self: None)  # the tests may run inside a unit
    SystemHost(homes.root).spawn_detached(["gateway", "migrate"], homes.root / "logs" / "run.log")


def _tui(_homes, monkeypatch):
    from hermes_cli import main_tui_launch
    monkeypatch.setattr(main_tui_launch, "_make_tui_argv", lambda *_args, **_kwargs: (["node"], None))
    main_tui_launch._launch_tui()


def _cli_exec(_homes, _monkeypatch):
    from tui_gateway import server
    server._methods["cli.exec"](1, {"argv": ["update"]})


def _compute_host(homes, _monkeypatch):
    from tui_gateway.host_supervisor import HostSupervisor
    HostSupervisor(registry_path=homes.root / "host.json", expected_build_sha="unknown", autostart=False).start()


def _slash_worker(profile):
    def start(homes, _monkeypatch):
        from tui_gateway.slash_worker_client import _SlashWorker
        _SlashWorker("key", "", profile_home=str(homes.served) if profile == "served" else None)
    return start


def _kanban_worker(assignee):
    def start(homes, monkeypatch):
        from hermes_cli import kanban_db, kanban_db_dispatch
        monkeypatch.setattr("hermes_cli.kanban_worker_preflight.refuse_unresolved_model", lambda *_args: None)
        monkeypatch.setattr(kanban_db, "worker_logs_dir", lambda board=None: homes.root / "logs")
        task = kanban_db.Task(
            id="t_1", title="t", body=None, assignee=assignee, status="in_progress", priority=0, created_by=None,
            created_at=0, started_at=None, completed_at=None, workspace_kind="scratch", workspace_path=None,
            claim_lock=None, claim_expires=None, tenant=None)
        kanban_db_dispatch._default_spawn(task, str(homes.root))
    return start


@pytest.fixture
def homes(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    served = root / "profiles" / "served"
    served.mkdir(parents=True)
    for home in (root, served):
        (home / ".env").write_text(f"{NAME}=true\n", encoding="utf-8")
        (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(root))
    return SimpleNamespace(root=root, served=served)


@pytest.fixture(params=[None, "false"])
def started(request, homes, monkeypatch):
    """This process was started with the parameter and has since loaded ``true`` from its ``.env``."""
    monkeypatch.setitem(private_urls_env._START_VALUE, NAME, request.param)
    monkeypatch.setenv(NAME, "true")
    return request.param


@pytest.mark.parametrize("start", [
    pytest.param(_relaunch, marks=pytest.mark.platforms("posix")),  # Windows has no exec
    _update_completion, _abort_recovery, _owning_install, _update_command, _dashboard_after_update,
    _named_profile_dashboard, _backend_migration, _tui, _cli_exec, _compute_host,
    _kanban_worker("default"), _kanban_worker("served"), _slash_worker("default"), _slash_worker("served"),
])
def test_a_spawn_hands_on_the_start_value(start, started, homes, spawned, monkeypatch):
    with contextlib.suppress(_Spawned):
        start(homes, monkeypatch)
    assert spawned[0].get(NAME) == started


def _desktop_app(_homes, _monkeypatch):
    from hermes_cli.bundled_app import desktop_app_env
    return desktop_app_env()


def _update_replay_of_a_named_gateway(homes, monkeypatch):
    from hermes_cli.update_cmd_posix_pause import _replay_env
    monkeypatch.setenv("HERMES_HOME", str(homes.served))
    return _replay_env(str(homes.served))


def _web_chat(profile):
    def build(_homes, monkeypatch):
        from hermes_cli import main_tui_launch, web_server_chat
        monkeypatch.setattr(main_tui_launch, "_make_tui_argv", lambda *_args, **_kwargs: (["node"], None))
        return web_server_chat._resolve_chat_argv(profile=profile)[2]
    return build


def _sibling_restart(homes, _monkeypatch):
    from hermes_cli.gateway_restart_env import profile_gateway_restart_env
    return profile_gateway_restart_env(str(homes.served))


def _dashboard_action(*command):
    def build(_homes, _monkeypatch):
        from hermes_cli.web_server_gateway import _profile_action_environment
        return _profile_action_environment(list(command))
    return build


@pytest.mark.parametrize("build", [
    _desktop_app, _update_replay_of_a_named_gateway, _web_chat(None), _web_chat("served"),
    _sibling_restart, _dashboard_action("update"), _dashboard_action("-p", "served", "gateway", "restart"),
])
def test_a_built_environment_holds_the_start_value(build, started, homes, monkeypatch):
    assert build(homes, monkeypatch).get(NAME) == started


def test_a_shell_hook_still_sees_the_value_the_env_file_gave_this_process(started, homes):
    from terminal_backends.local import build_subprocess_env
    assert build_subprocess_env(scrub_secrets=False)[NAME] == "true"
