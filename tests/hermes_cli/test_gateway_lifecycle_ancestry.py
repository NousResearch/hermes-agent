"""Gateway descendants must refuse self-targeting lifecycle actions (#110687)."""

import json
import os
import socket
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gateway import restart, status
from hermes_cli import gateway as gw
from terminal_backends.local import LocalEnvironment
from terminal_backends.ssh import SSHEnvironment


@pytest.fixture(params=[
    "descendant", "missing", "stale", "profile-mismatch", "sibling", "own-pid",
    "marker-only", "cycle", "reused-pid", "unrelated-process", "supervised-own-pid",
    "malformed-numeric", "identity-error",
])
def gateway_process_tree(request, monkeypatch, tmp_path):
    """Use native metadata validation and ancestry, replacing only OS process probes."""
    case = request.param
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for name in (
        "_HERMES_GATEWAY", "INVOCATION_ID", "XPC_SERVICE_NAME",
        "HERMES_S6_SUPERVISED_CHILD", "HERMES_SUPERVISED_CHILD",
        restart.EXTERNAL_GATEWAY_SUPERVISOR_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    if case in {"own-pid", "marker-only", "supervised-own-pid"}:
        monkeypatch.setenv("_HERMES_GATEWAY", "1")
    if case in {"marker-only", "supervised-own-pid"}:
        monkeypatch.setenv("INVOCATION_ID", "test-supervisor")

    current_pid = os.getpid()
    gateway_pid = current_pid if case in {"own-pid", "supervised-own-pid"} else 424242
    parents = {current_pid: 424243, 424243: gateway_pid, gateway_pid: 1}
    if case == "sibling":
        parents[424243] = 1
    if case == "cycle":
        parents[424243] = current_pid
    parent_calls = []

    def parent_pid(pid):
        parent_calls.append(pid)
        return parents.get(pid)

    def process_start(pid):
        if case == "identity-error":
            raise PermissionError("process identity unavailable")
        return 200 if case == "reused-pid" else 100

    monkeypatch.setattr(gw, "_get_parent_pid", parent_pid)
    monkeypatch.setattr(status, "_pid_exists", lambda pid: case != "stale" and pid == gateway_pid)
    monkeypatch.setattr(status, "_get_process_start_time", process_start)
    monkeypatch.setattr(
        status, "_read_process_cmdline",
        lambda pid: "python unrelated.py" if case == "unrelated-process" else "hermes gateway run",
    )
    monkeypatch.setattr(status, "is_gateway_runtime_lock_active", lambda path: path.exists())
    record = json.dumps({
        "pid": gateway_pid, "start_time": 100, "kind": status._GATEWAY_KIND,
        "argv": ["hermes", "gateway", "run"],
        "hermes_home": str(tmp_path / "other-profile" if case == "profile-mismatch" else tmp_path),
    })
    if case == "malformed-numeric":
        record = '{"pid":1e309}'
    identity_files = [tmp_path / "gateway.pid", tmp_path / "gateway.lock"]
    if case not in {"missing", "marker-only"}:
        for path in identity_files:
            path.write_text(record, encoding="utf-8")
    before = [path.read_bytes() if path.exists() else None for path in identity_files]

    yield SimpleNamespace(blocked=case in {"descendant", "supervised-own-pid"}, pid=gateway_pid)

    # Probes must not clean stale/mismatched identity records or loop on cyclic ancestry.
    assert [path.read_bytes() if path.exists() else None for path in identity_files] == before
    assert len(parent_calls) == len(set(parent_calls))
    if case in {"own-pid", "supervised-own-pid"}:
        assert parent_calls == []


@pytest.mark.parametrize("action", ["stop", "restart", "uninstall"])
def test_validated_ancestry_before_cli_dispatch(monkeypatch, gateway_process_tree, action, capsys):
    class ReachedServiceDispatch(Exception):
        pass

    def service_dispatch(*args, **kwargs):
        raise ReachedServiceDispatch("gateway command reached service dispatch")

    monkeypatch.setattr(gw, "is_managed", lambda: False)
    monkeypatch.setattr(gw, "_service_mgmt_blocked", lambda: False)
    monkeypatch.setattr(gw, "find_gateway_pids", lambda: [424242])
    monkeypatch.setattr(gw, "_guard_named_profile_under_multiplexer", lambda **kwargs: None)
    monkeypatch.setattr(gw, "_dispatch_via_service_manager_if_s6", service_dispatch)
    monkeypatch.setattr(gw, "_dispatch_all_via_service_manager_if_s6", service_dispatch)
    monkeypatch.setattr(gw, "_service_backend", lambda: "launchd")
    monkeypatch.setattr(gw, "_service_call", service_dispatch)
    args = Namespace(gateway_command=action, all=False, system=False, force=True)

    if gateway_process_tree.blocked:
        with pytest.raises(SystemExit) as exc:
            gw.gateway_command(args)
        assert exc.value.code == 1
        assert "Refusing" in capsys.readouterr().out
    else:
        with pytest.raises(ReachedServiceDispatch):
            gw.gateway_command(args)


@pytest.mark.parametrize("gateway_process_tree", ["descendant"], indirect=True)
@pytest.mark.parametrize("outcome", ["replaced", "failed", "incompatible"])
def test_descendant_listener_only_never_restarts_the_gateway(
    gateway_process_tree, monkeypatch, tmp_path, outcome,
):
    from hermes_cli import update_listener_switch
    from tests.hermes_cli.test_gateway_service_choice import _parse

    replace = Mock(return_value=SimpleNamespace(
        status=outcome, reason="not confirmed", gateway_pid=gateway_process_tree.pid,
        old_listener_pid=101, new_listener_pid=102,
    ))
    monkeypatch.setattr(update_listener_switch, "replace_isolated_listener", replace)
    dispatch = Mock(side_effect=AssertionError("listener replacement must not restart the service"))
    monkeypatch.setattr(gw, "_dispatch_via_service_manager_if_s6", dispatch)
    monkeypatch.setattr(gw, "_dispatch_all_via_service_manager_if_s6", dispatch)
    monkeypatch.setattr(gw, "_host_multiplexer_for_all_verb", lambda: SimpleNamespace(pid=gateway_process_tree.pid))
    argv = ["gateway", "restart", "--listener-only"]
    if outcome == "incompatible":
        argv.append("--all")
    args = _parse(argv, gw.gateway_command)
    if outcome == "incompatible":
        with pytest.raises(SystemExit, match="cannot be combined"):
            args.func(args)
        replace.assert_not_called()
        return
    if outcome == "failed":
        with pytest.raises(SystemExit, match="No service restart requested"):
            args.func(args)
    else:
        args.func(args)
    replace.assert_called_once_with(tmp_path, expected_pid=gateway_process_tree.pid, require_ready=False, timeout=10.0)


@pytest.mark.parametrize("gateway_process_tree", ["descendant"], indirect=True)
@pytest.mark.parametrize("action", ["restart", "stop"])
@pytest.mark.parametrize("child", ["dashboard", "agent", "reused-pid", "wrong-spawner", "wrong-verb", "all"])
@pytest.mark.asyncio
async def test_only_the_recorded_dashboard_child_can_dispatch_its_action(
    gateway_process_tree, monkeypatch, tmp_path, child, action,
):
    pytest.importorskip("fastapi")
    from gateway import action_handoff, host_attach
    from hermes_cli import gateway_lifecycle_guards, web_server, web_server_gateway as dashboard
    from hermes_cli.web_routers import actions, ops
    from tests.hermes_cli.test_gateway_service_choice import _parse

    # Exercise the route, detached launch and real same-home handoff without starting a process.
    parent, pid = gateway_process_tree.pid, os.getpid()
    launched = Mock(return_value=SimpleNamespace(pid=pid + 1 if child == "agent" else pid))
    monkeypatch.setattr(gateway_lifecycle_guards, "live_work", lambda home, profile: None)
    monkeypatch.setattr(host_attach, "host_gateway", lambda: None)
    with monkeypatch.context() as mount:
        mount.setattr(os, "getpid", lambda: parent)
        mount.setattr(action_handoff.process_ownership, "owns", lambda home: home == tmp_path)
        mount.setattr("agent.memory_provider.spawn_context_thread", Mock())
        mount.setattr(dashboard, "reap_in_background", Mock())
        mount.setattr(web_server, "_LAST_GATEWAY_RESTART", None)
        for table in ("_ACTION_PROCS", "_ACTION_COMMANDS", "_ACTION_IDS", "_ACTION_RESULTS", "_ACTION_LOG_STARTS"):
            mount.setattr(dashboard, table, {})
        mount.setattr(dashboard, "_ACTION_LOG_DIR", tmp_path / "logs")
        mount.setattr(dashboard, "_action_targets_system_gateway", lambda cmd: False)
        mount.setattr("terminal_backends.local.host_gateway_child_env", lambda: {
            "HERMES_HOME": str(tmp_path), "_HERMES_GATEWAY": "1",
        })
        mount.setattr(dashboard.subprocess, "Popen", launched)
        if child in {"reused-pid", "wrong-spawner"}:
            stale = pid if child == "reused-pid" else parent
            mount.setattr(status, "_get_process_start_time", lambda p: 99 if p == stale else 100)
        if action == "restart":
            await actions.restart_gateway("default")
        else:
            await ops.stop_gateway("default")

    cmd = launched.call_args.args[0]
    argv = ["gateway", action] + (["--interrupt"] if action == "restart" else [])
    assert cmd[-len(argv) - 2:] == ["-p", "default", *argv]
    env = launched.call_args.kwargs["env"]
    assert "_HERMES_GATEWAY" not in env
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(os, "getppid", lambda: parent)
    monkeypatch.setattr(gw, "_get_parent_pid", {pid: parent}.get)
    monkeypatch.setattr(gw, "_guard_named_profile_under_multiplexer", lambda **kw: None)
    monkeypatch.setattr(gw, "find_gateway_pids", lambda: [parent])
    monkeypatch.setattr(gw, "supports_systemd_services", lambda: False)
    monkeypatch.setattr(gw, "_host_multiplexer_for_all_verb", lambda: SimpleNamespace(pid=parent, home=tmp_path))
    dispatch = Mock(return_value=True)
    monkeypatch.setattr(gw, "_dispatch_via_service_manager_if_s6", dispatch)
    monkeypatch.setattr(gw, "_dispatch_all_via_service_manager_if_s6", dispatch)
    if child == "wrong-verb":
        argv[1] = "stop" if action == "restart" else "restart"
    if child == "all":
        argv.append("--all")
    args = _parse(argv, gw.gateway_command)
    if child == "dashboard":
        args.func(args)
        dispatch.assert_called_once_with(action)
    else:
        with pytest.raises(SystemExit) as exc:
            args.func(args)
        assert exc.value.code == 1
        dispatch.assert_not_called()


@pytest.mark.parametrize("gateway_process_tree", ["descendant", "sibling"], indirect=True)
@pytest.mark.parametrize("rendezvous", [True, False])
@pytest.mark.parametrize("command", ["stop", "restart"])
def test_all_checks_the_host_from_a_profile_without_its_own_pid(
    gateway_process_tree, monkeypatch, tmp_path, rendezvous, command,
):
    from gateway import host_attach
    from hermes_cli import gateway_lifecycle_guards

    named = tmp_path / "profiles" / "worker"
    named.mkdir(parents=True)
    (named / "config.yaml").touch()
    monkeypatch.setenv("HERMES_HOME", str(named))
    assert status.get_running_pid(cleanup_stale=False) is None
    owner = host_attach.HostGateway(gateway_process_tree.pid, tmp_path, ("default", "worker"))
    monkeypatch.setattr(host_attach, "host_gateway", lambda: owner if rendezvous else None)
    if rendezvous:
        monkeypatch.setattr(status, "live_gateway_pid_for_home", lambda home: None)
    monkeypatch.setattr(gateway_lifecycle_guards, "refuse_while_sessions_live", lambda *a: None)
    dispatch = Mock(return_value=True)
    monkeypatch.setattr(gw, "_dispatch_all_via_service_manager_if_s6", dispatch)
    args = Namespace(gateway_command=command, all=True, interrupt=True)
    if gateway_process_tree.blocked:
        with pytest.raises(SystemExit) as exc:
            gw.gateway_command(args)
        assert exc.value.code == 1
        dispatch.assert_not_called()
    else:
        gw.gateway_command(args)
        dispatch.assert_called_once_with(command)


@pytest.fixture
def terminal_execution(request, monkeypatch, tmp_path):
    import tools.terminal_tool as tt

    calls = []
    backend = getattr(request, "param", LocalEnvironment)
    # Keep real backend identity while replacing shell/network I/O. Construction
    # would open a shell or SSH connection, neither of which this guard test needs.
    env = backend.__new__(backend)
    env.env = {}
    env.cwd = str(tmp_path)
    if isinstance(env, SSHEnvironment):
        env.host = "192.0.2.20"

    def execute(command, **kwargs):
        calls.append(command)
        return {"output": "", "returncode": 0}

    monkeypatch.setattr(env, "execute", execute, raising=False)
    monkeypatch.setattr(tt, "_start_cleanup_thread", lambda: None)
    monkeypatch.setattr(tt, "_active_environments", {"default": env})
    monkeypatch.setattr(tt, "_last_activity", {"default": 0.0})
    monkeypatch.setattr(tt, "_task_env_overrides", {})
    monkeypatch.setattr(tt, "_get_env_config", lambda: {
        "env_type": "local", "cwd": str(tmp_path), "timeout": 60, "lifetime_seconds": 3600,
    })
    monkeypatch.setattr(tt, "_check_all_guards", lambda *a, **k: {"approved": True})
    return calls


@pytest.mark.parametrize(("force", "command"), [
    (False, "hermes gateway restart"),
    (True, "hermes gateway restart"),
    (False, "printf ordinary"),
])
def test_validated_ancestry_before_terminal_execution(gateway_process_tree, terminal_execution, force, command):
    import tools.terminal_tool as tt

    result = json.loads(tt.terminal_tool(command=command, force=force))

    if gateway_process_tree.blocked and command == "hermes gateway restart":
        assert result["exit_code"] == 1
        assert "Blocked" in result["error"]
        assert terminal_execution == []
    else:
        assert result["exit_code"] == 0
        assert terminal_execution == [command]


@pytest.mark.parametrize("gateway_process_tree", ["descendant", "supervised-own-pid"], indirect=True)
@pytest.mark.parametrize("target", ["gateway", "other"])
@pytest.mark.parametrize("force", [False, True])
def test_terminal_pid_kill_targets_validated_gateway(gateway_process_tree, terminal_execution, target, force):
    import tools.terminal_tool as tt

    pid = gateway_process_tree.pid if target == "gateway" else 424244
    command = f"kill -TERM {pid}"
    result = json.loads(tt.terminal_tool(command=command, force=force))

    if target == "gateway":
        assert result["exit_code"] == 1
        assert "Blocked" in result["error"]
        assert terminal_execution == []
    else:
        assert result["exit_code"] == 0
        assert terminal_execution == [command]


@pytest.mark.parametrize("gateway_process_tree", ["descendant"], indirect=True)
@pytest.mark.parametrize("env_type", ["local", "ssh"])
@pytest.mark.parametrize("host", ["localhost", "192.0.2.10", "remote.example", None])
def test_pid_guard_respects_backend_namespace(gateway_process_tree, tmp_path, env_type, host):
    from tools.terminal_tool_guards import gateway_lifecycle_block

    env = None
    if env_type == "ssh":
        env = SSHEnvironment.__new__(SSHEnvironment)
        env.host = host
        env.cwd = str(tmp_path)
    result = gateway_lifecycle_block(
        command=f"kill -TERM {gateway_process_tree.pid}",
        env=env, env_type=env_type,
        cwd=str(tmp_path), workdir=None, session_key="default",
    )
    assert (result is not None) == (env_type == "local")


def test_hosted_scope_skips_identity_probes(monkeypatch, tmp_path):
    from terminal_backends import hosted_scope
    from tools.terminal_tool_guards import gateway_lifecycle_block

    probes = []
    monkeypatch.setenv("_HERMES_GATEWAY", "1")
    monkeypatch.setenv("INVOCATION_ID", "test-supervisor")
    monkeypatch.setattr(hosted_scope, "hosted_scope", lambda: object())
    monkeypatch.setattr(status, "get_running_pid", lambda **kwargs: probes.append(kwargs))

    assert gateway_lifecycle_block(
        command="hermes gateway restart", env=None, env_type="local",
        cwd=str(tmp_path), workdir=None, session_key="default",
    ) is None
    assert probes == []


@pytest.fixture
def ssh_host_addresses(monkeypatch):
    import psutil

    monkeypatch.setattr(psutil, "net_if_addrs", lambda: {"test": [
        SimpleNamespace(family=socket.AF_INET, address="192.0.2.10"),
        SimpleNamespace(family=socket.AF_INET6, address="2001:db8::10%test"),
    ]})
    monkeypatch.setattr(socket, "getaddrinfo", Mock(side_effect=AssertionError("must not resolve DNS")))


@pytest.mark.parametrize("gateway_process_tree", ["descendant"], indirect=True)
@pytest.mark.parametrize("terminal_execution", [SSHEnvironment], indirect=True)
@pytest.mark.parametrize("host", ["192.0.2.20", "2001:db8::20"])
@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize("command", [
    "hermes gateway restart",
    "systemctl --user restart hermes-gateway",
    "launchctl kickstart -k gui/501/ai.hermes.gateway",
    "sh -c 'hermes gateway stop'",
])
def test_ssh_backend_lifecycle_does_not_target_local_ancestor(
    gateway_process_tree, terminal_execution, ssh_host_addresses, monkeypatch, tmp_path, command, background, host,
):
    import tools.terminal_tool as tt
    from terminal_backends.process_registry import process_registry

    monkeypatch.setattr(tt._active_environments["default"], "host", host)
    spawn = Mock(return_value=SimpleNamespace(id="remote-test", pid=None, cwd=str(tmp_path)))
    monkeypatch.setattr(process_registry, "spawn_via_env", spawn)
    monkeypatch.setattr(process_registry, "spawn_local", Mock(side_effect=AssertionError("must stay remote")))
    monkeypatch.setattr(tt, "_get_env_config", lambda: {
        "env_type": "ssh", "cwd": str(tmp_path), "timeout": 60, "lifetime_seconds": 3600,
    })
    result = json.loads(tt.terminal_tool(command=command, force=True, background=background))
    assert result["exit_code"] == 0
    if background:
        spawn.assert_called_once()
        assert spawn.call_args.kwargs["env"] is tt._active_environments["default"]
        assert spawn.call_args.kwargs["command"] == command
        assert terminal_execution == []
    else:
        spawn.assert_not_called()
        assert terminal_execution == [command]


@pytest.mark.parametrize("gateway_process_tree", ["descendant"], indirect=True)
@pytest.mark.parametrize("terminal_execution", [SSHEnvironment], indirect=True)
@pytest.mark.parametrize(("host", "probe_error"), [
    ("localhost", False), ("LOCALHOST.", False),
    ("127.0.0.1", False), ("127.1.2.3", False), ("::1", False),
    ("::ffff:127.0.0.1", False), ("192.0.2.10", False),
    ("2001:db8::10", False), ("::ffff:192.0.2.10", False),
    ("0.0.0.0", False), ("::", False),
    (socket.gethostname(), False), ("remote.example", False), (None, False),
    ("192.0.2.20", True),
])
@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize("command", [
    "hermes gateway stop",
    "systemctl --user stop hermes-gateway",
    "launchctl bootout gui/501/ai.hermes.gateway",
])
def test_same_host_or_unverified_ssh_blocks_service_stop_before_dispatch(
    gateway_process_tree, terminal_execution, ssh_host_addresses, monkeypatch, tmp_path,
    host, probe_error, force, background, command,
):
    import psutil
    import tools.terminal_tool as tt
    from terminal_backends.process_registry import process_registry

    env = tt._active_environments["default"]
    monkeypatch.setattr(env, "host", host)
    if probe_error:
        monkeypatch.setattr(psutil, "net_if_addrs", Mock(side_effect=OSError("interfaces unavailable")))
    spawn = Mock(return_value=SimpleNamespace(id="blocked-ssh-test", pid=None, cwd=str(tmp_path)))
    monkeypatch.setattr(process_registry, "spawn_via_env", spawn)
    monkeypatch.setattr(process_registry, "spawn_local", Mock(side_effect=AssertionError("must not spawn")))
    monkeypatch.setattr(tt, "_get_env_config", lambda: {
        "env_type": "ssh", "cwd": str(tmp_path), "timeout": 60, "lifetime_seconds": 3600,
    })
    result = json.loads(tt.terminal_tool(command=command, force=force, background=background))
    assert result["exit_code"] == 1
    assert "Blocked" in result["error"]
    assert terminal_execution == []
    spawn.assert_not_called()


@pytest.mark.parametrize("gateway_process_tree", ["supervised-own-pid"], indirect=True)
@pytest.mark.parametrize("terminal_execution", [SSHEnvironment, LocalEnvironment, SimpleNamespace], indirect=True)
@pytest.mark.parametrize("background", [False, True])
def test_cold_ssh_checks_the_acquired_backend_after_consent(
    gateway_process_tree, terminal_execution, ssh_host_addresses, monkeypatch, tmp_path, background,
):
    import tools.terminal_tool as tt
    from terminal_backends.process_registry import process_registry

    # Leave the cache empty so the real acquisition path runs only after consent.
    backend = tt._active_environments.pop("default")
    create = Mock(return_value=backend)
    approve = Mock(return_value={"approved": False, "message": "denied"})
    spawn = Mock(return_value=SimpleNamespace(id="ssh-test", pid=None, cwd=str(tmp_path)))
    monkeypatch.setattr(tt, "_get_env_config", lambda: {
        "env_type": "ssh", "cwd": str(tmp_path), "timeout": 60, "lifetime_seconds": 3600,
    })
    monkeypatch.setattr(tt, "_create_configured_env", create)
    monkeypatch.setattr(tt, "_check_all_guards", approve)
    monkeypatch.setattr(process_registry, "spawn_via_env", spawn)
    monkeypatch.setattr(process_registry, "spawn_local", Mock(side_effect=AssertionError("must stay remote")))

    blocked = json.loads(tt.terminal_tool(command="hermes gateway stop", background=background))
    assert "cannot restart, stop" in blocked["error"]
    approve.assert_not_called()
    create.assert_not_called()

    command = "printf ordinary"
    denied = json.loads(tt.terminal_tool(command=command, background=background))
    assert denied["error"] == "denied"
    create.assert_not_called()

    approve.return_value = {"approved": True}
    result = json.loads(tt.terminal_tool(command=command, background=background))
    create.assert_called_once()
    if not isinstance(backend, SSHEnvironment):
        assert "acquired backend is not SSH" in result["error"]
        assert terminal_execution == []
        spawn.assert_not_called()
    elif background:
        assert result["exit_code"] == 0
        spawn.assert_called_once()
        assert spawn.call_args.kwargs["env"] is backend
    else:
        assert result["exit_code"] == 0
        assert terminal_execution == [command]


@pytest.mark.parametrize("gateway_process_tree", ["descendant"], indirect=True)
@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize("command", ["hermes gateway restart", "kill -TERM {pid}"])
def test_ssh_policy_cannot_exempt_cached_local_backend(
    gateway_process_tree, terminal_execution, monkeypatch, tmp_path, command, background,
):
    import tools.terminal_tool as tt
    from terminal_backends.process_registry import process_registry

    # _acquire_env must see the real cache: changing policy does not recreate it.
    cached = tt._active_environments["default"]
    assert isinstance(cached, LocalEnvironment)
    monkeypatch.setattr(tt, "_get_env_config", lambda: {
        "env_type": "ssh", "cwd": str(tmp_path), "timeout": 60, "lifetime_seconds": 3600,
    })
    spawn = Mock(return_value=SimpleNamespace(id="wrong-backend", pid=None, cwd=str(tmp_path)))
    monkeypatch.setattr(process_registry, "spawn_via_env", spawn)
    monkeypatch.setattr(process_registry, "spawn_local", Mock(side_effect=AssertionError("must not spawn")))
    result = json.loads(tt.terminal_tool(
        command=command.format(pid=gateway_process_tree.pid), force=True, background=background,
    ))
    assert result["exit_code"] == 1
    assert "Blocked" in result["error"]
    assert terminal_execution == []
    spawn.assert_not_called()
    assert tt._active_environments["default"] is cached


@pytest.mark.parametrize("gateway_process_tree", ["descendant"], indirect=True)
@pytest.mark.parametrize("command", [
    "hermes gateway uninstall --keep-running",
    "hermes gateway uninstall --decline --keep-running --system",
    'hermes gateway unin"stall" "--keep-running"',
])
def test_terminal_allows_systemd_autostart_only_removal(
    gateway_process_tree, terminal_execution, monkeypatch, command,
):
    import tools.terminal_tool as tt

    monkeypatch.setattr(gw, "_service_backend", lambda: "systemd")
    result = json.loads(tt.terminal_tool(command=command, force=True))
    assert result["exit_code"] == 0
    assert terminal_execution == [command]


@pytest.mark.parametrize(("gateway_process_tree", "terminal_execution", "cron", "allowed"), [
    ("descendant", LocalEnvironment, False, True),
    ("descendant", LocalEnvironment, True, False),
    ("descendant", SSHEnvironment, False, False),  # cached backend disagrees with local config
    ("supervised-own-pid", LocalEnvironment, False, False),
], indirect=["gateway_process_tree", "terminal_execution"])
def test_terminal_listener_only_is_scoped_to_local_non_cron_descendants(
    gateway_process_tree, terminal_execution, monkeypatch, cron, allowed,
):
    import tools.terminal_tool as tt

    monkeypatch.setenv("HERMES_CRON_SESSION", "1" if cron else "")
    command = "hermes gateway restart --listener-only"
    result = json.loads(tt.terminal_tool(command=command, force=True))
    assert result["exit_code"] == (0 if allowed else 1)
    assert terminal_execution == ([command] if allowed else [])


@pytest.mark.parametrize("gateway_process_tree", ["descendant"], indirect=True)
@pytest.mark.parametrize("command", [
    "hermes gateway uninstall",
    "hermes gateway restart --listener-only --all",
    "hermes gateway restart --listener-only-extra",
    "hermes gateway stop --listener-only",
    "hermes gateway restart\n--listener-only",
    "hermes gateway restart; echo --listener-only",
    "hermes gateway restart --listener-only; systemctl --user restart hermes-gateway",
    "sh -c 'hermes gateway restart --listener-only'",
    "hermes gateway restart --keep-running",
    "hermes gateway stop; echo --keep-running",
    "hermes gateway uninstall; echo --keep-running",
    "hermes gateway uninstall\n--keep-running",
    "hermes gateway uninstall --keep-running; hermes gateway stop",
    "hermes gateway uninstall --keep-running && hermes gateway restart",
    "env FLAG=--keep-running hermes gateway uninstall",
    "sh -c 'hermes gateway uninstall' --keep-running",
    'hermes gateway uninstall "$(hermes gateway stop)" --keep-running',
    "ssh -o 'ProxyCommand=hermes gateway stop' remote.example true",
    "ssh -o PermitLocalCommand=yes -o 'LocalCommand=hermes gateway restart' remote.example true",
    "ssh remote.example true; hermes gateway restart",
])
def test_local_lifecycle_cannot_borrow_safe_flags_or_ssh_scope(
    gateway_process_tree, terminal_execution, monkeypatch, command,
):
    import tools.terminal_tool as tt

    monkeypatch.setattr(gw, "_service_backend", lambda: "systemd")
    result = json.loads(tt.terminal_tool(command=command, force=True))
    assert result["exit_code"] == 1
    assert "Blocked" in result["error"]
    assert terminal_execution == []


@pytest.mark.parametrize("gateway_process_tree", ["descendant"], indirect=True)
@pytest.mark.parametrize("backend", ["launchd", "windows", None])
def test_autostart_exception_is_not_assumed_for_other_backends(
    gateway_process_tree, terminal_execution, monkeypatch, backend,
):
    import tools.terminal_tool as tt

    monkeypatch.setattr(gw, "_service_backend", lambda: backend)
    result = json.loads(tt.terminal_tool(command="hermes gateway uninstall --keep-running", force=True))
    assert result["exit_code"] == 1
    assert terminal_execution == []


@pytest.mark.parametrize("gateway_process_tree", ["descendant", "supervised-own-pid"], indirect=True)
@pytest.mark.parametrize("system", [False, True])
def test_cli_systemd_keep_running_only_disables_autostart(
    gateway_process_tree, monkeypatch, tmp_path, system,
):
    from hermes_cli import gateway_setup_service
    from tests.hermes_cli.test_gateway_service_choice import _parse

    unit = tmp_path / "hermes-gateway.service"
    unit.touch()
    calls = []
    monkeypatch.setattr(gw, "_service_mgmt_blocked", lambda: False)
    monkeypatch.setattr(gw, "_service_backend", lambda: "systemd")
    monkeypatch.setattr(gw, "_systemd_scope_preamble", lambda verb, scope, **kw: scope)
    monkeypatch.setattr(gw, "get_systemd_unit_path", lambda **kw: unit)
    monkeypatch.setattr(gw, "_systemd_unit_belongs_to_current_home", lambda scope: True)
    monkeypatch.setattr(gw, "_run_systemctl", lambda args, **kw: calls.append((args, kw)))
    monkeypatch.setattr(gateway_setup_service, "_systemd_unit_enabled", lambda gw, scope: False)
    args = _parse(["gateway", "uninstall", "--keep-running"] + (["--system"] if system else []),
                  lambda args: pytest.fail("must not run the stopping uninstall path"))
    if gateway_process_tree.pid == os.getpid():
        with pytest.raises(SystemExit) as exc:
            args.func(args)
        assert exc.value.code == 1
        assert calls == []
        return
    args.func(args)
    assert calls == [(["disable", gw.get_service_name()], {"system": system, "check": False, "timeout": 30})]
    assert unit.exists()


@pytest.mark.parametrize("gateway_process_tree", ["descendant"], indirect=True)
@pytest.mark.parametrize("backend", ["launchd", "windows", None])
def test_cli_keep_running_retains_guard_for_other_backends(
    gateway_process_tree, monkeypatch, backend,
):
    from hermes_cli.gateway_setup_service import disable_login_service

    monkeypatch.setattr(gw, "_service_mgmt_blocked", lambda: False)
    monkeypatch.setattr(gw, "_service_backend", lambda: backend)
    with pytest.raises(SystemExit) as exc:
        disable_login_service(Namespace(system=False))
    assert exc.value.code == 1
