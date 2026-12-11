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
        "pid": gateway_pid, "start_time": 100, "kind": "gateway",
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

    monkeypatch.setattr(env, "execute", execute)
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


@pytest.mark.parametrize("gateway_process_tree", ["descendant"], indirect=True)
@pytest.mark.parametrize("command", [
    "hermes gateway uninstall",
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
