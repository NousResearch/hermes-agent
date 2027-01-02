"""Foreground local commands get the same transient systemd scope as background ones.

#70716 closed the failure domain for `terminal(background=true)` executors: a worker that
breaches its cgroup limit is killed alone instead of taking the gateway (and the messaging
control plane) with it. A *foreground* command still ran inside the gateway's own cgroup, so
the same heavy build/test could still kill the control plane.
"""

from __future__ import annotations

import fnmatch
import glob
import os
import shutil
import subprocess
from pathlib import Path
from typing import cast

import pytest

from gateway import systemd_scope
from agent.deadline import poll_until
from hermes_cli import update_lock
from hermes_cli._subprocess_compat import agent_job_prefix
from terminal_backends import process_registry
from terminal_backends import local as local_env

# systemd transient scopes only exist on Linux (the code is gated on that host fact).
pytestmark = pytest.mark.platforms("linux")


class _FakeProc:
    """Minimal Popen stand-in: bookkeeping attributes only, no reader thread."""

    _hermes_scope_unit: str | None = None

    def __init__(self, pid: int = 4242):
        self.pid = pid
        self.stdout = self.stderr = self.stdin = None
        self.returncode = None

    def poll(self):
        return None

    def wait(self, timeout=None):
        return 0

    def kill(self):
        return None


@pytest.mark.parametrize("case", ["scoped", "private_bus", "not_the_gateway", "not_systemd", "no_scope", "no_wrapper",
                                  "bus_gone"])
def test_gateway_command_is_wrapped_recorded_and_given_the_bus_env(monkeypatch, caplog, case):
    seen: dict = {}
    monkeypatch.setattr(local_env.subprocess, "Popen",
                        lambda args, **kw: (seen.update(argv=list(args), kwargs=kw), _FakeProc())[1])
    monkeypatch.setattr(local_env, "_find_bash", lambda: "/bin/bash")
    probed: list[int] = []
    monkeypatch.setattr(systemd_scope, "_is_supervised_gateway_process",
                        lambda: probed.append(1) or case != "not_the_gateway")
    monkeypatch.setattr(systemd_scope, "_systemd_run_user_scope_available", lambda: case != "no_scope")
    # "not_systemd" = an s6/Docker supervised gateway: no systemd unit, nothing to scope into.
    if case == "not_systemd":
        monkeypatch.delenv("INVOCATION_ID", raising=False)
    else:
        monkeypatch.setenv("INVOCATION_ID", "x")
    # "bus_gone" = the probe verdict is cached but the user bus vanished since; an address
    # inherited from the manager must not pass for a live bus.
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/1/bus")
    bus = {} if case == "bus_gone" else {"DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1/bus"}
    monkeypatch.setattr(systemd_scope, "systemd_user_bus_env", lambda base: {**base, **bus})
    # Probe said yes; "no_wrapper" = systemd-run is gone from PATH by spawn time.
    real_which = shutil.which
    monkeypatch.setattr(shutil, "which", lambda name, *a, **k: (
        None if case == "no_wrapper" else "/usr/bin/systemd-run") if name == "systemd-run" else real_which(name, *a, **k))
    monkeypatch.setattr(local_env, "_foreground_degraded_warned", False)
    # "private_bus" = this profile's Bot Desktop published its own Xfce session bus (#125830).
    from bots.desktop import runtime as bot_desktop_runtime
    published = {"DBUS_SESSION_BUS_ADDRESS": "unix:path=/tmp/xfce-bus"} if case == "private_bus" else {}
    monkeypatch.setattr(bot_desktop_runtime, "published_env", lambda: published)
    # No real snapshot bootstrap (it would wait out its timeouts against the fake Popen) and
    # never a real `systemctl --user stop` from the kill path.
    monkeypatch.setattr(local_env.LocalEnvironment, "init_session", lambda self: None)
    monkeypatch.setattr(systemd_scope, "_stop_systemd_unit", lambda unit, **kw: True)
    env = local_env.LocalEnvironment()
    caplog.set_level("WARNING", logger=local_env.logger.name)
    monkeypatch.setattr(local_env, "_foreground_scope_issued", False)

    proc = env._run_bash("true")

    argv, kwargs = seen["argv"], seen["kwargs"]
    # The command rides the env, off the shell's argv (a `pkill -f` in it would match the shell).
    shell = ["/bin/bash", *local_env.bash_env_argv()[1:]]
    assert kwargs["env"][local_env.COMMAND_ENV_VAR] == "true"
    if case not in ("scoped", "private_bus"):
        assert argv == [*agent_job_prefix(), *shell]
        assert getattr(proc, "_hermes_scope_unit", None) is None
        assert kwargs["env"] == {**local_env._make_run_env(env.env), local_env.COMMAND_ENV_VAR: "true"}
        assert local_env._foreground_scope_issued is False  # nothing for the host-exit sweep
        # No systemd unit: the free INVOCATION_ID check decides before the gateway probe
        # (which reads the gateway PID record) runs on every foreground command.
        assert (not probed) is (case == "not_systemd")
        # Every fallback after the gateway check is a degraded failure domain, reported once.
        assert ("share the gateway cgroup" in caplog.text) is (case in ("no_scope", "no_wrapper", "bus_gone"))
        return
    assert argv[0].endswith("systemd-run")
    # systemd-run reaches the user manager, but the command keeps the bus it was given.
    own_bus = ["env", "DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/xfce-bus"] if case == "private_bus" else []
    assert argv[argv.index("--") + 1:] == [*own_bus, *agent_job_prefix(), *shell]
    properties = [argv[i + 1] for i, token in enumerate(argv) if token == "--property"]
    assert "MemoryAccounting=yes" in properties
    # Own cgroup, but no background-worker cap: a big foreground build must not be OOM-killed.
    assert not any(p.startswith("MemoryMax=") for p in properties)
    # `--unit` takes the bare name; the recorded unit is what a kill path stops.
    assert proc._hermes_scope_unit == f"{argv[argv.index('--unit') + 1]}.scope"
    # The availability probe derives the user-bus variables, so the spawn must carry them
    # too or a system-level unit would fail where the probe succeeded.
    assert kwargs["env"]["DBUS_SESSION_BUS_ADDRESS"] == "unix:path=/run/user/1/bus"
    assert "share the gateway cgroup" not in caplog.text
    assert local_env._foreground_scope_issued is True  # arms the host-exit sweep
    # A scope left over from an earlier gateway with the same PID must not collide.
    assert env._run_bash("true")._hermes_scope_unit != proc._hermes_scope_unit


def test_scope_is_stopped_even_when_the_group_kill_raises_and_survives_adoption(monkeypatch, tmp_path):
    """The cgroup is the authoritative cleanup: an unexpected group-kill failure must not leak
    the transient unit, and a command yielded to the background keeps the unit to stop later."""
    stopped: list[str] = []

    def boom(proc):
        raise RuntimeError("group kill blew up")

    monkeypatch.setattr(local_env, "_kill_process_group_posix", boom)
    monkeypatch.setattr(systemd_scope, "_stop_systemd_unit",
                        lambda unit, **kw: stopped.append(unit) or True)
    monkeypatch.setattr(local_env.LocalEnvironment, "init_session", lambda self: None)
    env = local_env.LocalEnvironment()
    proc = _FakeProc(pid=4244)
    proc._hermes_scope_unit = "hermes-fg-4244-1.scope"
    proc.kill = lambda: stopped.append("parent")  # type: ignore[method-assign]

    with pytest.raises(RuntimeError):
        env._kill_process(proc)
    # The parent is signalled before the cgroup is torn down (tools/AGENTS.md order).
    assert stopped == ["parent", "hermes-fg-4244-1.scope"]

    # Hard exit (no wait allowed): the scope is SIGKILLed without blocking on systemctl.
    spawned: list[list[str]] = []
    monkeypatch.setattr(local_env.os, "killpg", lambda *a: None)
    monkeypatch.setattr(local_env.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(local_env.shutil, "which", lambda name, *a, **k: f"/usr/bin/{name}")
    monkeypatch.setattr(local_env.subprocess, "Popen", lambda args, **kw: spawned.append(list(args)))
    env._force_kill_process(proc)
    assert spawned == [["/usr/bin/systemctl", "--user", "--no-block", "kill", "--signal=SIGKILL",
                        "hermes-fg-4244-1.scope"]]

    monkeypatch.setattr(process_registry, "_checkpoint_path", lambda: tmp_path / "processes.json")
    monkeypatch.setattr(process_registry.ProcessRegistry, "_track_started", lambda self, *a, **k: None)
    monkeypatch.setattr(process_registry.ProcessRegistry, "_safe_host_start_time", lambda self, pid: 0.0)
    session = process_registry.ProcessRegistry().adopt_local(
        cast("subprocess.Popen", proc), command="build", cwd=str(tmp_path))
    assert session.systemd_unit == "hermes-fg-4244-1.scope"

    # A command that exited normally can leave a daemonized descendant holding its scope,
    # outside the gateway cgroup: the host-exit funnel must stop this process's scopes.
    from terminal_backends import lifecycle as terminal_tool_lifecycle
    monkeypatch.setattr(local_env, "_foreground_scope_issued", True)
    exit_stops: list = []
    monkeypatch.setattr(systemd_scope, "_stop_systemd_unit",
                        lambda unit, **kw: exit_stops.append((unit, kw)) or True)
    terminal_tool_lifecycle.cleanup_all_environments()
    assert len(exit_stops) == 1
    glob, kw = exit_stops[0]
    assert fnmatch.fnmatchcase(f"hermes-fg-{os.getpid()}-0123abcd.scope", glob)
    assert not fnmatch.fnmatchcase("hermes-fg-1-0123abcd.scope", glob)  # another gateway's
    assert kw == {"no_block": True}  # enqueued: shutdown never waits out the stop job


@pytest.fixture
def real_systemd_gateway(monkeypatch, tmp_path, request):
    """Inject gateway identity, but use real scope creation, execution and teardown.
    Indirect param ``{"init_session": True}`` keeps the real session snapshot."""
    monkeypatch.setattr(systemd_scope, "_SYSTEMD_SCOPE_AVAILABLE", None)
    monkeypatch.setattr(systemd_scope, "_SYSTEMD_SCOPE_PROBED_AT", 0.0)
    if not shutil.which("systemctl") or not systemd_scope._systemd_run_user_scope_available():
        pytest.skip("no reachable user systemd scope manager on this host")
    monkeypatch.setattr(systemd_scope, "_is_supervised_gateway_process", lambda: True)
    monkeypatch.setenv("INVOCATION_ID", "foreground-scope-e2e")
    monkeypatch.setattr(local_env, "_foreground_scope_issued", False)
    # Login snapshots are unrelated to cgroup isolation and may source arbitrary user rc files.
    if not getattr(request, "param", {}).get("init_session"):
        monkeypatch.setattr(local_env.LocalEnvironment, "init_session", lambda self: None)
    env = local_env.LocalEnvironment(cwd=str(tmp_path))
    env._prefer_nonlogin = True
    spawned = []
    run_bash = env._run_bash

    def record_spawn(*args, **kwargs):
        proc = run_bash(*args, **kwargs)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(env, "_run_bash", record_spawn)
    try:
        yield env, spawned
    finally:
        # Only after assertions: cleanup must not turn a production leak into a passing test.
        for proc in spawned:
            env._kill_process(proc)
            proc.wait(timeout=15)
            if proc.stdout:
                proc.stdout.close()
        env.cleanup()


def test_real_systemd_foreground_command_has_its_own_cgroup(real_systemd_gateway, tmp_path):
    env, spawned = real_systemd_gateway
    result = env.execute('cat /proc/self/cgroup; printf "cwd=%s\\n" "$PWD"; exit 7', timeout=15)

    assert result["returncode"] == 7, result
    assert f"cwd={tmp_path}" in result["output"], result
    unit = getattr(spawned[0], "_hermes_scope_unit", None)
    assert unit and unit.startswith(f"hermes-fg-{os.getpid()}-"), result
    cgroups = [line.split(":", 2)[2] for line in result["output"].splitlines()
               if line.count(":") >= 2 and line.split(":", 1)[0].isdigit()]
    assert any(path.endswith("/" + unit) for path in cgroups), result
    assert unit not in Path("/proc/self/cgroup").read_text(encoding="utf-8")


@pytest.mark.parametrize("real_systemd_gateway", [{"init_session": True}], indirect=True)
def test_real_systemd_scope_keeps_the_secret_handoff(real_systemd_gateway):
    """The secret hand-off pipes (#62336) pass through systemd-run into the scoped bash: an
    exported credential reaches the next command, and never the snapshot file."""
    env, spawned = real_systemd_gateway
    env.execute("export CAROL_CLIENT_SECRET='SYNTH-a b' KEEP_ME=ordinary", timeout=15)
    result = env.execute('echo "[$CAROL_CLIENT_SECRET][$KEEP_ME]"', timeout=15)

    assert result["output"].strip() == "[SYNTH-a b][ordinary]", result
    assert spawned and all(getattr(proc, "_hermes_scope_unit", None) for proc in spawned)
    snapshot = "".join(Path(path).read_text(encoding="utf-8-sig")
                       for path in glob.glob(env._snapshot_path[:-3] + "*.sh"))
    assert 'KEEP_ME="ordinary"' in snapshot
    assert "SYNTH" not in snapshot


@pytest.mark.live_system_guard_bypass  # stops only the hermes-fg-<this pid>-* scopes it created
def test_real_systemd_scope_of_the_live_update_outlives_its_gateway(real_systemd_gateway, monkeypatch):
    """`hermes update` run from a chat restarts the gateway whose terminal scope it runs in (#176746).
    Neither the gateway's own shutdown nor the ExecStopPost sweep after it may stop that scope; both
    still stop every other one."""
    env, _ = real_systemd_gateway

    def start():
        proc = env._run_bash("sleep 60")  # systemd-run joins its scope a moment after the spawn
        assert poll_until(lambda: proc._hermes_scope_unit in Path(f"/proc/{proc.pid}/cgroup").read_text("utf-8"), 15, 0.05)
        return proc

    update, unrelated = start(), start()
    monkeypatch.setattr(local_env.update_lock, "read_live_update",
                        lambda: update_lock.UpdateHolder(pid=update.pid, age_seconds=1.0))

    local_env.stop_foreground_scopes()
    unrelated.wait(timeout=20)
    unrelated = start()
    list_units = systemd_scope.list_systemd_user_scope_units
    monkeypatch.setattr(systemd_scope, "list_systemd_user_scope_units",  # this host's other scopes stay out of it
                        lambda _: list_units(f"hermes-fg-{os.getpid()}-*.scope"))
    monkeypatch.setattr(local_env, "_pid_exists", lambda pid: False)
    assert local_env.sweep_dead_foreground_scopes() >= 1
    unrelated.wait(timeout=20)
    assert update.poll() is None
