"""Opt-in local foreground memory limits on top of native scope ownership."""
import json
import os
import shlex
import sys
from unittest.mock import MagicMock

import pytest

from gateway import systemd_scope
from hermes_cli.config_defaults import DEFAULT_CONFIG
from terminal_backends import local


@pytest.fixture
def scoped(monkeypatch):
    monkeypatch.setattr(systemd_scope, "_IS_LINUX", True)
    monkeypatch.setattr(local, "_IS_WINDOWS", False)
    monkeypatch.setattr(systemd_scope, "_systemd_run_user_scope_available", lambda: True)
    monkeypatch.setattr(systemd_scope, "systemd_user_bus_env", lambda env: {**env, "DBUS_SESSION_BUS_ADDRESS": "unix:path=/bus"})
    monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/systemd-run")
    monkeypatch.setattr(systemd_scope, "_worker_memory_max_bytes", lambda: 512 * 1024 * 1024)
    monkeypatch.delenv("INVOCATION_ID", raising=False)


def test_defaults_and_opt_out(monkeypatch):
    assert DEFAULT_CONFIG["terminal"]["local_memory_max_mb"] == ""
    monkeypatch.delenv("INVOCATION_ID", raising=False)
    monkeypatch.setattr(systemd_scope, "_systemd_run_user_scope_available", lambda: pytest.fail("unexpected probe"))
    for raw in ("", "0", "-1", "invalid"):
        monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_MAX_MB", raw)
        assert local._foreground_scope_argv(["true"], {}) == (["true"], None, {})


@pytest.mark.parametrize("limit,swap,expected,expected_swap", [
    ("128", "", 128, None), ("8192", "0", 512, 0), ("1", "32", 1, 32),
    ("128", "-1", 128, None), ("128", "bad", 128, None),
])
def test_explicit_scope_limits(scoped, monkeypatch, limit, swap, expected, expected_swap):
    monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_MAX_MB", limit)
    monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_SWAP_MAX_MB", swap)
    args, unit, env = local._foreground_scope_argv(["/bin/true"], {})
    assert unit is not None and unit.startswith("hermes-fg-")
    assert f"MemoryMax={expected * 1024 * 1024}" in args
    assert [x for x in args if x.startswith("MemorySwapMax=")] == (
        [] if expected_swap is None else [f"MemorySwapMax={expected_swap * 1024 * 1024}"])
    assert env["DBUS_SESSION_BUS_ADDRESS"] == "unix:path=/bus"
    assert args[-1] == "/bin/true"


def test_background_scope_policy_unchanged(scoped, monkeypatch):
    monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_MAX_MB", "128")
    monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_SWAP_MAX_MB", "0")
    args = systemd_scope._build_systemd_scope_argv(["true"], "test")
    assert "MemoryMax=536870912" in args
    assert not any(x.startswith("MemorySwapMax=") for x in args)


def test_unavailable_or_non_linux_falls_back(scoped, monkeypatch):
    monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_MAX_MB", "128")
    monkeypatch.setattr(systemd_scope, "_systemd_run_user_scope_available", lambda: False)
    assert local._foreground_scope_argv(["true"], {}) == (["true"], None, {})
    monkeypatch.setattr(systemd_scope, "_IS_LINUX", False)
    assert local._foreground_scope_argv(["true"], {}) == (["true"], None, {})


def test_spawn_error_retries_only_before_child_started(monkeypatch, tmp_path):
    monkeypatch.setattr(local.LocalEnvironment, "init_session", lambda self: None)
    env = local.LocalEnvironment(cwd=str(tmp_path))
    monkeypatch.setattr(local, "_foreground_scope_argv", lambda args, env: (["systemd-run", *args], "unit.scope", {**env, "GUARD_BUS": "yes"}))
    calls = []
    proc = MagicMock(pid=4321)
    def fake(argv, **kwargs):
        calls.append((argv, kwargs))
        if len(calls) == 1:
            raise OSError("missing wrapper")
        return proc
    monkeypatch.setattr(local.subprocess, "Popen", fake)
    monkeypatch.setattr(local, "own_process_groups", lambda _: None)
    assert env._run_bash("true") is proc
    assert len(calls) == 2 and calls[0][0][0] == "systemd-run"
    assert calls[1][0][0] != "systemd-run" and "GUARD_BUS" not in calls[1][1]["env"]
    assert "_hermes_scope_unit" not in proc.__dict__


def test_returned_wrapper_is_never_replayed(monkeypatch, tmp_path):
    monkeypatch.setattr(local.LocalEnvironment, "init_session", lambda self: None)
    env = local.LocalEnvironment(cwd=str(tmp_path))
    monkeypatch.setattr(local, "_foreground_scope_argv", lambda args, env: (["systemd-run", *args], "unit.scope", env))
    proc = MagicMock(pid=4321, returncode=1)
    popen = MagicMock(return_value=proc)
    monkeypatch.setattr(local.subprocess, "Popen", popen)
    monkeypatch.setattr(local, "own_process_groups", lambda _: None)
    assert env._run_bash("false") is proc
    popen.assert_called_once()


@pytest.mark.platforms("linux")
def test_real_memory_scope_and_direct_negative_control(monkeypatch, tmp_path):
    if not systemd_scope._systemd_run_user_scope_available():
        pytest.skip("systemd user scope unavailable")
    monkeypatch.delenv("INVOCATION_ID", raising=False)
    monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_SWAP_MAX_MB", "0")
    monkeypatch.setattr(local.LocalEnvironment, "init_session", lambda self: None)
    env = local.LocalEnvironment(cwd=str(tmp_path))
    probe = "import json,pathlib; c=pathlib.Path('/proc/self/cgroup').read_text().strip().partition('0::')[2]; p=pathlib.Path('/sys/fs/cgroup')/c.lstrip('/'); print(json.dumps([c,(p/'memory.max').read_text().strip(),(p/'memory.swap.max').read_text().strip()]))"
    for limit in ("", "128", "8192"):
        monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_MAX_MB", limit)
        proc = env._run_bash(f"{shlex.quote(sys.executable)} -c {shlex.quote(probe)}")
        out, _ = proc.communicate(timeout=20)
        assert proc.returncode == 0, out
        cgroup, memory, swap = json.loads(out.strip())
        unit = getattr(proc, "_hermes_scope_unit", None)
        assert bool(unit) == bool(limit)
        if limit:
            assert unit is not None
            assert cgroup.endswith("/" + unit)
            expected = min(int(limit) * 1024 * 1024, systemd_scope._worker_memory_max_bytes())
            assert 0 <= expected - int(memory) < os.sysconf("SC_PAGE_SIZE")
            assert swap == "0"
    command = f"{shlex.quote(sys.executable)} -c " + shlex.quote("x=bytearray(192*1024*1024); print('allocated')")
    monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_MAX_MB", "128")
    proc = env._run_bash(command)
    out, _ = proc.communicate(timeout=20)
    assert proc.returncode != 0 and "allocated" not in out
    monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_MAX_MB", "")
    proc = env._run_bash(command)
    out, _ = proc.communicate(timeout=20)
    assert proc.returncode == 0 and "allocated" in out
