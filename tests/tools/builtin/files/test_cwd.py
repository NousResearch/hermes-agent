"""Behavior contracts for live cwd tracking, path resolution, container mounts, and non-host backends."""

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from terminal_backends.local import LocalEnvironment
from terminal_backends.workspace_paths import (
    _path_resolution_warning,
    _resolve_base_dir,
    _resolve_path_for_task,
)
from tools.builtin.files.operations import ExecuteResult, ShellFileOperations
from tools.builtin.files.tool import clear_file_ops_cache, patch_tool, read_file_tool, write_file_tool
from tools.terminal_tool import clear_session_cwd, record_session_cwd


class _StubBackend:
    """Thin external-backend boundary fake (non-host / container / dead)."""

    def __init__(self, *, cwd: str | None = "/workspace", env_type="docker", is_local=False,
                 uses_host_filesystem=False, responder=None, host_cwd=None, host_cwd_mount=None):
        if cwd is not None:
            self.cwd = cwd
        self.env_type = env_type
        self.is_local = is_local
        self.uses_host_filesystem = uses_host_filesystem
        if host_cwd is not None:
            self.host_cwd = host_cwd
        if host_cwd_mount is not None:
            self.host_cwd_mount = host_cwd_mount
        self._responder = responder or (lambda cmd, cwd=None, **kw: {"output": "", "returncode": 0})
        self.calls: list[tuple[str, str | None]] = []

    def execute(self, command, cwd=None, **kwargs):
        self.calls.append((command, cwd))
        return self._responder(command, cwd=cwd, **kwargs)


def test_shell_follows_live_env_cwd_and_falls_back_when_absent(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "f.txt").write_text("in-a\n")
    (b / "f.txt").write_text("in-b\n")

    env = LocalEnvironment(cwd=str(a))
    ops = ShellFileOperations(env)
    assert "in-a" in ops.read_file("f.txt").content

    env.cwd = str(b)
    assert "in-b" in ops.read_file("f.txt").content

    # Backend without a cwd attribute falls back to init-time cwd.
    no_cwd = _StubBackend(cwd=None, responder=lambda cmd, cwd=None, **kw: {"output": f"cwd={cwd}", "returncode": 0})
    ops2 = ShellFileOperations(no_cwd, cwd="/fallback")
    r = ops2.shell.run("pwd")
    assert r.stdout == "cwd=/fallback"


def test_wrapper_cd_126_and_dead_environment_reporting():
    # Container backend gets container hint; local/ssh does not.
    docker_env = _StubBackend(
        cwd="/missing", env_type="docker",
        responder=lambda cmd, cwd=None, **kw: {"output": "bash: line 1: cd: /missing: No such file or directory\n", "returncode": 126},
    )
    docker_ops = ShellFileOperations(docker_env)
    r_doc = docker_ops.read_file("a.txt")
    assert r_doc.error and "/missing" in r_doc.error and "/workspace" in r_doc.error
    r_search = docker_ops.search("x", path=".")
    assert r_search.error and "/missing" in r_search.error

    ssh_env = _StubBackend(
        cwd="/missing", env_type="ssh",
        responder=lambda cmd, cwd=None, **kw: {"output": "bash: line 1: cd: /missing: No such file or directory\n", "returncode": 126},
    )
    r_ssh = ShellFileOperations(ssh_env).read_file("a.txt")
    assert r_ssh.error and "/missing" in r_ssh.error and "/workspace" not in r_ssh.error

    # Dead environment (probe returns neither exists nor not_found) reports unavailable, not missing.
    dead_env = _StubBackend(responder=lambda cmd, cwd=None, **kw: {"output": "docker daemon unreachable", "returncode": 1})
    r_dead = ShellFileOperations(dead_env).search("foo", path="/workspace")
    assert r_dead.error and "unavailable" in r_dead.error.lower()

    healthy_missing = _StubBackend(responder=lambda cmd, cwd=None, **kw: {"output": "not_found\n", "returncode": 0})
    r_miss = ShellFileOperations(healthy_missing).search("foo", path="/workspace/nope")
    assert r_miss.error and "not found" in r_miss.error.lower()


def test_tilde_expansion_safe_and_injection_blocked(tmp_path):
    env = LocalEnvironment(cwd=str(tmp_path))
    ops = ShellFileOperations(env)

    # Plain tilde expands to backend $HOME.
    home = ops.shell.expand_path("~")
    assert home and os.path.isabs(home)
    assert ops.shell.expand_path("~/sub/file.txt") == home + "/sub/file.txt"

    # Command injection after ~ must never execute.
    marker = tmp_path / "pwned"
    malicious = f"~; touch {marker}"
    assert ops.shell.expand_path(malicious) == malicious
    assert not marker.exists()

    # Mounted host path translation rewrites host_cwd prefix to container_mount.
    mounted = _StubBackend(host_cwd="/Users/alice/proj", host_cwd_mount="/workspace")
    assert ShellFileOperations(mounted).shell.expand_path("/Users/alice/proj/src/a.py") == "/workspace/src/a.py"


def test_workspace_path_resolution_session_cwd_and_warnings(tmp_path, monkeypatch):
    sub = tmp_path / "ws"
    other = tmp_path / "other"
    sub.mkdir()
    other.mkdir()
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(sub))

    # Relative path resolves against TERMINAL_CWD, not process cwd.
    assert Path(_resolve_path_for_task("a.py", "s-a")) == (sub / "a.py").resolve()

    # Recorded session cwd wins over TERMINAL_CWD and stays isolated per task.
    record_session_cwd("s-a", str(other))
    try:
        assert Path(_resolve_path_for_task("a.py", "s-a")) == (other / "a.py").resolve()
        assert Path(_resolve_path_for_task("a.py", "s-b")) == (sub / "a.py").resolve()
    finally:
        clear_session_cwd("s-a")

    # Relative TERMINAL_CWD="." anchors to absolute path; unset falls back to absolute process cwd.
    monkeypatch.setenv("TERMINAL_CWD", ".")
    assert os.path.isabs(_resolve_base_dir("s-rel"))
    monkeypatch.delenv("TERMINAL_CWD", raising=False)
    assert os.path.isabs(_resolve_base_dir("s-unset"))

    # Divergence warning fires when relative traversal escapes workspace.
    monkeypatch.setenv("TERMINAL_CWD", str(sub))
    warn = _path_resolution_warning("../outside.txt", tmp_path / "outside.txt", "s-warn")
    assert warn is not None


def test_container_paths_use_posix_and_never_follow_host_symlinks(tmp_path, monkeypatch):
    from terminal_backends.workspace_paths import _path_resolution_warning

    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_CWD", "/workspace/app")

    # Host symlink at /workspace-like path is never dereferenced for container backend.
    assert str(_resolve_path_for_task("/workspace/app/../lib/x.py", "tdoc")) == "/workspace/lib/x.py"
    assert str(_resolve_path_for_task("sub/file.py", "tdoc")) == "/workspace/app/sub/file.py"

    # An absolute POSIX path outside the workspace is still absolute on Windows.
    outside = _resolve_path_for_task("/outside/file.py", "tdoc")
    assert _path_resolution_warning("/outside/file.py", outside, "tdoc") is None


@pytest.mark.parametrize("backend", ["docker", "ssh", "local"])
@pytest.mark.parametrize("via_edit_warnings", [False, True])
@pytest.mark.parametrize("case", ["inside", "escaped", "absolute"])
def test_workspace_warnings_preserve_path_namespace(tmp_path, monkeypatch, backend, via_edit_warnings, case):
    from pathlib import PurePosixPath

    from tools.builtin.files import tool as file_tools

    root = tmp_path / "workspace" / "app" if backend == "local" else PurePosixPath("/workspace/app")
    outside = tmp_path / "outside" / "file.py" if backend == "local" else PurePosixPath("/outside/file.py")
    monkeypatch.setenv("TERMINAL_ENV", backend)
    monkeypatch.setenv("TERMINAL_CWD", str(root))
    path, expected, warns = {
        "inside": ("sub/file.py", root / "sub" / "file.py", False),
        "escaped": ("../file.py", root.parent / "file.py", True),
        "absolute": (str(outside), outside, False),
    }[case]
    resolved = _resolve_path_for_task(path, "tdoc-warning")
    assert resolved == expected
    assert type(resolved) is type(root)

    if via_edit_warnings:
        # Exercise the shared write/patch caller without unrelated stale-read warnings.
        monkeypatch.setattr(file_tools.file_state, "guard_disabled", lambda: True)
        warnings = file_tools._edit_warnings([path], {path: str(resolved)}, "tdoc-warning")
        assert bool(warnings) is warns
    else:
        warning = _path_resolution_warning(path, resolved, "tdoc-warning")
        assert (warning is not None) is warns


@pytest.mark.platforms("posix")
def test_v4a_delete_and_move_act_on_symlink_entry_not_target(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))

    real_file = tmp_path / "real.txt"
    real_file.write_text("keep me\n", encoding="utf-8")
    link = tmp_path / "link.txt"
    link.symlink_to(real_file)

    delete_patch = f"*** Begin Patch\n*** Delete File: {link}\n*** End Patch"
    res = json.loads(patch_tool(patch=delete_patch, task_id="tsym"))
    assert not res.get("error"), res
    assert not link.exists() and not link.is_symlink()
    assert real_file.exists() and real_file.read_text() == "keep me\n"

    # Move symlink renames the symlink itself without deleting target.
    link2 = tmp_path / "link2.txt"
    moved = tmp_path / "moved.txt"
    link2.symlink_to("real.txt")
    move_patch = "*** Begin Patch\n*** Move File: link2.txt -> moved.txt\n*** End Patch\n"
    res2 = json.loads(patch_tool(mode="patch", patch=move_patch, task_id="tsym"))
    assert res2.get("success") is True, res2
    assert os.path.lexists(moved) and os.readlink(moved) == "real.txt" and not os.path.lexists(link2)
    assert real_file.read_text() == "keep me\n"


@pytest.mark.platforms("linux")
def test_patch_returns_success_only_when_file_actually_written(tmp_path):
    target = tmp_path / "ro.txt"
    target.write_text("old\n", encoding="utf-8")
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))

    # Simulate a write that reports rc=0 without mutating the file.
    with patch.object(ops, "_atomic_write", return_value=ExecuteResult(stdout="", exit_code=0)):
        res = ops.patch_replace(str(target), "old", "new")
        assert res.success is False and res.error


def test_container_config_forwarding_and_plugin_container_cwd_guard(tmp_path, monkeypatch):
    from tools import terminal_tool
    from tools.builtin.files import tool as file_tools

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("TERMINAL_ENV", raising=False)
    monkeypatch.delenv("TERMINAL_CWD", raising=False)
    captured: dict = {}

    def fake_create(**kwargs):
        captured.clear()
        captured.update(kwargs)
        return _StubBackend(cwd=kwargs.get("cwd", "/workspace"), env_type=kwargs.get("env_type", "docker"))

    def write_cfg(cfg: dict):
        (home / "config.yaml").write_text(json.dumps({"terminal": cfg}), encoding="utf-8")

    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_CWD", "/workspace")
    monkeypatch.setenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", "true")
    write_cfg({
        "backend": "docker", "docker_image": "python:3.12", "cwd": "/workspace",
        "docker_mount_cwd_to_workspace": True, "timeout": 30,
    })
    with patch("terminal_backends.backends._create_environment", side_effect=fake_create), \
         patch.object(terminal_tool, "_active_environments", {}), \
         patch.object(terminal_tool, "_start_cleanup_thread"):
        clear_file_ops_cache("t-cfg")
        file_tools._get_file_ops(task_id="t-cfg")
        assert captured.get("container_config", {}).get("docker_mount_cwd_to_workspace") is True

        # CWD-only task override keeps its cwd even when env_type matches default.
        monkeypatch.setenv("TERMINAL_ENV", "local")
        monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
        write_cfg({"backend": "local", "cwd": str(tmp_path), "timeout": 30})
        terminal_tool.register_task_env_overrides("t-ovr", {"cwd": "/workspace/session"})
        try:
            clear_file_ops_cache("t-ovr")
            file_tools._get_file_ops(task_id="t-ovr")
            assert captured.get("cwd") == "/workspace/session"
        finally:
            terminal_tool.clear_task_env_overrides("t-ovr")
            clear_file_ops_cache("t-ovr")

    # Plugin container backend drops host-shaped task-override cwds; non-container keeps them.
    host_dir = "/Users/me/workspace"
    monkeypatch.setenv("TERMINAL_ENV", "custom-box")
    monkeypatch.setenv("TERMINAL_CWD", "/workspace")
    for is_container in (True, False):
        write_cfg({"backend": "custom-box", "cwd": "/workspace", "timeout": 30})
        tid = f"t-plug-{is_container}"
        terminal_tool.register_task_env_overrides(tid, {"cwd": host_dir})
        try:
            with patch("terminal_backends.config._plugin_env_flag",
                       side_effect=lambda _et, attr, default=False, c=is_container: c if attr == "is_container" else default), \
                 patch("terminal_backends.backends._create_environment", side_effect=fake_create), \
                 patch.object(terminal_tool, "_active_environments", {}), \
                 patch.object(terminal_tool, "_start_cleanup_thread"):
                clear_file_ops_cache(tid)
                file_tools._get_file_ops(task_id=tid)
                assert captured.get("cwd") == ("/workspace" if is_container else host_dir)
                clear_file_ops_cache(tid)
        finally:
            terminal_tool.clear_task_env_overrides(tid)


@pytest.mark.platforms("windows")
def test_windows_msys_normalization_and_container_skip(monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", "C:/Users/alice/proj")
    resolved = str(_resolve_path_for_task("/c/Users/alice/proj/a.py", "tw-local"))
    assert resolved.lower().startswith("c:")

    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_CWD", "/workspace")
    assert str(_resolve_path_for_task("/c/workspace/a.py", "tw-docker")) == "/c/workspace/a.py"
