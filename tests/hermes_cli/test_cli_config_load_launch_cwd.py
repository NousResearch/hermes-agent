"""The local CLI runs in its launch directory even when started from a gateway agent's terminal."""

from __future__ import annotations

import os
import sys
import types

import pytest

from hermes_cli import cli_modal_mixin, commands_completion
from hermes_cli.cli_config_load import _mirror_config_to_env


def _mirror(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("_HERMES_GATEWAY", "1")  # inherited from the gateway that spawned the shell
    monkeypatch.setenv("TERMINAL_CWD", "/gateway/terminal/cwd")
    terminal = {"backend": "local", "cwd": "/configured/cwd"}
    _mirror_config_to_env({"terminal": dict(terminal)}, {"terminal": terminal}, True)
    return os.environ["TERMINAL_CWD"]


def test_inherited_gateway_marker_does_not_keep_the_gateway_cwd(monkeypatch, tmp_path):
    monkeypatch.delitem(sys.modules, "gateway.run", raising=False)
    assert _mirror(monkeypatch, tmp_path) == str(tmp_path)


def test_gateway_process_keeps_its_bridged_cwd(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "gateway.run", types.ModuleType("gateway.run"))
    assert _mirror(monkeypatch, tmp_path) == "/gateway/terminal/cwd"


@pytest.mark.parametrize("read_config_mid_chat", [
    pytest.param(lambda: cli_modal_mixin._approval_gate_on("destructive_slash_confirm"), id="confirm-new-undo-reload-mcp"),
    pytest.param(commands_completion._personalities_from_cli_config, id="personality-completion"),
])
def test_reading_config_mid_chat_keeps_the_session_folder(monkeypatch, tmp_path, read_config_mid_chat):
    """``hermes chat -w`` works in a worktree without a chdir. Confirming ``/new`` re-ran the launch-time
    config load, which moved the agent into the main checkout."""
    launch_dir, worktree = tmp_path / "repo", tmp_path / "repo" / ".worktrees" / "w"
    worktree.mkdir(parents=True)
    monkeypatch.chdir(launch_dir)
    monkeypatch.setenv("TERMINAL_CWD", str(worktree))
    monkeypatch.setattr(commands_completion, "_personalities_memo", None)
    monkeypatch.delitem(sys.modules, "gateway.run", raising=False)  # the CLI is not a gateway process
    assert read_config_mid_chat()
    assert os.environ["TERMINAL_CWD"] == str(worktree)


def test_docker_mount_cwd_ignores_inherited_terminal_cwd_and_mounts_launch_dir(monkeypatch, tmp_path):
    """#175103: a nested `hermes chat` under docker + docker_mount_cwd_to_workspace inherits
    TERMINAL_CWD from its parent Hermes session's terminal. It must mount the launch dir B,
    not the inherited host project A."""
    import json
    from gateway.session_policy import build_policy
    from hermes_cli.gateway_session_store import _launch_cwd

    dir_a, dir_b = tmp_path / "A", tmp_path / "B"
    dir_a.mkdir()
    dir_b.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(
        "terminal:\n  backend: docker\n  docker_image: debian:stable-slim\n  docker_mount_cwd_to_workspace: true\n",
        encoding="utf-8",
    )

    monkeypatch.chdir(dir_b)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("TERMINAL_CWD", str(dir_a))
    monkeypatch.delitem(sys.modules, "gateway.run", raising=False)

    user_terminal = {
        "backend": "docker",
        "docker_image": "debian:stable-slim",
        "docker_mount_cwd_to_workspace": True,
    }
    merged_terminal = {**user_terminal, "cwd": "."}
    _mirror_config_to_env({"terminal": merged_terminal}, {"terminal": user_terminal}, True)

    assert "TERMINAL_CWD" not in os.environ
    assert "cwd" not in merged_terminal
    launch_cwd = _launch_cwd()
    assert launch_cwd == os.path.realpath(str(dir_b))

    policy = build_policy({"source": "cli", "cwd": launch_cwd, "model": "fixture"}, {})
    assert policy.cwd == os.path.realpath(str(dir_b))
    assert json.loads(policy.terminal_json)["TERMINAL_CWD"] == os.path.realpath(str(dir_b))


def test_docker_mount_cwd_drops_non_host_inherited_terminal_cwd(monkeypatch, tmp_path):
    """Under docker + docker_mount_cwd_to_workspace, even a non-host inherited TERMINAL_CWD
    (e.g. /workspace leaked from an outer container) must not block mounting the launch dir."""
    from hermes_cli.gateway_session_store import _launch_cwd
    from tools.terminal_tool import _resolve_config_cwd

    dir_b = tmp_path / "B"
    dir_b.mkdir()
    monkeypatch.chdir(dir_b)
    monkeypatch.setenv("TERMINAL_CWD", "/workspace")
    monkeypatch.delitem(sys.modules, "gateway.run", raising=False)

    user_terminal = {"backend": "docker", "docker_mount_cwd_to_workspace": True}
    _mirror_config_to_env({"terminal": {**user_terminal, "cwd": "."}}, {"terminal": user_terminal}, True)

    assert "TERMINAL_CWD" not in os.environ
    assert _launch_cwd() == os.path.realpath(str(dir_b))
    cwd, host_cwd = _resolve_config_cwd("docker", True)
    assert cwd == "/workspace"
    assert os.path.realpath(host_cwd) == os.path.realpath(str(dir_b))


def test_docker_mount_cwd_honors_in_dir_and_explicit_config_cwd(monkeypatch, tmp_path):
    """Explicit `--in DIR` and explicit `terminal.cwd` in config.yaml both beat inherited TERMINAL_CWD."""
    from argparse import Namespace
    from hermes_cli.gateway_session_store import _launch_cwd
    from hermes_cli.main_resume_args import apply_in_dir

    dir_a, dir_b, dir_c, dir_cfg = (tmp_path / name for name in ("A", "B", "C", "cfg"))
    for d in (dir_a, dir_b, dir_c, dir_cfg):
        d.mkdir()
    monkeypatch.delitem(sys.modules, "gateway.run", raising=False)

    # 1. Explicit --in C with no terminal.cwd in config and inherited TERMINAL_CWD=A -> C.
    monkeypatch.chdir(dir_b)
    monkeypatch.setenv("TERMINAL_CWD", str(dir_a))
    apply_in_dir(Namespace(in_dir=str(dir_c), no_restore_cwd=False))
    user_no_cwd = {"backend": "docker", "docker_mount_cwd_to_workspace": True}
    _mirror_config_to_env({"terminal": {**user_no_cwd, "cwd": "."}}, {"terminal": user_no_cwd}, True)
    assert _launch_cwd() == os.path.realpath(str(dir_c))

    # 2. Explicit terminal.cwd in config.yaml -> preserved over inherited TERMINAL_CWD=A.
    monkeypatch.chdir(dir_b)
    monkeypatch.setenv("TERMINAL_CWD", str(dir_a))
    user_with_cwd = {"backend": "docker", "docker_mount_cwd_to_workspace": True, "cwd": str(dir_cfg)}
    _mirror_config_to_env({"terminal": dict(user_with_cwd)}, {"terminal": user_with_cwd}, True)
    assert os.environ["TERMINAL_CWD"] == str(dir_cfg)
    assert _launch_cwd() == os.path.realpath(str(dir_cfg))


@pytest.mark.parametrize("user_terminal", [
    pytest.param({"backend": "ssh"}, id="ssh"),
    pytest.param({"backend": "docker", "docker_mount_cwd_to_workspace": False}, id="docker-no-mount"),
])
def test_non_mounting_backends_drop_inherited_host_dir_but_keep_sandbox_paths(monkeypatch, tmp_path, user_terminal):
    """ssh and unmounted docker drop an inherited host dir (so _launch_cwd uses the launch dir B)
    while keeping non-host remote/container TERMINAL_CWD paths and explicit config terminal.cwd."""
    from hermes_cli.gateway_session_store import _launch_cwd

    dir_a, dir_b = tmp_path / "A", tmp_path / "B"
    dir_a.mkdir()
    dir_b.mkdir()
    monkeypatch.chdir(dir_b)
    monkeypatch.delitem(sys.modules, "gateway.run", raising=False)

    # Inherited host directory A -> dropped, _launch_cwd() resolves to B.
    monkeypatch.setenv("TERMINAL_CWD", str(dir_a))
    _mirror_config_to_env({"terminal": {**user_terminal, "cwd": "."}}, {"terminal": user_terminal}, True)
    assert "TERMINAL_CWD" not in os.environ
    assert _launch_cwd() == os.path.realpath(str(dir_b))

    # Inherited non-host remote/sandbox path -> preserved in TERMINAL_CWD; _launch_cwd() still uses B.
    monkeypatch.setenv("TERMINAL_CWD", "/project/in-sandbox")
    _mirror_config_to_env({"terminal": {**user_terminal, "cwd": "."}}, {"terminal": user_terminal}, True)
    assert os.environ["TERMINAL_CWD"] == "/project/in-sandbox"
    assert _launch_cwd() == os.path.realpath(str(dir_b))

    # Explicit config terminal.cwd -> preserved.
    monkeypatch.setenv("TERMINAL_CWD", str(dir_a))
    with_cfg_cwd = {**user_terminal, "cwd": "/remote/configured"}
    _mirror_config_to_env({"terminal": dict(with_cfg_cwd)}, {"terminal": with_cfg_cwd}, True)
    assert os.environ["TERMINAL_CWD"] == "/remote/configured"
    assert _launch_cwd() == os.path.realpath(str(dir_b))


def test_gateway_process_keeps_docker_inherited_terminal_cwd(monkeypatch, tmp_path):
    """Inside a gateway process, _mirror_config_to_env must still never touch TERMINAL_CWD."""
    dir_a, dir_b = tmp_path / "A", tmp_path / "B"
    dir_a.mkdir()
    dir_b.mkdir()
    monkeypatch.chdir(dir_b)
    monkeypatch.setenv("TERMINAL_CWD", str(dir_a))
    monkeypatch.setitem(sys.modules, "gateway.run", types.ModuleType("gateway.run"))

    user_terminal = {"backend": "docker", "docker_mount_cwd_to_workspace": True}
    _mirror_config_to_env({"terminal": {**user_terminal, "cwd": "."}}, {"terminal": user_terminal}, True)
    assert os.environ["TERMINAL_CWD"] == str(dir_a)
