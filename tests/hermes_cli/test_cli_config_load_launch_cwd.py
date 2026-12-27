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
