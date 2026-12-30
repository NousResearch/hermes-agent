"""``alias rm='rm -i'`` (stock in RHEL-family root accounts) must not reach agent commands: the
question has no one to answer it. Every other alias still does. Real shells, real login files."""

import json
import shutil

import pytest

from terminal_backends.lifecycle import cleanup_vm
from terminal_backends.local import LocalEnvironment
from terminal_backends.process_registry import process_registry
from tools.terminal_tool import _resolve_container_task_id, terminal_tool

DROPPED = {"rm": "command rm -iv", "cp": "/bin/cp -i", "mv": "mv -i"}
KEPT = {"ln": "ln -i --backup", "grep": "grep --color=auto", "hermes_ll": "ls -l"}
# Not a bare ``exit``: that skips the wrapper's env re-save, after which later commands lost the repair.
COMMAND = "echo status=$?; rm gone\ncp src dst; mv src2 dst2; alias\n(exit 37)"

pytestmark = pytest.mark.platforms("linux", "macos")


@pytest.fixture(autouse=True)
def login_files(monkeypatch, tmp_path):
    """Every new shell, not only the login one, brings the aliases back, sets ``-e`` and leaves ``$?`` at 1."""
    home = tmp_path / "home"
    home.mkdir()
    lines = "".join(f"alias {name}='{value}'\n" for name, value in (DROPPED | KEPT).items())
    for rc in (".bashrc", ".bash_profile", ".zshrc"):
        expand = "" if rc == ".zshrc" else "shopt -s expand_aliases\n"
        (home / rc).write_text(f"{expand}{lines}set -e\n[ -f /nonexistent ] && :\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("ZDOTDIR", str(home))
    monkeypatch.setenv("BASH_ENV", str(home / ".bashrc"))
    monkeypatch.setenv("SHELL", "/bin/bash")
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))


def _check(tmp_path, run, status):
    for name, text in (("gone", ""), ("src", "new"), ("dst", "old"), ("src2", "new"), ("dst2", "old")):
        (tmp_path / name).write_text(text, encoding="utf-8")
    result = run()
    output = result["output"]
    assert not (tmp_path / "gone").exists(), output
    assert (tmp_path / "dst").read_text(encoding="utf-8") == "new", output
    assert (tmp_path / "dst2").read_text(encoding="utf-8") == "new", output
    assert result["exit_code"] == 37 and f"status={status}" in output, output
    for name, value in KEPT.items():
        assert f"{name}='{value}'" in output


def test_every_foreground_command_runs_without_confirmation_aliases(tmp_path):
    task_id = tmp_path.name
    try:
        for _ in range(3):
            _check(tmp_path, lambda: json.loads(terminal_tool(COMMAND, task_id=task_id)), 0)
    finally:
        cleanup_vm(_resolve_container_task_id(task_id))


@pytest.mark.parametrize("pty", [False, True])
@pytest.mark.parametrize("shell", ["bash", "zsh"])
def test_background_jobs_run_without_confirmation_aliases(monkeypatch, tmp_path, shell, pty):
    if not (path := shutil.which(shell)):
        pytest.skip(f"{shell} is not installed")
    if shell == "bash":
        # A host's /etc/profile can reset HOME (Blacksmith runners do), so ``bash -l`` reads another home's
        # files. Same bash, same ``-c`` text, startup file pinned; zsh is already pinned by ZDOTDIR.
        wrapper = tmp_path / "bin" / "bash"
        wrapper.parent.mkdir()
        wrapper.write_text(f'#!/bin/sh\n[ "$1" = -lic ] && exec {path} --rcfile "$BASH_ENV" -ic "$2"\n', encoding="utf-8")
        wrapper.chmod(0o755)
        path = str(wrapper)
    monkeypatch.setenv("SHELL", path)
    task_id = tmp_path.name

    def run():
        started = json.loads(terminal_tool(COMMAND, task_id=task_id, background=True, pty=pty))
        return process_registry.wait(started["session_id"], timeout=30)

    try:
        _check(tmp_path, run, 0)
    finally:
        cleanup_vm(_resolve_container_task_id(task_id))


def test_sandbox_background_jobs_run_without_confirmation_aliases(tmp_path):
    """``spawn_via_env`` (docker, ssh) starts its own login shell inside the backend; the command
    still sees the ``$?`` that shell's profile left."""
    env = LocalEnvironment(cwd=str(tmp_path))
    try:
        _check(tmp_path, lambda: process_registry.wait(
            process_registry.spawn_via_env(env, COMMAND, cwd=str(tmp_path)).id, timeout=30), 1)
    finally:
        env.cleanup()
