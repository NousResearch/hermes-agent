"""t_36e26036: worker-visible ``kanban_complete`` hang on worktree tasks.

``hermes_cli.worktree_ops._git`` and ``hermes_cli.kanban_db._git_out`` used to call
``subprocess.run`` with no ``stdin=``/``env=`` default. Inside a managed kanban worker, stdin
is the synchronous frame pipe, so an unwritten/never-closed stdin can make an internal git call
wait instead of failing fast (``GIT_TERMINAL_PROMPT``-style prompt paths read it); on Windows,
``subprocess.run(timeout=)``'s post-timeout cleanup also only kills the ``git.exe`` launcher
shim, not the real ucrt64 binary, so the nominal timeout silently never bound the call at all
(the gate hit the tool executor's 420s hard-kill instead, with git.exe left orphaned).

Both call sites now default stdin to DEVNULL and env to ``noninteractive_git_env()`` (callers
may still override either), and a timeout tree-kills the whole process tree before re-raising
-- real behavior exercised here, not log-line assertions.
"""
from __future__ import annotations

import subprocess
import sys
import time

import pytest


def wait_until(condition, *, timeout: float = 10.0, interval: float = 0.01, what: str = "condition"):
    """Poll *condition* until truthy or *timeout* elapses (fails with a message naming *what*)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(interval)
    raise AssertionError(f"timed out waiting for: {what}")


def test_worktree_git_defaults_stdin_devnull_and_noninteractive_env(monkeypatch, tmp_path):
    """``_git`` must default ``stdin=DEVNULL`` and ``env=noninteractive_git_env()`` when the
    caller passes neither -- the exact gap that let a managed worker's frame pipe (or a stray
    credential prompt) hang an internal git call."""
    from hermes_cli import worktree_ops as wo

    captured = {}
    real_popen = subprocess.Popen

    def fake_popen(cmd, *args, **kwargs):
        captured.update(kwargs)
        return real_popen([sys.executable, "-c", "pass"], stdin=subprocess.DEVNULL)

    monkeypatch.setattr(wo.subprocess, "Popen", fake_popen)
    result = wo._git(["status"], str(tmp_path), timeout=5)
    result.returncode  # the fake child exits 0; just prove the call completed

    assert captured["stdin"] is subprocess.DEVNULL
    env = captured["env"]
    assert env["GIT_TERMINAL_PROMPT"] == "0"  # noninteractive_git_env() marker


def test_worktree_git_respects_caller_supplied_stdin_and_env(monkeypatch, tmp_path):
    """A caller that explicitly passes ``stdin``/``env`` (several call sites in this file do)
    must keep its own values -- the defaulting is ``setdefault``, not an override."""
    from hermes_cli import worktree_ops as wo

    captured = {}
    sentinel_env = {"MY_OWN_ENV": "1"}
    real_popen = subprocess.Popen

    def fake_popen(cmd, *args, **kwargs):
        captured.update(kwargs)
        return real_popen([sys.executable, "-c", "pass"], stdin=subprocess.DEVNULL)

    monkeypatch.setattr(wo.subprocess, "Popen", fake_popen)
    wo._git(["status"], str(tmp_path), timeout=5, stdin=subprocess.PIPE, env=sentinel_env)

    assert captured["stdin"] == subprocess.PIPE
    assert captured["env"] is sentinel_env


def test_worktree_git_input_kwarg_still_forwarded(monkeypatch, tmp_path):
    """``_git([...], input=text)`` (used for ``patch-id --stable``) must still write *input* to
    the child's stdin and get it back -- the Popen rewrite must not silently drop it."""
    from hermes_cli import worktree_ops as wo

    real_popen = subprocess.Popen

    def fake_popen(cmd, *args, **kwargs):
        # Stand-in for "git": a cat-like echo of stdin to stdout.
        return real_popen([sys.executable, "-c", "import sys; sys.stdout.write(sys.stdin.read())"],
                           *args, **kwargs)

    monkeypatch.setattr(wo.subprocess, "Popen", fake_popen)
    result = wo._git(["patch-id"], str(tmp_path), timeout=5, input="hello-patch-id\n")
    assert result.returncode == 0
    assert result.stdout == "hello-patch-id\n"


def test_worktree_git_check_true_raises_on_nonzero(monkeypatch, tmp_path):
    """``check=True`` (passed by some call sites) must still raise ``CalledProcessError`` --
    the Popen rewrite re-implements ``subprocess.run``'s ``check`` behavior by hand."""
    from hermes_cli import worktree_ops as wo

    real_popen = subprocess.Popen

    def fake_popen(cmd, *args, **kwargs):
        return real_popen([sys.executable, "-c", "import sys; sys.exit(7)"], *args, **kwargs)

    monkeypatch.setattr(wo.subprocess, "Popen", fake_popen)
    with pytest.raises(subprocess.CalledProcessError) as exc:
        wo._git(["status"], str(tmp_path), timeout=5, check=True)
    assert exc.value.returncode == 7


def test_worktree_git_timeout_kills_whole_process_tree(monkeypatch, tmp_path):
    """A genuine timeout must (1) actually fire near the bound given, not 420s later, and (2)
    leave no surviving descendant -- the launcher-vs-real-binary split this ticket's incident
    exploited. The fake ``git`` spawns a grandchild of its own, mirroring the launcher-shim /
    real-ucrt64-binary split."""
    from hermes_cli import worktree_ops as wo

    receipt = tmp_path / "grandchild.pid"
    real_popen = subprocess.Popen
    captured = {}

    def fake_popen(cmd, *args, **kwargs):
        # One-shot: restore the real Popen immediately so the kill/drain machinery that
        # follows (taskkill, etc.) runs for real instead of spawning more fake "git"s.
        monkeypatch.setattr(wo.subprocess, "Popen", real_popen)
        script = (
            "import subprocess, sys, time\n"
            f"gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
            f"open(r'{receipt}', 'w').write(str(gc.pid))\n"
            "time.sleep(120)\n"
        )
        proc = real_popen([sys.executable, "-c", script], *args, **kwargs)
        captured["proc"] = proc
        return proc

    monkeypatch.setattr(wo.subprocess, "Popen", fake_popen)

    start = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        wo._git(["status"], str(tmp_path), timeout=2)
    elapsed = time.monotonic() - start
    assert elapsed < 20, f"timeout took {elapsed:.1f}s -- should resolve near the 2s bound, not hang"

    launcher = captured["proc"]
    try:
        launcher.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    assert launcher.poll() is not None, "the direct Popen child survived the tree-kill"

    wait_until(receipt.exists, timeout=10, what="grandchild pid receipt")
    gc_pid = int(receipt.read_text())
    import psutil

    def _grandchild_gone() -> bool:
        try:
            p = psutil.Process(gc_pid)
        except psutil.NoSuchProcess:
            return True
        return p.status() == psutil.STATUS_ZOMBIE
    wait_until(_grandchild_gone, timeout=10, what="grandchild (real-binary stand-in) to die with its launcher")


def test_kanban_db_git_out_defaults_stdin_and_noninteractive_env(monkeypatch, tmp_path):
    """``kanban_db._git_out`` must route through :func:`bounded_probe_run` with
    ``noninteractive_git_env()`` -- not a bare ``subprocess.run`` with no stdin/env default."""
    import hermes_cli._subprocess_compat as compat
    import hermes_cli.kanban_db as kb

    captured = {}

    def fake_bounded_probe_run(argv, *, timeout, env=None, **kwargs):
        captured["argv"], captured["env"] = argv, env
        return subprocess.CompletedProcess(argv, 0, "ok\n", "")

    monkeypatch.setattr(compat, "bounded_probe_run", fake_bounded_probe_run)
    out = kb._git_out(tmp_path, "status")

    assert out == "ok"
    assert captured["argv"][:2] == ["git", "-C"]
    assert captured["env"]["GIT_TERMINAL_PROMPT"] == "0"


def test_kanban_db_git_out_none_on_timeout(monkeypatch, tmp_path):
    """A timeout (``bounded_probe_run`` returns ``None``) must surface as ``None``, like any
    other failure -- never raise ``TimeoutExpired`` out of ``_git_out``."""
    import hermes_cli._subprocess_compat as compat
    import hermes_cli.kanban_db as kb

    monkeypatch.setattr(compat, "bounded_probe_run", lambda *a, **k: None)
    assert kb._git_out(tmp_path, "status") is None
