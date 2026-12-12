"""The Kanban worker-client spawn must not re-import the task's workspace (t_5fb601f5).

The dispatcher spawns the worker client as ``sys.executable -m hermes_cli.kanban_worker_client``
with ``cwd=workspace`` and pins Hermes' tree on PYTHONPATH. ``-m`` puts the current working
directory ahead of every path entry, so a workspace that is itself a Hermes checkout — any
worktree under the canonical clone's ``.worktrees/`` — makes the child import the *workspace's*
``hermes_bootstrap``, which resolves the install root to that fresh worktree, finds no committed
dependency environment there, and dies before turn 1 with
``no dependency environment is committed for this install`` (2026-12-11 healer incident: three
cards crash-parked on that fingerprint). The interpreter option that keeps cwd out of
``sys.path`` (``-P``, the pattern ``tui_gateway/slash_worker_client.py`` already follows) is
the remedy; these tests pin it.
"""

import subprocess
import sys
from pathlib import Path

from hermes_cli.kanban_db import Task
from hermes_cli.kanban_db_dispatch import _worker_argv


def _interpreter_options() -> list[str]:
    """The interpreter options the worker argv carries, before the ``-m`` module boundary."""
    # _worker_argv reads none of the row fields (the owner executes; this child only waits),
    # so an uninitialized instance stands in for any claim.
    argv = _worker_argv(task=Task.__new__(Task), profile_arg="p", hermes_home=None)
    assert argv[0] == sys.executable and "-m" in argv, argv
    return argv[1:argv.index("-m")]


def test_worker_argv_boot_from_a_hermes_checkout_workspace(tmp_path):
    """``hermes_bootstrap`` must resolve to the pinned tree even when cwd shadows it.

    The decoy below reproduces the fleet shape: cwd holds a ``hermes_bootstrap.py`` (a Hermes
    worktree), Hermes' tree is only on PYTHONPATH (the dispatcher's pin). Without the
    cwd-excluding option the import binds the decoy — the exact boot that crash-parked three
    cards on 2026-12-11.
    """
    real_tree = Path(__file__).resolve().parents[2]
    (tmp_path / "hermes_bootstrap.py").write_text("MARKER = 'workspace-decoy'\n", encoding="utf-8")
    code = "import hermes_bootstrap; print(getattr(hermes_bootstrap, 'MARKER', 'real-tree'))"
    proc = subprocess.run(
        [sys.executable, *_interpreter_options(), "-c", code],
        cwd=tmp_path,
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "PYTHONPATH": str(real_tree)},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "real-tree", (
        "the worker spawn imported the workspace's hermes_bootstrap instead of the pinned "
        f"tree: {proc.stdout!r}"
    )


def test_worker_argv_keeps_cwd_out_of_sys_path():
    """The flag itself is pinned: drop it and the shadowing boot above returns."""
    assert "-P" in _interpreter_options()
