"""Garbage collection around a CLI run: loading the CLI after recovery runs no collection and leaves collection on,
and a run never walks the startup heap again (not in a collection, not at exit)."""

from __future__ import annotations

import os
import subprocess
import sys


def _run(code: str, home) -> subprocess.CompletedProcess:
    env = {**os.environ, "HERMES_HOME": str(home)}
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60,
                          check=False)


def test_loading_the_cli_after_recovery_runs_no_collection_and_leaves_collection_on(tmp_path):
    # Bootstrap and interrupted-pull recovery must run before the CLI can pause GC.
    # Count only the imports after that boundary, even on a cold bytecode cache.
    code = """
import hermes_bootstrap
import gc
from hermes_cli import _early_recovery

restore = _early_recovery.restore_interrupted_pull
during = []

def record(phase, info):
    if phase == "start":
        during.append(info["generation"])

def restore_then_measure():
    restored = restore()
    gc.callbacks.append(record)
    return restored

_early_recovery.restore_interrupted_pull = restore_then_measure
import hermes_cli.main
gc.callbacks.remove(record)
print("collections", during, "enabled", gc.isenabled(), "frozen", gc.get_freeze_count())
"""
    result = _run(code, tmp_path / "home")

    # Importing without running main() keeps the whole heap collectable.
    assert result.returncode == 0, result.stderr
    assert "collections [] enabled True frozen 0" in result.stdout, result.stdout + result.stderr


def test_a_run_never_walks_the_startup_heap_again(tmp_path):
    code = ("import atexit, gc, sys\n"
            "import hermes_cli.main\n"
            "seen = []\n"
            "gc.callbacks.append(lambda phase, info: phase == 'start' and seen.append(gc.get_freeze_count()))\n"
            "atexit.register(lambda: print('frozen at each collection', bool(seen) and min(seen) > 0,\n"
            "                              'frozen after the last', gc.get_freeze_count() > max(seen, default=0),\n"
            "                              file=sys.__stderr__))\n"
            "sys.argv = ['hermes', 'config', 'get', 'model.provider']\n"
            "hermes_cli.main.main()\n")
    result = _run(code, tmp_path / "home")

    # The key is unset here: exit code 1, through the same exit path as a successful run.
    assert "frozen at each collection True frozen after the last True" in result.stderr, result.stderr
