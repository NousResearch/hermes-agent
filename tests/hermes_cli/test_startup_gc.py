"""Garbage collection around a CLI run: loading the CLI runs no collection and leaves collection on,
and a run never walks the startup heap again (not in a collection, not at exit)."""

from __future__ import annotations

import os
import subprocess
import sys


def _run(code: str, home) -> subprocess.CompletedProcess:
    env = {**os.environ, "HERMES_HOME": str(home)}
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60,
                          check=False)


def test_loading_the_cli_runs_no_collection_and_leaves_collection_on(tmp_path):
    code = ("import gc, sys\n"
            "during = []\n"
            "gc.callbacks.append(lambda phase, info: phase == 'start' and 'hermes_cli.main' in sys.modules\n"
            "                    and during.append(info['generation']))\n"
            "import hermes_cli.main\n"
            "print('at most one', len(during) <= 1, 'enabled', gc.isenabled(), 'frozen', gc.get_freeze_count())\n")
    result = _run(code, tmp_path / "home")

    # One collection may come from reading the module's own bytecode, before its first line runs (the
    # load used to run ~25). Frozen 0: a process that imports the CLI module without running main()
    # keeps its whole heap collectable.
    assert "at most one True enabled True frozen 0" in result.stdout, result.stdout + result.stderr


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
