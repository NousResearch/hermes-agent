"""The process of one goal quality gate, ended early once nobody waits for its verdict."""
from __future__ import annotations

import subprocess
import threading
from typing import Callable, Optional

from hermes_cli._subprocess_compat import kill_process_tree

_STOP_POLL_SECONDS = 1.0


def run_gate_command(command: str, *, timeout: float, cwd: Optional[str], env: Optional[dict],
                     stop: Optional[Callable[[], bool]] = None) -> tuple[int, str, str]:
    """``(exit code, stdout, stderr)``. *stop* is asked every second (a pause, clear or replaced goal, from any
    surface): once true the command's whole tree is killed. ``TimeoutExpired`` kills it too."""
    from agent.memory_provider import spawn_context_thread

    # utf-8/replace: operator-configured output is arbitrary bytes; strict codepage decoding of one unmappable
    # byte (emoji/CJK on a non-UTF-8 Windows console) kills the reader thread and the tail arrives empty.
    # A session of its own, so the kill reaches what the shell started and nothing else.
    with subprocess.Popen(  # noqa: S602 -- goal gates are user-authored shell commands
            command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
            errors="replace", cwd=cwd, env=env,
            start_new_session=True) as proc:  # detached-spawn: ok — awaited; a stop or timeout kills its group
        finished = threading.Event()

        def watch(stop: Callable[[], bool]) -> None:
            while not finished.wait(_STOP_POLL_SECONDS):
                if stop():
                    kill_process_tree(proc)
                    return

        if stop is not None:
            spawn_context_thread(watch, name="goal-gate-stop", args=(stop,)).start()
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except BaseException:
            kill_process_tree(proc)
            raise
        finally:
            finished.set()
    return proc.returncode, stdout, stderr
