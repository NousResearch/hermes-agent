"""The hourly scratch prune runs in a detached child process, not in the process that is due it.

A pass can take seconds to minutes (the idle scan of a large tree, the ``rmtree`` of a multi-GB
entry). Inline, it held every process start; on a daemon thread it died with every short-lived
``hermes`` command, the hourly stamp already spent. A detached child outlives the command that
launched it, so each due pass runs to the end, with the same rules as an inline one.
"""
from __future__ import annotations

import importlib
import logging
import os
import subprocess
import sys
from pathlib import Path

import hermes_constants_scratch as rules

logger = logging.getLogger(__name__)

# ``-I``: neither the launcher's cwd (a project ``utils/`` would shadow ours) nor PYTHON* env vars
# decide what the child imports; it gets the launcher's own ``sys.path`` (repo root, PM/venv
# site-packages), not ``hermes_bootstrap``, whose boot hook would schedule another prune.
_CHILD = ("import sys; sys.path[:] = sys.argv[3:]; "
          "import hermes_constants_scratch_detach as d; d.run(*sys.argv[1:3])")

# Fork in a fresh interpreter; the launcher reaps only the intermediate, not the long prune.
_TRAMPOLINE = "import os, sys\nif os.fork():\n    os._exit(0)\nos.execv(sys.argv[1], sys.argv[1:])"
# The intermediate is gone in about 20 ms. This bounds what a start of Hermes can lose to it.
_INTERMEDIATE_WAIT_SECONDS = 2.0


def spawn_prune(scratch: Path, *, running_service: bool = False) -> None:
    """Start one detached prune of *scratch*, the path the caller resolved (a child never
    re-resolves the profile home). A failed spawn is logged and dropped: the stamp is already
    spent, so the next pass is the next process past the hourly mark.

    Who collects the pass when it ends follows from what the caller does next. A process that is
    still booting may replace itself with another program before the pass ends (the container's
    ``gateway run`` execs ``sleep infinity``, the dashboard re-execs itself), and a waiting thread
    does not survive that: its pass is handed to init through an intermediate that exits at once.
    *running_service* is a caller that stays up as itself (the gateway's hourly chore): the pass
    stays its child and a thread waits for it.

    This process's ancestry is captured here, before the spawn: once this command and its
    parents exit, the child can no longer see that the user's shell was the caller's."""
    argv = [sys.executable, "-I"]
    if sys.dont_write_bytecode:
        argv.append("-B")
    if sys.pycache_prefix:  # a sealed payload must never get __pycache__ writes
        argv += ["-X", f"pycache_prefix={sys.pycache_prefix}"]
    argv += ["-c", _CHILD, os.fspath(scratch), _encode_lineage(rules.lineage_with_start_times()), *sys.path]
    # prune_low_io_priority: a prune pass is pure background hygiene. Under a large fleet the
    # passes used to run at normal priority and their interpreter imports contended with the
    # gateway's store reads - session.resume answered past the client's 30s budget and old
    # chats opened only after a retry. Where the tools exist, run every pass nicest-first so
    # interactive work always wins the CPU and the disk.
    if sys.platform == "posix":
        import shutil as _shutil

        priority: list[str] = []
        if _shutil.which("nice"):
            priority += ["nice", "-n", "19"]
        if _shutil.which("ionice"):
            priority += ["ionice", "-c", "3"]
        argv = priority + argv
    from hermes_cli._subprocess_compat import popen_detached
    # v0.23.6 processes cache hermes_cli._subprocess_compat at boot before reap_in_background existed.
    reap = getattr(importlib.import_module("hermes_cli._subprocess_compat"), "reap_in_background", None)

    # As PID 1 there is no init above this process to hand the pass to, so it takes the service path.
    hand_to_init = sys.platform != "win32" and not running_service and os.getpid() != 1
    try:
        if hand_to_init:
            intermediate = popen_detached([sys.executable, "-I", "-c", _TRAMPOLINE, *argv], close_fds=True,
                                          stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                          stderr=subprocess.DEVNULL)
            try:
                # The intermediate's exit code is all the launcher learns: non-zero is a fork that
                # was refused, so no pass runs this hour.
                code = intermediate.wait(timeout=_INTERMEDIATE_WAIT_SECONDS)
            except subprocess.TimeoutExpired:
                # An interpreter that will not start (a stalled disk, a stopped process) must not
                # hold up this one: a thread collects the intermediate whenever it does exit.
                if reap is not None:
                    reap(intermediate)
                return
            if code:
                logger.debug("scratch prune: the pass for %s was not started (the intermediate exited %s)",
                             scratch, code)
        else:
            proc = popen_detached(argv, close_fds=True, stdin=subprocess.DEVNULL,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if reap is not None:
                reap(proc)
    except (OSError, RuntimeError) as exc:
        logger.debug("scratch prune: could not start the detached pass for %s: %s", scratch, exc)


def _encode_lineage(chain: list[tuple[int, float]] | None) -> str:
    # repr() round-trips a float exactly; "-" is "could not compute" (the child fails closed).
    return "-" if chain is None else ",".join(f"{pid}:{started!r}" for pid, started in chain)


def run(scratch: str, lineage: str) -> None:
    """Child entry: one prune of *scratch*, sparing the launcher's ancestry. Any failure is one
    line in ``scratch-prune.log``; nothing is raised (no one reads this process's stderr)."""
    try:
        from hermes_constants import prune_scratch_dir

        rules._launcher_lineage = None if lineage == "-" else frozenset(
            (int(pid), float(started)) for pid, started in (item.split(":") for item in lineage.split(",")))
        prune_scratch_dir(Path(scratch))
    # health: allow BLE001 -- the detached child's top level: its stderr is /dev/null, so the audit log is the record
    except Exception as exc:
        audit = rules._open_prune_log(Path(scratch).parent.parent / "logs" / "scratch-prune.log")
        audit.info("scratch prune: detached pass failed (%s: %r)", type(exc).__name__, str(exc))
        if audit is not rules.logger:
            for handler in audit.handlers:
                handler.close()
