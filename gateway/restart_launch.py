"""The command a detached ``/restart`` helper will run — and whether it can run at all.

A Microsoft Store (MSIX) update replaces the versioned ``WindowsApps`` package folder while the
gateway keeps running from the old, deleted one. Its recorded interpreter is gone, so spawning the
restart watcher fails and the gateway stops with nothing left to bring it back. Both the
preflight (before any teardown starts) and the watcher spawn ask this module for a plan that
points at a copy of Hermes that still exists on disk.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import sys

logger = logging.getLogger("gateway.run")

# Windows has no bash/setsid chain: a tiny detached Python watcher waits for the gateway PID to
# exit (bounded), then spawns ``hermes gateway restart`` (with ``--keep-elevation`` when this
# gateway's starter chose its elevated token; the watcher inherits that token).
_WINDOWS_RESTART_WATCHER = """
import os, subprocess, sys, time
from hermes_cli._subprocess_compat import windows_detach_flags_without_breakaway
pid = int(sys.argv[1])
restart_after_s = float(sys.argv[2])
cmd = sys.argv[3:]
deadline = time.monotonic() + restart_after_s

def _alive(p):
    # On Windows, os.kill(pid, 0) is NOT a no-op — it maps to
    # GenerateConsoleCtrlEvent(0, pid) (bpo-14484). Use the
    # Win32 handle-based existence check instead.
    if os.name == 'nt':
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.WaitForSingleObject.restype = ctypes.c_uint
        k32.GetLastError.restype = ctypes.c_uint
        h = k32.OpenProcess(0x1000 | 0x100000, False, int(p))
        if not h:
            return k32.GetLastError() != 87
        try:
            return k32.WaitForSingleObject(h, 0) == 0x102
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(int(p), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False

while time.monotonic() < deadline:
    if not _alive(pid):
        break
    time.sleep(0.2)
subprocess.Popen(
    cmd,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    creationflags=windows_detach_flags_without_breakaway(),
)
""".strip()


@dataclass(frozen=True)
class DetachedRestart:
    """A runnable detached-restart plan.

    ``command`` respawns the gateway (without the trailing ``gateway restart`` arguments). On
    Windows ``watcher_python``/``project_root`` are the live interpreter and checkout the
    detached watcher itself runs from.
    """

    command: tuple[str, ...]
    watcher_python: str | None = None
    project_root: str | None = None


def windows_restart_plan(hermes_cmd, *, python: str | None = None,
                         project_root: str | None = None, environ=None) -> DetachedRestart | None:
    """A runnable Windows restart plan, or ``None`` when no live copy of Hermes is reachable.

    The respawn argv is rebuilt from the live checkout (never from the deleted package), and it
    always points at an interpreter that exists. A bare launcher command (an installer's
    ``hermes.exe``) is kept only when that file is still there.
    """
    from hermes_cli._launchers import live_restart_runtime, runtime_command
    from hermes_cli._startup_fast import project_root_str

    if not hermes_cmd:
        return None
    root = project_root if project_root is not None else project_root_str()
    module_command = list(hermes_cmd[1:]) == ["-m", "hermes_cli.main"]
    runtime = live_restart_runtime(
        hermes_cmd[0] if module_command else (python or sys.executable),
        root, environ=environ,
    )
    if runtime is None:
        return None
    watcher_python, live_root = runtime
    if module_command:
        command = tuple(runtime_command(live_root, python=watcher_python))
    elif os.path.lexists(hermes_cmd[0]):
        command = (hermes_cmd[0],)
    else:
        return None
    return DetachedRestart(command=command, watcher_python=str(watcher_python),
                           project_root=str(live_root))


def plan_detached_restart(hermes_cmd, *, windows: bool, environ=None) -> DetachedRestart | None:
    """The plan for this host; ``None`` means ``/restart`` cannot relaunch the gateway.

    ``windows`` is the host decision as data so the check is testable off Windows.
    """
    if not hermes_cmd:
        return None
    if windows:
        return windows_restart_plan(hermes_cmd, environ=environ)
    from hermes_platform.resolver import locate_command

    if not os.path.lexists(hermes_cmd[0]) or not locate_command("bash").found:
        return None
    return DetachedRestart(command=tuple(hermes_cmd))


def spawn_windows_restart_watcher(hermes_cmd, current_pid: int, restart_after_s: float, watcher_env: dict) -> bool:
    """Spawn the detached Windows watcher (``python -c``), retrying once without job breakaway.

    Returns ``False`` when there is no live interpreter/checkout to run (a Store update
    deleted the package this process was started from) or when both spawns failed.
    """
    import subprocess
    from hermes_cli._subprocess_compat import (
        windows_detach_flags_without_breakaway, windows_detach_popen_kwargs
    )

    plan = windows_restart_plan(hermes_cmd)
    if plan is None or plan.project_root is None:
        # A Store (MSIX) update replaces the versioned ``WindowsApps`` folder while this
        # gateway keeps running; its interpreter is gone. Stopping here would stop the
        # gateway permanently, so report the failed plan instead of spawning a dead argv.
        logger.warning(
            "Detached restart watcher not started: no live Hermes interpreter and checkout "
            "are reachable (the install was likely updated or moved while the gateway was "
            "running); this gateway will not be respawned by this restart attempt.")
        return False
    # host_gateway_child_env does not copy the parent dotenv. The watcher still has to run
    # inside the venv this process is using, or the respawn cannot import hermes.
    if not watcher_env.get("VIRTUAL_ENV"):
        inherited = os.environ.get("VIRTUAL_ENV")
        if inherited:
            watcher_env["VIRTUAL_ENV"] = inherited
    from hermes_cli._launchers import runtime_command

    watcher_python = plan.watcher_python
    from hermes_cli.gateway_windows_unelevated import KEEP_ELEVATION_FLAG, kept_elevation
    restart_args = ["gateway", "restart", *([KEEP_ELEVATION_FLAG] if kept_elevation() else [])]
    # Console python (NOT pythonw.exe) under CREATE_NO_WINDOW: the watcher owns one hidden console its
    # `hermes gateway restart` child inherits; a console-less watcher makes every descendant allocate a
    # visible conhost (#54220/#56747).
    watcher_argv = runtime_command(Path(plan.project_root),
        [str(current_pid), str(restart_after_s), *plan.command, *restart_args],
        code=_WINDOWS_RESTART_WATCHER, python=watcher_python)
    popen_kwargs = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=watcher_env)
    # Break away from the parent CLI's job object or be reaped when the CLI exits; a job without
    # BREAKAWAY_OK rejects CREATE_BREAKAWAY_FROM_JOB (OSError) — retry once without the bit.
    try:
        subprocess.Popen(watcher_argv, **popen_kwargs, **windows_detach_popen_kwargs())  # detached-spawn: ok — restart watcher, must outlive the gateway it restarts
        return True
    except OSError:
        try:
            subprocess.Popen(
                watcher_argv, **popen_kwargs, creationflags=windows_detach_flags_without_breakaway(),
            )
            return True
        except OSError as exc:
            # Both spawns failed. Log only the interpreter basename and numeric errno — never
            # argv, env, watcher source, or str(exc) (may carry a full path) — and return.
            winerror = getattr(exc, "winerror", None)
            logger.warning(
                "Detached restart watcher was not started after the "
                "no-breakaway retry (%s; %s=%r). The gateway will not "
                "be respawned by this restart attempt.", os.path.basename(watcher_python or ""),
                "winerror" if winerror is not None else "errno",
                winerror if winerror is not None else exc.errno,
            )
            return False


def restart_abort_message(command_name: str = "hermes") -> str:
    """Public reason a detached ``/restart`` was refused, with the manual remedy."""
    return (
        "⚠️ /restart was not started: this install can no longer find a working copy of Hermes "
        "to relaunch itself with — the app was probably updated or moved while the gateway kept "
        "running. The gateway is still up and serving. Reopen Hermes Desktop, or run "
        f"`{command_name} gateway restart` from a terminal."
    )
