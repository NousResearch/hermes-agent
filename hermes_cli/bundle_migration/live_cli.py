"""Live ``hermes dashboard`` / ``hermes update`` processes of a source install (#125437 facet V).

A first bundled launch over a running source install left both in charge: the old dashboard kept
serving the old layout, and the old update kept rewriting the checkout the switch reads.
"""

from __future__ import annotations

import ast
from contextlib import suppress
import os
from pathlib import Path
import re
import subprocess
import sys

from hermes_cli.bundle_migration._paths import _argv_references_source, _norm_path_key, _profile_homes
from hermes_cli.bundle_migration.launchers import (
    _PID_LOOKUP_ERRORS,
    _dashboard_procs,
    _is_absolute_target_path,
    _lexical_path_key,
    _pid_hermes_home,
    _process_argv,
    _psutil,
)


def _process_table(platform: str) -> list[tuple[int, list[str]]]:
    """``(pid, argv)`` for every process this user can read; ``[]`` when the table cannot be read."""
    if _psutil is not None:
        rows: list[tuple[int, list[str]]] = []
        for proc in _psutil.process_iter(["pid", "cmdline"]):
            with suppress(*_PID_LOOKUP_ERRORS):
                rows.append((proc.info["pid"], list(proc.info.get("cmdline") or [])))
        return rows
    with suppress(OSError, subprocess.SubprocessError):
        return [(pid, _process_argv(pid, platform)) for pid, _cmd in _dashboard_procs._iter_process_table()]
    return []


_INLINE_ROOT = re.compile(r"""sys\.path\.insert\(\s*0\s*,\s*('(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")\s*\)""")
_BASE64_EXEC = re.compile(r"""^\s*import base64; exec\(base64\.b64decode\(['"]([A-Za-z0-9+/=]+)['"]\)\)\s*$""")
_PYTHON_NAME = re.compile(r"^pythonw?(\d+(\.\d+)*)?(\.exe)?$")
_ENTRY_NAMES = frozenset({"hermes", "hermes.exe", "hermes-script.py", "hermes-script.pyw"})


def _basename(arg: str) -> str:
    return arg.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].lower()


def _inline_root(source: str) -> str | None:
    """The checkout an inline bootstrap puts first on ``sys.path``: ``runtime_command``'s source, or the
    ``.cmd`` fallback launcher's base64-wrapped launcher script (``_launchers._cmd_launcher_body``). The
    literal is ``repr`` on POSIX and unicode-escaped on Windows, so it is decoded, never text-matched."""
    if wrapped := _BASE64_EXEC.match(source):
        import base64
        import binascii

        try:
            source = base64.b64decode(wrapped.group(1)).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError):
            return None
    found = _INLINE_ROOT.search(source)
    if found is None:
        return None
    with suppress(ValueError, SyntaxError):
        value = ast.literal_eval(found.group(1))
        return value if isinstance(value, str) else None
    return None


def _entry(argv: list[str]) -> tuple[str, str] | None:
    """Where *argv* names the Hermes it runs, from the executable position only: ``("path", entry)`` for a
    ``hermes(.exe)`` launcher or ``python <entry script>``, ``("root", checkout)`` for ``python [-flags]
    -c <bootstrap>``. Any other shape (a path that merely appears as an argument) is not a Hermes launch."""
    if not argv:
        return None
    if _basename(argv[0]) in _ENTRY_NAMES:
        return "path", argv[0]
    if not _PYTHON_NAME.match(_basename(argv[0])):
        return None
    index = 1
    while index < len(argv) and argv[index].startswith("-") and argv[index] != "-c":
        index += 1
    if index >= len(argv):
        return None
    if argv[index] == "-c":
        root = _inline_root(argv[index + 1]) if index + 1 < len(argv) else None
        return ("root", root) if root else None
    return ("path", argv[index]) if _basename(argv[index]) in _ENTRY_NAMES else None


def _same_path(a: str | Path, b: str | Path) -> bool:
    return os.path.normcase(os.path.normpath(str(a))) == os.path.normcase(os.path.normpath(str(b)))


def _owner(proc) -> str | None:
    with suppress(*_PID_LOOKUP_ERRORS):
        return proc.username()
    return None


def source_cli_command(pid: int, argv: list[str], source_root: Path, hermes_home: Path, platform: str) -> str | None:
    """``"dashboard"`` / ``"update"`` when *pid* (*argv*) is this user's Hermes, launched from *source_root*
    at the executable position, running that subcommand (the canonical ``_hermes_holder_subcommand``);
    else None. The one matcher discovery and the stop both use."""
    from hermes_cli.update_cmd_windows import _hermes_holder_subcommand

    entry = _entry(argv)
    if entry is None or _psutil is None:
        return None
    kind, where = entry
    if kind == "root":
        if not (_same_path(where, source_root) or _same_path(Path(where).resolve(), source_root.resolve())):
            return None
    elif not _argv_references_source([where], source_root, hermes_home, platform=platform):
        return None
    with suppress(*_PID_LOOKUP_ERRORS):
        mine = _owner(_psutil.Process())
        if mine is None or _owner(_psutil.Process(pid)) != mine:
            return None
        command = _hermes_holder_subcommand(subprocess.list2cmdline(argv) if platform == "win32" else " ".join(argv))
        return command if command in ("dashboard", "update") else None
    return None


def _dashboard_home(pid: int, argv: list[str], platform: str) -> Path | None:
    home = _pid_hermes_home(pid, argv, platform)
    if home is not None:
        return home
    # A dashboard a launcher started has no pinned launch identity, so its home is its environment's
    # (HERMES_HOME, else the platform default of its own HOME / LOCALAPPDATA), as the dashboard resolved it.
    with suppress(*_PID_LOOKUP_ERRORS):
        resolved = _dashboard_procs._hermes_home_for_pid(pid)
        if resolved and _is_absolute_target_path(resolved, platform):
            return Path(resolved)
    return None


def _serves_home(pid: int, argv: list[str], hermes_home: Path, platform: str) -> bool:
    allowed = {key(h) for _, h in [("", hermes_home), *_profile_homes(hermes_home)]
               for key in (_norm_path_key, _lexical_path_key)}
    home = _dashboard_home(pid, argv, platform)
    return home is not None and (_norm_path_key(home) in allowed or _lexical_path_key(home) in allowed)


def find_running_source_cli_pids(
    source_root: Path,
    hermes_home: Path,
    *,
    platform: str | None = None,
) -> tuple[list[int], list[int]]:
    """``(dashboard_pids, update_pids)`` of :func:`source_cli_command`. Dashboards count for *hermes_home*
    and its profiles only, like gateways; an update of this checkout counts for every home, since it
    rewrites the tree the switch reads."""
    dashboards, updates, _started = find_running_source_cli(source_root, hermes_home, platform=platform)
    return dashboards, updates


def find_running_source_cli(
    source_root: Path,
    hermes_home: Path,
    *,
    platform: str | None = None,
) -> tuple[list[int], list[int], dict[int, float]]:
    """:func:`find_running_source_cli_pids` plus each dashboard's start time (``psutil`` create time), the
    identity :func:`stop_source_dashboards` re-verifies."""
    plat = platform or sys.platform
    dashboards: list[int] = []
    updates: list[int] = []
    started: dict[int, float] = {}
    for pid, argv in _process_table(plat):
        if pid == os.getpid():
            continue
        command = source_cli_command(pid, argv, source_root, hermes_home, plat)
        if command == "update":
            updates.append(pid)
        elif command == "dashboard" and _serves_home(pid, argv, hermes_home, plat):
            with suppress(*_PID_LOOKUP_ERRORS):
                started[pid] = _ps().Process(pid).create_time()
                dashboards.append(pid)
    return sorted(dashboards), sorted(updates), started


_STOP_WAIT_S = 8.0


def _ps():
    """psutil, which every caller here already checked is importable."""
    if _psutil is None:
        raise OSError("psutil is not available")
    return _psutil


def _exited(proc, started: float) -> bool:
    """The found process is gone: no such PID, a zombie awaiting its parent, or a newer process on the PID."""
    ps = _ps()
    try:
        return proc.status() == ps.STATUS_ZOMBIE or abs(proc.create_time() - started) > 1.0
    except ps.NoSuchProcess:
        return True
    except _PID_LOOKUP_ERRORS:
        return False


def _wait_exited(proc, started: float, seconds: float) -> bool:
    import time

    deadline = time.monotonic() + seconds
    while not _exited(proc, started):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)
    return True


def stop_source_dashboards(
    pids: tuple[int, ...],
    source_root: Path,
    hermes_home: Path,
    warnings: list[str],
    *,
    expected_start_times: dict[int, float | None],
    platform: str | None = None,
) -> list[int]:
    """Stop the source dashboards :func:`find_running_source_cli_pids` found; the PIDs confirmed gone.

    Each is re-verified right before the signal with the same matcher, owner, home and start time it was
    found with, and signalled alone (never its process tree). A PID whose process changed is not touched;
    a dashboard counts as stopped only once it is seen gone."""
    if _psutil is None:
        warnings.append("Cannot inspect processes (psutil missing); the previous install's dashboard was left running.")
        return []
    plat = platform or sys.platform
    gone: list[int] = []
    for pid in pids:
        started = expected_start_times.get(pid)
        if started is None:
            warnings.append(f"Source dashboard PID {pid} has no recorded start time; left running.")
            continue
        try:
            proc = _psutil.Process(pid)
            if _exited(proc, started):
                gone.append(pid)  # exited on its own; a newer process on the PID is not touched
                continue
            argv = list(proc.cmdline())
            if (source_cli_command(pid, argv, source_root, hermes_home, plat) != "dashboard"
                    or not _serves_home(pid, argv, hermes_home, plat)):
                warnings.append(f"Source dashboard PID {pid} no longer matches the previous install; left running.")
                continue
            proc.terminate()
            if not _wait_exited(proc, started, _STOP_WAIT_S):
                proc.kill()
        except _psutil.NoSuchProcess:
            gone.append(pid)
            continue
        except _PID_LOOKUP_ERRORS as exc:
            warnings.append(f"Could not stop source dashboard PID {pid}: {exc}")
            continue
        if _wait_exited(proc, started, _STOP_WAIT_S):
            gone.append(pid)
        else:
            warnings.append(f"Source dashboard PID {pid} did not exit.")
    return gone
