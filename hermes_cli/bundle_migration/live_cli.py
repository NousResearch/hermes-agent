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


def _inline_roots(argv: list[str]) -> list[str]:
    """Checkouts an inline bootstrap (``python -I -c "...sys.path.insert(0, '<checkout>')..."``, the published
    launcher's ``hermes_cli._launchers.runtime_command``) puts first on ``sys.path``. Its literal is ``repr``
    on POSIX and unicode-escaped on Windows, so it is decoded, never matched as text."""
    roots: list[str] = []
    for arg in argv:
        for literal in _INLINE_ROOT.findall(arg):
            with suppress(ValueError, SyntaxError):
                value = ast.literal_eval(literal)
                if isinstance(value, str):
                    roots.append(value)
    return roots


def _runs_from(argv: list[str], source_root: Path, hermes_home: Path, platform: str) -> bool:
    """*argv* runs the checkout: a path argument under it (``python <checkout>\\venv\\...\\hermes``), or
    the published launcher's inline bootstrap naming it (:func:`_inline_roots`)."""
    return _argv_references_source(argv, source_root, hermes_home, platform=platform) or (
        bool(roots := _inline_roots(argv)) and _argv_references_source(roots, source_root, hermes_home, platform=platform))


def _dashboard_home(pid: int, argv: list[str], platform: str) -> Path | None:
    home = _pid_hermes_home(pid, argv, platform)
    if home is not None:
        return home
    # Discovery only (the stop re-verifies command line and start time): a dashboard a launcher started
    # has no pinned launch identity, so its home is its environment's (HERMES_HOME, else the platform
    # default of its own HOME / LOCALAPPDATA), as the dashboard resolved it.
    with suppress(*_PID_LOOKUP_ERRORS):
        resolved = _dashboard_procs._hermes_home_for_pid(pid)
        if resolved and _is_absolute_target_path(resolved, platform):
            return Path(resolved)
    return None


def find_running_source_cli_pids(
    source_root: Path,
    hermes_home: Path,
    *,
    platform: str | None = None,
) -> tuple[list[int], list[int]]:
    """``(dashboard_pids, update_pids)``: live ``hermes dashboard`` and ``hermes update`` processes run from
    *source_root*, classified by the canonical token matcher (``_hermes_holder_subcommand``). Dashboards
    count for *hermes_home* and its profiles only, like gateways; an update of this checkout counts for
    every home, since it rewrites the tree the switch reads."""
    from hermes_cli.update_cmd_windows import _hermes_holder_subcommand

    plat = platform or sys.platform
    allowed = {key(h) for _, h in [("", hermes_home), *_profile_homes(hermes_home)]
               for key in (_norm_path_key, _lexical_path_key)}
    dashboards: list[int] = []
    updates: list[int] = []
    for pid, argv in _process_table(plat):
        if pid == os.getpid() or not argv:
            continue
        command = _hermes_holder_subcommand(subprocess.list2cmdline(argv) if plat == "win32" else " ".join(argv))
        if command not in ("dashboard", "update") or not _runs_from(argv, source_root, hermes_home, plat):
            continue
        if command == "update":
            updates.append(pid)
        elif (home := _dashboard_home(pid, argv, plat)) is not None and (
                _norm_path_key(home) in allowed or _lexical_path_key(home) in allowed):
            dashboards.append(pid)
    return sorted(dashboards), sorted(updates)
