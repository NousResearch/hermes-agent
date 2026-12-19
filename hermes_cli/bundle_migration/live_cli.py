"""Live processes of a source install at the first bundled launch (#125437 facet V).

A first bundled launch over a running source install left the old install in charge: its dashboard kept
serving the old layout, and its update kept rewriting the checkout the switch reads.

Identity is never inferred from a command line. The switch stops only a process the old install's OWN
records name: a dashboard (or headless serve) is its entry in the machine spawn ledger, which every
`hermes dashboard` / `hermes serve` writes for itself after binding (``web_server`` →
``process_identity.register_self``: pid, exact create time, install id of its checkout, home). That process
must still have exactly that create time and run as this user. Gateways keep their own pid records
(``service_handoff``). Every other live process that merely looks like the old install (its checkout's
entry point in the executable position) is never signalled: the switch is refused until it is closed.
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


_OPERAND_OPTIONS = frozenset({"-W", "-X", "-Q"})


def _entry(argv: list[str]) -> tuple[str, str] | None:
    """Where *argv* names the Hermes it runs, from the executable position only: ``("path", entry)`` for a
    ``hermes(.exe)`` launcher or ``python <entry script>``, ``("root", checkout)`` for ``python [-flags]
    -c <bootstrap>``, ``("python", interpreter)`` for ``python -m hermes_cli...``. A program read from stdin
    (``python -``) and any path that merely appears as an argument are not a Hermes launch."""
    if not argv:
        return None
    if _basename(argv[0]) in _ENTRY_NAMES:
        return "path", argv[0]
    if not _PYTHON_NAME.match(_basename(argv[0])):
        return None
    index = 1
    while index < len(argv):
        arg = argv[index]
        if arg == "-" or arg == "--" or not arg.startswith("-"):
            break
        if arg == "-c":
            root = _inline_root(argv[index + 1]) if index + 1 < len(argv) else None
            return ("root", root) if root else None
        if arg == "-m":
            module = argv[index + 1] if index + 1 < len(argv) else ""
            return ("python", argv[0]) if module.split(".")[0] == "hermes_cli" else None
        index += 2 if arg in _OPERAND_OPTIONS else 1
    if index >= len(argv) or argv[index] in ("-", "--"):
        return None
    return ("path", argv[index]) if _basename(argv[index]) in _ENTRY_NAMES else None


def _same_path(a: str | Path, b: str | Path) -> bool:
    return os.path.normcase(os.path.normpath(str(a))) == os.path.normcase(os.path.normpath(str(b)))


def _owner(proc) -> str | None:
    with suppress(*_PID_LOOKUP_ERRORS):
        return proc.username()
    return None


def _mine(pid: int) -> bool:
    if _psutil is None:
        return False
    with suppress(*_PID_LOOKUP_ERRORS):
        mine = _owner(_psutil.Process())
        return mine is not None and _owner(_psutil.Process(pid)) == mine
    return False


def source_cli_command(pid: int, argv: list[str], source_root: Path, hermes_home: Path, platform: str) -> str | None:
    """The subcommand (canonical ``_hermes_holder_subcommand``, ``""`` when none) when *argv* runs Hermes from
    *source_root* at the executable position as this user; else None. Used only to REFUSE the switch while
    such a process runs, never to choose a process to signal."""
    from hermes_cli.update_cmd_windows import _hermes_holder_subcommand

    entry = _entry(argv)
    if entry is None:
        return None
    kind, where = entry
    if kind == "root":
        if not (_same_path(where, source_root) or _same_path(Path(where).resolve(), source_root.resolve())):
            return None
    elif not _argv_references_source([where], source_root, hermes_home, platform=platform):
        return None
    if not _mine(pid):
        return None
    joined = subprocess.list2cmdline(argv) if platform == "win32" else " ".join(argv)
    return _hermes_holder_subcommand(joined) or ""


def _home_keys(hermes_home: Path) -> set[str]:
    from hermes_constants import hermes_home_key

    keys = set()
    for home in (hermes_home, *(h for _, h in _profile_homes(hermes_home))):
        with suppress(OSError, ValueError):
            keys.add(hermes_home_key(home))
    return keys


def recorded_source_backends(source_root: Path, hermes_home: Path) -> dict[int, float]:
    """``pid -> create time`` of the old install's live dashboards / serves for *hermes_home* and its
    profiles, as their own spawn-ledger entries name them (exact pid and create time, this user)."""
    from hermes_cli.process_identity import install_id, ledger_entries

    want, homes = install_id(source_root), _home_keys(hermes_home)
    found: dict[int, float] = {}
    with suppress(Exception):  # an unreadable ledger names nothing: whatever runs is then refused, not killed
        for entry in ledger_entries(all_installs=True, verified_only=True):
            pid, born = entry.get("pid"), entry.get("create_time")
            if (entry.get("install") == want and entry.get("purpose") in ("dashboard", "serve")
                    and entry.get("hermes_home") in homes and isinstance(pid, int) and isinstance(born, float)
                    and pid != os.getpid() and _mine(pid)):
                found[pid] = born
    return found


def find_running_source_cli(
    source_root: Path,
    hermes_home: Path,
    *,
    platform: str | None = None,
    exclude: frozenset[int] = frozenset(),
) -> tuple[dict[int, float], list[int], list[int]]:
    """``(recorded backends pid -> create time, update pids, other look-alike pids)`` of the old install.

    *exclude*: PIDs accounted for elsewhere (its gateways, stopped through their own pid records). An update
    of this checkout counts for every home, since it rewrites the tree the switch reads."""
    plat = platform or sys.platform
    recorded = recorded_source_backends(source_root, hermes_home)
    table = _process_table(plat)
    launchers = _launchers_of(recorded, dict(table))
    updates: list[int] = []
    others: list[int] = []
    for pid, argv in table:
        if pid == os.getpid() or pid in recorded or pid in exclude or pid in launchers:
            continue
        command = source_cli_command(pid, argv, source_root, hermes_home, plat)
        if command == "update":
            updates.append(pid)
        elif command is not None and command != "gateway":
            others.append(pid)
    return recorded, sorted(updates), sorted(others)


def _launchers_of(recorded: dict[int, float], argv_by_pid: dict[int, list[str]]) -> set[int]:
    """The direct parents of recorded processes that carry the very same argv: a Windows venv's
    ``python.exe`` redirector, which runs the base interpreter as its child and exits with it. Never signalled;
    only not counted as another open window."""
    parents: set[int] = set()
    if _psutil is None:
        return parents
    for pid in recorded:
        with suppress(*_PID_LOOKUP_ERRORS):
            parent = _psutil.Process(pid).ppid()
            if parent in argv_by_pid and argv_by_pid[parent] == argv_by_pid.get(pid):
                parents.add(parent)
    return parents


def find_running_source_cli_pids(
    source_root: Path,
    hermes_home: Path,
    *,
    platform: str | None = None,
) -> tuple[list[int], list[int]]:
    """``(recorded dashboard pids, update pids)``; see :func:`find_running_source_cli`."""
    recorded, updates, _others = find_running_source_cli(source_root, hermes_home, platform=platform)
    return sorted(recorded), updates


_STOP_WAIT_S = 8.0


def _ps():
    """psutil, which every caller here already checked is importable."""
    if _psutil is None:
        raise OSError("psutil is not available")
    return _psutil


def _born(proc) -> float:
    from hermes_cli.process_identity import process_birth

    return process_birth(proc)


def _exited(proc, born: float) -> bool:
    """The recorded process is gone: no such PID, a zombie awaiting its parent, or another process on it."""
    ps = _ps()
    try:
        return proc.status() == ps.STATUS_ZOMBIE or _born(proc) != born
    except ps.NoSuchProcess:
        return True
    except _PID_LOOKUP_ERRORS:
        return False


def _wait_exited(proc, born: float, seconds: float) -> bool:
    import time

    deadline = time.monotonic() + seconds
    while not _exited(proc, born):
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
    expected_start_times: dict[int, float],
    platform: str | None = None,
) -> list[int]:
    """Stop the old install's recorded dashboards; the PIDs confirmed gone.

    Right before the signal each PID must still be named by the old install's own ledger entry with the exact
    create time found at discovery, and run as this user; it is then signalled alone (never its tree). A PID
    whose record or create time changed is not touched. One that will not exit is reported."""
    if _psutil is None:
        warnings.append("Cannot inspect processes (psutil missing); the previous install's dashboard was left running.")
        return []
    current = recorded_source_backends(source_root, hermes_home)
    gone: list[int] = []
    for pid in pids:
        born = expected_start_times.get(pid)
        if born is None or current.get(pid) != born:
            with suppress(*_PID_LOOKUP_ERRORS):
                proc = _psutil.Process(pid)
                if born is not None and _exited(proc, born):
                    gone.append(pid)
                    continue
            if pid not in gone and born is not None and not _psutil.pid_exists(pid):
                gone.append(pid)
                continue
            warnings.append(f"Source dashboard PID {pid} is no longer the one its record named; left running.")
            continue
        try:
            proc = _psutil.Process(pid)
            if _born(proc) != born or not _mine(pid):
                warnings.append(f"Source dashboard PID {pid} changed identity; left running.")
                continue
            proc.terminate()
            if not _wait_exited(proc, born, _STOP_WAIT_S):
                proc.kill()
        except _psutil.NoSuchProcess:
            gone.append(pid)
            continue
        except _PID_LOOKUP_ERRORS as exc:
            warnings.append(f"Could not stop source dashboard PID {pid}: {exc}")
            continue
        if _wait_exited(proc, born, _STOP_WAIT_S):
            gone.append(pid)
        else:
            warnings.append(f"Source dashboard PID {pid} did not exit.")
    return gone
