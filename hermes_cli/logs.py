"""``hermes logs`` — view and filter Hermes log files.

Supports tailing, following, session filtering, level filtering,
component filtering, and relative time ranges.  All log files live
under ``~/.hermes/logs/``.

Usage examples::

    hermes logs                    # last 50 lines of agent.log
    hermes logs -f                 # follow agent.log in real time
    hermes logs errors             # last 50 lines of errors.log
    hermes logs gateway -n 100    # last 100 lines of gateway.log
    hermes logs gui -f            # follow gui.log (dashboard/pty/ws)
    hermes logs desktop -f        # follow desktop.log (Electron app boot/backend)
    hermes logs update            # last 50 lines of update.log (hermes update mirror)
    hermes logs handoff           # last 50 lines of desktop-update-handoff.log
    hermes logs --level WARNING    # only WARNING+ lines
    hermes logs --session abc123   # filter by session ID substring
    hermes logs --component tools  # only tool-related lines
    hermes logs --since 1h         # lines from the last hour
    hermes logs --since 30m -f     # follow, starting 30 min ago
"""

import os
import re
import sys
import time
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Sequence

from hermes_constants import display_hermes_home, get_default_hermes_root, get_hermes_home
from hermes_logging import canonical_logger_name

# Known log files (name → filename)
LOG_FILES = {
    "agent": "agent.log",
    "errors": "errors.log",
    "gateway": "gateway.log",
    "gui": "gui.log",
    "desktop": "desktop.log",
    # Full stdout/stderr mirror of the last `hermes update` runs (written by
    # hermes_cli.main's _UpdateOutputStream; append-only across runs). When a
    # Desktop-driven update fails at the Electron rebuild the ONLY artifacts
    # holding the root cause are this file and the hand-off log below, so
    # `hermes logs list` (a directory scan) showing them without readable
    # keys was an inconsistency of its own.
    "update": "update.log",
    # Desktop-driven update hand-off (scripts/desktop-update/windows.ps1 +
    # posix.sh): stage log including the `desktop --force-build --build-only`
    # retry stderr.
    "handoff": "desktop-update-handoff.log",
    # Every stdio MCP subprocess's stderr (tools/mcp/client.py redirects it
    # here, with per-server session markers) — the "MCP output channel".
    "mcp": "mcp-stderr.log",
}

# Written to the ROOT home whatever profile is active: ``hermes update`` mutates the checkout every
# profile shares, and its mirror (main_dashboard) + the Desktop hand-off scripts write <root>/logs.
ROOT_HOME_LOGS = frozenset({"update", "handoff"})


def log_file_path(log_name: str) -> Optional[Path]:
    """Where *log_name* lives (doesn't check existence); None for an unknown name."""
    filename = LOG_FILES.get(log_name)
    if filename is None:
        return None
    home = get_default_hermes_root() if log_name in ROOT_HOME_LOGS else get_hermes_home()
    return home / "logs" / filename


# "2026-04-05 22:35:00[,123]" at the start of a line; update.log /
# desktop-update-handoff.log stamp with the shell's ISO-8601 "T" shape
# ("2026-09-29T21:36:18+08:00", "=== hermes update started 2026-09-29T21:36:18 ===").
_TS_RE = re.compile(r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})")
_LEVEL_RE = re.compile(r"\s(DEBUG|INFO|WARNING|ERROR|CRITICAL)\s")
# Logger name: the token before ":" after the level and optional "[session]" tag,
# e.g. "INFO gateway.run:" or "INFO [sess_abc] tools.terminal_tool:".
_LOGGER_NAME_RE = re.compile(r"\s(?:DEBUG|INFO|WARNING|ERROR|CRITICAL)(?:\s+\[.*?\])?\s+(\S+):")
_LEVEL_ORDER = {"DEBUG": 0, "INFO": 1, "WARNING": 2, "ERROR": 3, "CRITICAL": 4}


def _parse_since(since_str: str) -> Optional[datetime]:
    """Parse a relative time like '1h', '30m', '2d' into a cutoff; None if unparseable."""
    match = re.match(r"^(\d+)\s*([smhd])$", since_str.strip().lower())
    if not match:
        return None
    unit = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days"}[match.group(2)]
    return datetime.now() - timedelta(**{unit: int(match.group(1))})


def _parse_line_timestamp(line: str) -> Optional[datetime]:
    m = _TS_RE.search(line)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1).replace("T", " "), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def _extract_level(line: str) -> Optional[str]:
    m = _LEVEL_RE.search(line)
    return m.group(1) if m else None


def _extract_logger_name(line: str) -> Optional[str]:
    m = _LOGGER_NAME_RE.search(line)
    return m.group(1) if m else None


def _line_matches_component(line: str, prefixes: Sequence[str]) -> bool:
    name = _extract_logger_name(line)
    return name is not None and canonical_logger_name(name).startswith(tuple(prefixes))


def _matches_filters(
    line: str,
    *,
    min_level: Optional[str] = None,
    session_filter: Optional[str] = None,
    since: Optional[datetime] = None,
    component_prefixes: Optional[Sequence[str]] = None,
) -> bool:
    """Whether one line passes all active filters (a line without a timestamp/level passes those);
    ``_LineFilter`` decides for unstamped continuation lines."""
    if since is not None:
        ts = _parse_line_timestamp(line)
        if ts is not None and ts < since:
            return False
    if min_level is not None:
        level = _extract_level(line)
        if level is not None and _LEVEL_ORDER.get(level, 0) < _LEVEL_ORDER.get(min_level, 0):
            return False
    if session_filter is not None and session_filter not in line:
        return False
    return component_prefixes is None or _line_matches_component(line, component_prefixes)


class _LineFilter:
    """Stateful ``_matches_filters`` over consecutive lines of one file. A line with no stamp continues
    the record above it (traceback frames, multi-line messages), so it takes that record's verdict."""

    def __init__(self, **filters):
        self._filters = filters
        self._carry: Optional[bool] = None

    def __call__(self, line: str) -> bool:
        if _parse_line_timestamp(line) is not None:
            self._carry = _matches_filters(line, **self._filters)
        elif self._carry is None:
            # Before the first stamp: this record's time and level are unknown.
            timed = self._filters.get("since") is not None or self._filters.get("min_level") is not None
            return not timed and _matches_filters(line, **self._filters)
        return self._carry


def tail_log(
    log_name: str = "agent",
    *,
    num_lines: int = 50,
    follow: bool = False,
    level: Optional[str] = None,
    session: Optional[str] = None,
    since: Optional[str] = None,
    component: Optional[str] = None,
) -> None:
    """Read and display log lines, optionally following in real time.

    Parameters
    ----------
    log_name
        Which log to read: ``"agent"``, ``"errors"``, ``"gateway"``, ``"gui"``,
        ``"desktop"``, ``"update"``, ``"handoff"``.
    num_lines
        Number of recent lines to show (before follow starts).
    follow
        If True, keep watching for new lines (Ctrl+C to stop).
    level
        Minimum log level to show (e.g. ``"WARNING"``).
    session
        Session ID substring to filter on.
    since
        Relative time string (e.g. ``"1h"``, ``"30m"``).
    component
        Component name to filter by (e.g. ``"gateway"``, ``"tools"``).
    """
    filename = LOG_FILES.get(log_name)
    if filename is None:
        print(f"Unknown log: {log_name!r}. Available: {', '.join(sorted(LOG_FILES))}")
        sys.exit(1)

    log_path = log_file_path(log_name)
    if not log_path.exists():
        print(f"Log file not found: {log_path}")
        print("(Logs are created when Hermes runs — try 'hermes chat' first)")
        sys.exit(1)

    since_dt = None
    if since:
        since_dt = _parse_since(since)
        if since_dt is None:
            print(f"Invalid --since value: {since!r}. Use format like '1h', '30m', '2d'.")
            sys.exit(1)

    min_level = level.upper() if level else None
    if min_level and min_level not in _LEVEL_ORDER:
        print(f"Invalid --level: {level!r}. Use DEBUG, INFO, WARNING, ERROR, or CRITICAL.")
        sys.exit(1)

    component_prefixes = None
    if component:
        from hermes_logging import COMPONENT_PREFIXES
        component_lower = component.lower()
        if component_lower not in COMPONENT_PREFIXES:
            available = ", ".join(sorted(COMPONENT_PREFIXES))
            print(f"Unknown component: {component!r}. Available: {available}")
            sys.exit(1)
        component_prefixes = COMPONENT_PREFIXES[component_lower]

    filters = dict(min_level=min_level, session_filter=session,
                   since=since_dt, component_prefixes=component_prefixes)
    has_filters = any(v is not None for v in filters.values())

    try:
        lines = _read_tail(log_path, num_lines, has_filters=has_filters, **filters)
    except PermissionError:
        print(f"Permission denied: {log_path}")
        sys.exit(1)

    filter_parts = [
        f"{label}={value}" for label, value in
        (("level>", min_level), ("session", session), ("component", component), ("since", since))
        if value
    ]
    filter_desc = f" [{', '.join(filter_parts)}]" if filter_parts else ""
    mode = "Ctrl+C to stop" if follow else f"last {num_lines}"
    print(f"--- {display_hermes_home()}/logs/{filename}{filter_desc} ({mode}) ---")

    for line in lines:
        print(line, end="")

    if not follow:
        return
    try:
        _follow_log(log_path, **filters)
    except KeyboardInterrupt:
        print("\n--- stopped ---")


def _read_tail(path: Path, num_lines: int, *, has_filters: bool = False, **filters) -> list:
    """Return the last matching lines, including sparse matches outside the initial tail."""
    if num_lines == 0:
        return []
    needle = (filters.pop("search", None) or "").lower()
    if not has_filters and not needle:
        return _read_last_n_lines(path, num_lines)

    def matching(lines):
        if not has_filters:
            yield from (line for line in lines if needle in line.lower())
            return
        keep = _LineFilter(**filters)
        for line in lines:
            # Update the record verdict even when only a continuation contains the needle.
            if keep(line) and (not needle or needle in line.lower()):
                yield line

    limit = max(1, num_lines)
    if path.stat().st_size > 1_048_576:
        # Keep the fast tail read for common matches in large files.
        recent = _read_last_n_lines(path, max(limit * 20, 2000))
        matches = list(deque(matching(recent), maxlen=limit))
        if len(matches) == limit:
            return matches

    # Sparse matches: stream once from the start rather than repeatedly doubling a buffer.
    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        return list(deque(matching(stream), maxlen=limit))


def _read_all_lines(path: Path) -> list:
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        return f.readlines()


def _read_last_n_lines(path: Path, n: int) -> list:
    """Read the last N lines; files over 1MB are read in growing chunks from the end."""
    try:
        size = path.stat().st_size
        if size == 0:
            return []
        if size <= 1_048_576:
            return _read_all_lines(path)[-n:]

        with open(path, "rb") as f:
            chunk_size = 8192
            lines = []
            pos = size
            while pos > 0 and len(lines) <= n + 1:
                read_size = min(chunk_size, pos)
                pos -= read_size
                f.seek(pos)
                chunk_lines = f.read(read_size).split(b"\n")
                if lines:
                    # Join the chunk's trailing partial line with our leading partial line.
                    lines[0] = chunk_lines[-1] + lines[0]
                    lines = chunk_lines[:-1] + lines
                else:
                    lines = chunk_lines
                chunk_size = min(chunk_size * 2, 65536)
            decoded = [raw.decode("utf-8", errors="replace") + "\n" for raw in lines if raw.strip()]
            return decoded[-n:]
    except Exception:
        return _read_all_lines(path)[-n:]


def _same_file(f, path: Path) -> bool:
    """True when the open handle ``f`` still refers to the file at ``path``.

    Hermes logs rotate via ``RotatingFileHandler`` (default 5MB, 3 backups):
    the live file is renamed to ``agent.log.1`` and a fresh file is created
    at the original path.  A follower holding the old fd would silently go
    quiet forever.  Compare device+inode (falling back to a size-shrink
    check on platforms where inodes are unreliable, e.g. Windows).
    """
    try:
        fd_stat = os.fstat(f.fileno())
        path_stat = os.stat(path)
    except OSError:
        # Rotation window: the new file may not exist yet. Treat as rotated
        # so the caller retries the reopen.
        return False
    if (fd_stat.st_dev, fd_stat.st_ino) != (path_stat.st_dev, path_stat.st_ino):
        return False
    # Same inode but the file shrank under us (truncate-in-place rotation).
    if path_stat.st_size < f.tell():
        return False
    return True


def _follow_log(path: Path, **filters) -> None:
    """Poll a log file for new content and print matching lines.

    Survives log rotation: when the path is replaced (rename+recreate) or truncated,
    the follower reopens it from the beginning so no post-rotation line is missed.
    """
    keep = _LineFilter(**filters)
    f = open(path, "r", encoding="utf-8-sig", errors="replace")
    try:
        # Seek to end for the initial attach only; reopens after rotation start at offset 0.
        f.seek(0, 2)
        idle_polls = 0
        while True:
            line = f.readline()
            if line:
                idle_polls = 0
                if keep(line):
                    print(line, end="")
                    sys.stdout.flush()
                continue
            # Only stat when idle: rotation can't outrun an active read of the same file.
            idle_polls += 1
            if idle_polls >= 2 and not _same_file(f, path):
                try:
                    new_f = open(path, "r", encoding="utf-8-sig", errors="replace")
                except OSError:
                    time.sleep(0.3)  # mid-rotation gap: retry on the next poll
                    continue
                f.close()
                f, idle_polls = new_f, 0
                continue
            time.sleep(0.3)
    finally:
        f.close()


def _size_label(size: int) -> str:
    if size < 1024:
        return f"{size}B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f}KB"
    return f"{size / (1024 * 1024):.1f}MB"


def _age_label(mtime: datetime) -> str:
    age_s = (datetime.now() - mtime).total_seconds()
    if age_s < 60:
        return "just now"
    if age_s < 3600:
        return f"{int(age_s / 60)}m ago"
    if age_s < 86400:
        return f"{int(age_s / 3600)}h ago"
    return mtime.strftime("%Y-%m-%d")


def list_logs() -> None:
    """Print available log files with sizes (plus the root home's update logs under a profile)."""
    log_dir = get_hermes_home() / "logs"
    root_logs = [path for name in sorted(ROOT_HOME_LOGS)
                 if (path := log_file_path(name)).parent != log_dir and path.is_file()]
    if not log_dir.exists() and not root_logs:
        print(f"No logs directory at {display_hermes_home()}/logs/")
        return

    print(f"Log files in {display_hermes_home()}/logs/:\n")
    found = False
    entries = sorted(log_dir.iterdir()) if log_dir.exists() else []
    for entry in [*entries, *root_logs]:
        if entry.is_file() and entry.suffix == ".log":
            st = entry.stat()
            age_str = _age_label(datetime.fromtimestamp(st.st_mtime))
            label = entry.name if entry.parent == log_dir else f"{entry.name} (root)"
            print(f"  {label:<25} {_size_label(st.st_size):>8}   {age_str}")
            found = True

    if not found:
        print("  (no log files yet — run 'hermes chat' to generate logs)")
