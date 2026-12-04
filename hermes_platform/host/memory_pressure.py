"""Live Linux memory readings: a pressure-stall share, a cgroup's memory limit and usage, and the
memory held by whole process sessions.

Unlike the cached facts next door these change every second, so every call reads the kernel
again. Off Linux, on cgroup v1, or where a file is missing, a reader answers ``None`` (or zero
totals): callers treat that as "no reading", never as "no memory in use".
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

_CGROUP_ROOT = Path("/sys/fs/cgroup")
_PROC = Path("/proc")


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _byte_count(path: Path) -> int | None:
    """The single integer a cgroup file holds; ``None`` for ``max`` or a missing file."""
    raw = _read(path).strip()
    return int(raw) if raw.isdigit() else None


def cgroup_dir(pid: int | None = None) -> Path | None:
    """cgroup v2 directory of *pid* (this process when ``None``); ``None`` without a unified entry."""
    for line in _read(_PROC / (str(pid) if pid else "self") / "cgroup").splitlines():
        if line.startswith("0::"):
            return _CGROUP_ROOT / line[3:].strip().lstrip("/")
    return None


def cgroup_memory_limit_bytes(cgroup: Path) -> int | None:
    """``memory.max`` of *cgroup* in bytes; ``None`` when it is unlimited."""
    return _byte_count(cgroup / "memory.max")


def cgroup_memory_bytes(cgroup: Path) -> int | None:
    """Memory charged to *cgroup* and its descendants, resident plus swapped out
    (``memory.current`` + ``memory.swap.current``): under thrash most of a heavy command sits in
    swap, so resident memory alone would rank it below a small one."""
    current = _byte_count(cgroup / "memory.current")
    if current is None:
        return None
    return current + (_byte_count(cgroup / "memory.swap.current") or 0)


def stall_full_avg10(path: Path) -> float | None:
    """``full avg10`` from a pressure-stall file (``/proc/pressure/memory`` or a cgroup's
    ``memory.pressure``): percent of the last 10 s in which every non-idle task was stalled."""
    for line in _read(path).splitlines():
        kind, *pairs = line.split() or [""]
        if kind != "full":
            continue
        for key, _, value in (pair.partition("=") for pair in pairs):
            if key == "avg10":
                try:
                    return float(value)
                except ValueError:
                    return None
    return None


def session_memory_bytes(session_ids: Iterable[int]) -> dict[int, int]:
    """Resident plus swapped-out bytes of every process in each kernel session of *session_ids*,
    from one pass over ``/proc``. A command started in its own session keeps that id on every
    descendant that did not call ``setsid``, so the sum covers its whole tree without walking
    parent links."""
    totals = dict.fromkeys(session_ids, 0)
    if not totals:
        return totals
    try:
        names = os.listdir(_PROC)
    except OSError:
        return totals
    for name in names:
        if not name.isdigit():
            continue
        # ``comm`` may itself hold spaces and parentheses: the fixed fields resume after the
        # last ")", as state, ppid, pgrp, session.
        fields = _read(_PROC / name / "stat").rpartition(")")[2].split()
        if len(fields) < 4 or not fields[3].isdigit() or int(fields[3]) not in totals:
            continue
        for line in _read(_PROC / name / "status").splitlines():
            if line.startswith(("VmRSS:", "VmSwap:")):
                totals[int(fields[3])] += int(line.split()[1]) * 1024
    return totals
