"""Live Linux memory readings: the pressure-stall files (the one parser of their format, for
any resource), a cgroup's memory limit (its own, and the smallest up to the root) and usage (its
own and its siblings'), and the memory held by whole process sessions.

Unlike the cached facts next door these change every second, so every call reads the kernel
again. Off Linux, on cgroup v1, or where a file is missing, a reader answers ``None`` (or zero
totals): callers treat that as "no reading", never as "no memory in use".
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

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


def cgroup_memory_cap_bytes(cgroup: Path) -> int | None:
    """Smallest ``memory.max`` on the path from *cgroup* up to the cgroup root: a limit set on
    an ancestor caps *cgroup* just the same. ``None`` when no level is limited."""
    limits = (cgroup_memory_limit_bytes(level) for level in (cgroup, *cgroup.parents) if level.is_relative_to(_CGROUP_ROOT))
    return min((limit for limit in limits if limit is not None), default=None)


def cgroup_memory_bytes(cgroup: Path) -> int | None:
    """Memory charged to *cgroup* and its descendants, resident plus swapped out
    (``memory.current`` + ``memory.swap.current``): under thrash most of a heavy command sits in
    swap, so resident memory alone would rank it below a small one."""
    current = _byte_count(cgroup / "memory.current")
    if current is None:
        return None
    return current + (_byte_count(cgroup / "memory.swap.current") or 0)


def sibling_cgroup_memory_bytes(cgroup: Path, pattern: str) -> dict[str, int]:
    """``{name: bytes}`` (as :func:`cgroup_memory_bytes`) of the cgroups next to *cgroup* whose
    directory name matches the glob *pattern*; *cgroup* itself is left out."""
    found: dict[str, int] = {}
    for sibling in cgroup.parent.glob(pattern):
        if sibling != cgroup and (used := cgroup_memory_bytes(sibling)) is not None:
            found[sibling.name] = used
    return found


class MemoryStall(NamedTuple):
    """Cumulative microseconds stalled on memory since boot (or since the cgroup was created),
    from the ``total`` of each line of a pressure-stall file."""

    some_us: int  # at least one task was stalled
    full_us: int  # every non-idle task was stalled at once


def pressure_stall(path: Path) -> dict[str, dict[str, float]]:
    """Every ``key=value`` of the ``some`` and ``full`` lines of a pressure-stall file
    (``/proc/pressure/<resource>``, a cgroup's ``<resource>.pressure``), whose lines read
    ``full avg10=0.00 avg60=0.00 avg300=0.00 total=0``:
    ``{"some": {"avg10": 0.0, ...}, "full": {...}}``. ``{}`` when the file is missing, has no
    such line, or holds a value that is not a number: half a record is no reading."""
    lines: dict[str, dict[str, float]] = {}
    for line in _read(path).splitlines():
        kind, *pairs = line.split() or [""]
        if kind not in ("some", "full"):
            continue
        try:
            lines[kind] = {key: float(value) for key, found, value in (pair.partition("=") for pair in pairs) if found}
        except ValueError:
            return {}
    return lines


def memory_stall(path: Path) -> MemoryStall | None:
    """The stall counters of ``/proc/pressure/memory`` or of a cgroup's ``memory.pressure``;
    ``None`` when the file is missing or lacks either line."""
    lines = pressure_stall(path)
    try:
        return MemoryStall(int(lines["some"]["total"]), int(lines["full"]["total"]))
    except (KeyError, ValueError, OverflowError):  # no such line or field, or a total of nan / inf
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
