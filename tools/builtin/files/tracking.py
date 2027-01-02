"""Per-task read/search UX bookkeeping for the file tools.

Process-lifetime state behind read_file/search_files/write_file/patch.
Per task_id ``_read_tracker`` stores read-UX bookkeeping only: ``last_key`` /
``consecutive`` (loop detection; reset by any OTHER tool call), ``read_history``
(diagnostics), ``dedup`` (key -> file metadata; survives context compression),
``dedup_generation_reads`` (keys whose full content was served since the last
compaction boundary), ``dedup_continuations`` (key -> where a truncated read
stopped, so its stub names the ``next_offset``), ``dedup_hits`` (stub-loop
breaker), ``read_coverage`` (per resolved path: line ranges paged at one file
version), and ``not_found`` (short-TTL negative cache).

Staleness, whole-file baselines, blind-patch markers, cross-agent writer claims,
and per-path locks live in ``tools/builtin/files/state.py::FileLedger``.
"""

import contextlib
import contextvars
import hashlib
import logging
import os
from pathlib import Path
import stat
import threading
import time
from typing import Any

from agent.coding_context import project_facts_for
from agent.verification_evidence import mark_workspace_edited
from terminal_backends.hosted_scope import current_sandbox_key, hosted_scope
from terminal_backends.workspace_paths import _authoritative_workspace_root, _resolve_path_for_task
from tools.builtin.files.state import _evict_oldest, get_ledger

logger = logging.getLogger("tools.builtin.files.tool")


class _PerAgentTracker(dict):
    """``{task_id: ...}`` whose keys carry the bound hosted agent's sandbox key, so two hosted
    agents that reuse a task id never share loop counters, read history or patch failures."""

    @staticmethod
    def _key(task_id):
        sandbox = current_sandbox_key()
        return f"{sandbox}:{task_id}" if sandbox else task_id

    def __getitem__(self, task_id):
        return super().__getitem__(self._key(task_id))

    def __setitem__(self, task_id, value):
        super().__setitem__(self._key(task_id), value)

    def __contains__(self, task_id):
        return super().__contains__(self._key(task_id))

    def get(self, task_id, default=None):
        return super().get(self._key(task_id), default)

    def setdefault(self, task_id, default=None):
        return super().setdefault(self._key(task_id), default)

    def pop(self, task_id, *default):
        return super().pop(self._key(task_id), *default)


_read_tracker_lock = threading.Lock()
_read_tracker: dict = _PerAgentTracker()

# Consecutive patch failures per (task_id, resolved_path); escalates the hint
# when the model keeps failing the same file. Reset on a successful patch.
_patch_failure_lock = threading.Lock()
_patch_failure_tracker: dict = _PerAgentTracker()
_PATCH_FAILURE_PATHS_CAP = 64

_READ_HISTORY_CAP = 500
_DEDUP_CAP = 1000
_READ_COVERAGE_CAP = 1000
_NOT_FOUND_CAP = 500
_NOT_FOUND_TTL_SECONDS = 60.0
_READ_COVERAGE_RANGES_CAP = 256


def _task_data(task_id: str) -> dict:
    """Get-or-create the tracker entry for *task_id*. Lock must be held."""
    task_data = _read_tracker.setdefault(
        task_id,
        {"last_key": None, "consecutive": 0, "read_history": set()},
    )
    for key in ("dedup", "dedup_continuations", "dedup_hits", "read_coverage"):
        task_data.setdefault(key, {})
    task_data.setdefault("dedup_generation_reads", set())
    return task_data


def _record_patch_failure(task_id: str, resolved_path: str) -> int:
    """Increment and return the consecutive-failure count for this path."""
    with _patch_failure_lock:
        task_failures = _patch_failure_tracker.setdefault(task_id, {})
        if resolved_path not in task_failures:
            _evict_oldest(task_failures, _PATCH_FAILURE_PATHS_CAP - 1)
        task_failures[resolved_path] = task_failures.get(resolved_path, 0) + 1
        return task_failures[resolved_path]


def _reset_patch_failures(task_id: str, resolved_paths: list) -> None:
    """Clear consecutive-failure counts for the given paths."""
    if not resolved_paths:
        return
    with _patch_failure_lock:
        task_failures = _patch_failure_tracker.get(task_id)
        if task_failures:
            for rp in resolved_paths:
                task_failures.pop(rp, None)


def _cap_read_tracker_data(task_data: dict) -> None:
    """Enforce size caps on the per-task sub-containers. Call with ``_read_tracker_lock`` held."""
    for key, cap in (
        ("read_history", _READ_HISTORY_CAP),
        ("dedup", _DEDUP_CAP),
        ("dedup_hits", _DEDUP_CAP),
        ("dedup_generation_reads", _DEDUP_CAP),
        ("read_coverage", _READ_COVERAGE_CAP),
        ("not_found", _NOT_FOUND_CAP),
    ):
        container = task_data.get(key)
        if container is not None and len(container) > cap:
            _evict_oldest(container, cap)
    # Continuations are trimmed to the keys ``dedup`` still holds, never FIFO on their
    # own: a write leaves a stale one behind and a re-read keeps its old position, so
    # independent eviction could drop the hint of a read that still stubs.
    conts, dedup = task_data.get("dedup_continuations"), task_data.get("dedup") or {}
    if conts and len(conts) > _DEDUP_CAP:
        for key in [k for k in conts if k not in dedup]:
            del conts[key]


def _resolved_or_none(filepath: str, task_id: str) -> str | None:
    try:
        return str(_resolve_path_for_task(filepath, task_id))
    except (OSError, ValueError):
        return None


def _pop_not_found(op: str, resolved_str: str, task_id: str) -> None:
    """Drop the negative-cache entry for *(op, resolved_str)*. Lock must be held."""
    task_data = _read_tracker.get(task_id)
    nf = task_data.get("not_found") if task_data else None
    if nf:
        nf.pop((op, resolved_str), None)


def _check_not_found_cache(op: str, resolved_str: str, task_id: str) -> str | None:
    """Return cached not-found JSON for *(op, resolved_str)* if still fresh."""
    with _read_tracker_lock:
        task_data = _read_tracker.get(task_id)
        entry = (task_data.get("not_found") or {}).get((op, resolved_str)) if task_data else None
        if entry is None:
            return None
        ts, cached_json = entry
        if time.monotonic() - ts > _NOT_FOUND_TTL_SECONDS:
            _pop_not_found(op, resolved_str, task_id)
            return None
    if not _on_host(resolved_str) or os.path.exists(resolved_str):
        with _read_tracker_lock:
            _pop_not_found(op, resolved_str, task_id)
        return None
    return cached_json


def _record_not_found(op: str, resolved_str: str, task_id: str, error_json: str) -> None:
    """Cache a not-found error so the next *op* call for *resolved_str* skips I/O."""
    with _read_tracker_lock:
        task_data = _task_data(task_id)
        task_data.setdefault("not_found", {})[(op, resolved_str)] = (time.monotonic(), error_json)
        _cap_read_tracker_data(task_data)


_programmatic_read: contextvars.ContextVar[bool] = contextvars.ContextVar("programmatic_file_read", default=False)


@contextlib.contextmanager
def programmatic_file_read():
    token = _programmatic_read.set(True)
    try:
        yield
    finally:
        _programmatic_read.reset(token)


def is_programmatic_read() -> bool:
    """True while an ``execute_code`` cell's tool call runs: its result is consumed by code."""
    return _programmatic_read.get()


def _dedup_lookup(task_id: str, dedup_key: tuple) -> tuple[dict, tuple | None, bool]:
    """``(task_data, cached_version, stub_eligible)`` for a read."""
    with _read_tracker_lock:
        task_data = _task_data(task_id)
        return (
            task_data,
            task_data["dedup"].get(dedup_key),
            dedup_key in task_data["dedup_generation_reads"] and not _programmatic_read.get(),
        )


def _note_read_served(task_data: dict, dedup_key: tuple, path: str, offset: int, limit: int,
                      content: str | None = None, continuation: dict | None = None) -> tuple[int, dict]:
    """Record that a read's content was served; returns ``(consecutive count, dedup map)``.
    The loop key includes the served text, so a region whose content changed between reads is not a repeat."""
    if _programmatic_read.get():
        return 1, {}
    task_data["dedup_hits"].pop(dedup_key, None)
    task_data["dedup_generation_reads"].add(dedup_key)
    if continuation:
        task_data["dedup_continuations"][dedup_key] = continuation
    else:
        task_data["dedup_continuations"].pop(dedup_key, None)
    return _bump_consecutive(task_data, ("read", path, offset, limit, hash(content))), task_data["dedup"]


def _bump_consecutive(task_data: dict, key: tuple) -> int:
    """Update last_key/consecutive for *key* and return the new count. Lock must be held."""
    if _programmatic_read.get():
        return 1
    if task_data["last_key"] == key:
        task_data["consecutive"] += 1
    else:
        task_data["last_key"] = key
        task_data["consecutive"] = 1
    return task_data["consecutive"]


def reset_file_dedup(task_id: str | None = None):
    """Advance the read-dedup generation after context compression.

    Preserves ``dedup`` metadata and every ledger view. A view whose file changed since is what
    makes the next patch warn and write_file refuse; dropping it here would silence that patch.
    Only what earlier turns saw stops allowing whole-file writes (``FileLedger.history_dropped``).
    """
    if task_id:
        get_ledger().history_dropped(task_id)
    with _read_tracker_lock:
        if task_id:
            targets = [_read_tracker[task_id]] if _read_tracker.get(task_id) else []
        else:
            targets = list(_read_tracker.values())
        for task_data in targets:
            # Reads and searches may need to recover results removed by compaction.
            task_data["last_key"] = None
            task_data["consecutive"] = 0
            if "dedup_hits" in task_data:
                task_data["dedup_hits"].clear()
            task_data.setdefault("dedup_generation_reads", set()).clear()


def notify_other_tool_call(task_id: str = "default"):
    """Reset consecutive read/search counters and negative caches on any other tool call."""
    with _read_tracker_lock:
        task_data = _read_tracker.get(task_id)
        if task_data:
            task_data["last_key"] = None
            task_data["consecutive"] = 0
            for key in ("dedup_hits", "not_found"):
                if task_data.get(key):
                    task_data[key].clear()


def _invalidate_dedup_for_path(filepath: str, task_id: str) -> None:
    """Evict every dedup and not-found entry for *filepath* so the next read is fresh."""
    resolved = _resolved_or_none(filepath, task_id)
    if resolved is None:
        return
    with _read_tracker_lock:
        task_data = _read_tracker.get(task_id)
        if task_data is None:
            return
        dedup = task_data.get("dedup")
        if dedup:
            for k in [k for k in dedup if k[0] == resolved]:
                del dedup[k]
        _pop_not_found("read", resolved, task_id)
        _pop_not_found("search", resolved, task_id)


def _on_host(resolved: str) -> bool:
    """Whether *resolved* names a file on this host (false under a hosted sandbox scope)."""
    return hosted_scope() is None


def _file_metadata(resolved: str) -> tuple | None:
    if not _on_host(resolved):
        return None
    try:
        st = os.stat(resolved)
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns
    except OSError:
        return None


# Two writes this close together can carry the same timestamps: some filesystems count in steps of 2 s.
_FILE_CLOCK_STEP_NS = 2_000_000_000


def _dedup_version(snapshot: tuple) -> tuple:
    """What a later read must match to be "unchanged": the metadata, and the digest too when the file had just
    been written, because another write in the same clock step would not move the metadata."""
    settled = time.time_ns() - max(snapshot[3], snapshot[4]) > _FILE_CLOCK_STEP_NS
    return snapshot[:-1] if settled else snapshot


def _is_unchanged(resolved: str, cached: tuple | None, metadata: tuple | None) -> bool:
    if cached is None or metadata is None:
        return False
    return cached == metadata or (cached[:-1] == metadata and _file_version(resolved) == cached)


def _file_version(resolved: str) -> tuple | None:
    """Byte snapshot tuple ``(dev, ino, size, mtime_ns, ctime_ns, sha256_bytes)`` on the host.

    The metadata half must stay comparable with :func:`_file_metadata` (which reads ``os.stat``
    only), so ``ctime_ns`` is taken from the path-based ``stat`` rather than the handle-based
    ``fstat``. Requiring the two to agree made this function return ``None`` for every file that had
    been written earlier in the session on Windows: ``os.fstat`` reports the NTFS change time while
    ``os.stat`` reports the creation time, and for a file modified after creation the two differ by
    milliseconds forever. A ``None`` version reads to the write guard as "only a partial view was
    read", which refused every overwrite of an existing file however completely it had been read.

    Content changes are still covered by the digest, so dropping the fstat/stat ctime equality does
    not weaken the snapshot: a same-size, mtime-restored rewrite yields a different digest.
    """
    if not _on_host(resolved):
        return None
    try:
        if not stat.S_ISREG(os.stat(resolved).st_mode):
            return None
        fd = os.open(resolved, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
        with os.fdopen(fd, "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                return None
            digest = hashlib.file_digest(stream, "sha256").digest()
            after = os.stat(resolved)
        # st_ctime_ns is deliberately NOT part of the fstat/stat equality check: the two sources
        # disagree by construction on Windows (change time vs creation time). Take stat's value, the
        # one ``_file_metadata`` uses, so the tuples stay field-by-field comparable.
        fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns")
        version = tuple(getattr(before, name) for name in fields)
        if version != tuple(getattr(after, name) for name in fields):
            return None
        return (*version, after.st_ctime_ns, digest)
    except OSError:
        return None


def _note_read_coverage(
    task_data: dict,
    resolved: str,
    version: tuple,
    start: int,
    end: int,
    total_lines,
    redacted: bool,
) -> tuple[bool, bool]:
    """Merge page ``start..end`` into this task's coverage of *resolved* at *version*.

    Returns ``(complete, redacted_any)``. Lock must be held.
    """
    coverage = task_data.setdefault("read_coverage", {})
    entry: dict[str, Any] | None = coverage.get(resolved)
    if entry is None or entry["version"] != version or len(entry["ranges"]) > _READ_COVERAGE_RANGES_CAP:
        entry = {"version": version, "ranges": [], "redacted": False}
        coverage[resolved] = entry
    entry["redacted"] = bool(entry["redacted"] or redacted)
    existing_ranges: list[tuple[int, int]] = list(entry["ranges"])
    merged: list[tuple[int, int]] = []
    for s, e in sorted(existing_ranges + [(start, end)]):
        if merged and s <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    entry["ranges"] = merged
    complete = (
        isinstance(total_lines, int)
        and total_lines > 0
        and merged[0][0] <= 1
        and merged[0][1] >= total_lines
    )
    return complete, bool(entry["redacted"])


def _mark_verification_stale(
    task_id: str,
    resolved_paths: list[str],
    session_id: str | None = None,
) -> None:
    """Best-effort note that successful edits made prior verification stale."""
    paths = [p for p in resolved_paths if p]
    if not paths or not _on_host(paths[0]):
        return
    try:
        parents = [str(Path(p).parent) for p in paths]
        cwd = (
            next((c for c in parents if project_facts_for(c)), None)
            or _authoritative_workspace_root(task_id)
            or parents[0]
        )
        mark_workspace_edited(session_id=session_id or task_id, cwd=cwd, paths=paths)
    except Exception:
        logger.debug("verification stale marker failed", exc_info=True)
