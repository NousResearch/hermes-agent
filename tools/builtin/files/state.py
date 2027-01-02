"""Per-task and cross-agent file version ledger.

One pure ``FileLedger`` tracks what each task has read or written on a path,
plus per-path locks keyed by ``(scope, path)``. ``FileLedger`` never calls
``os.stat`` or reads ``os.environ``; callers at the I/O boundary mint opaque
``Version`` tokens from bytes they read or wrote and pass them in.

``HERMES_DISABLE_FILE_STATE_GUARD=1`` disables refusal and warning decisions at
the boundary while keeping recording semantics clean.
"""

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
import hashlib
import os
import stat
import threading
import time
from pathlib import Path
from typing import Iterable, Mapping, NewType, Optional

from terminal_backends.hosted_scope import current_sandbox_key, hosted_scope

Version = NewType("Version", str)
UNKNOWN = Version("")

# Bounded so long sessions cannot accumulate unbounded state.
_MAX_PATHS_PER_AGENT = 4096
_MAX_GLOBAL_WRITERS = 4096


class Refusal(Enum):
    SIBLING_WROTE = "sibling_wrote"
    CHANGED = "changed"
    PARTIAL = "partial_view"
    UNSEEN = "never_read"
    BLIND_PATCH = "blind_patch"


@dataclass(frozen=True, slots=True)
class View:
    version: Version
    complete: bool
    seq: int
    read_ts: float
    blind_patch: bool = False


def version_from_snapshot(snapshot: tuple) -> Version:
    """Encode ``(dev, ino, size, mtime_ns, ctime_ns, sha256_bytes)`` as an opaque Version."""
    dev, ino, size, mtime_ns, ctime_ns, digest = snapshot
    sha_hex = digest.hex() if isinstance(digest, (bytes, bytearray)) else str(digest)
    return Version(f"{dev}:{ino}:{size}:{mtime_ns}:{ctime_ns}:{sha_hex}")


def version_sha256(version: Version) -> str | None:
    """Return the trailing sha256 hex digest of a snapshot Version, else None."""
    if not version or version.startswith("mtime:"):
        return None
    parts = version.rsplit(":", 1)
    if len(parts) == 2 and len(parts[1]) == 64:
        return parts[1]
    return None


def guard_disabled() -> bool:
    """True when the user switched the read-before-write guard off."""
    return os.environ.get("HERMES_DISABLE_FILE_STATE_GUARD", "").strip() == "1"


def _fmt_ts(ts: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(ts))


def _evict_oldest(container, cap: int) -> None:
    """Pop entries until *container* is within *cap*."""
    for _ in range(len(container) - cap):
        try:
            if isinstance(container, set):
                container.pop()
            else:
                container.pop(next(iter(container)))
        except (StopIteration, KeyError):
            break


def _current_scope_key() -> str:
    return current_sandbox_key() or ""


_VERSION_FIELDS = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
_HANDLE_BIND_FIELDS = ("st_dev", "st_ino", "st_size", "st_mtime_ns")


def _host_version_for_compat(resolved: str) -> Version | None:
    """Stat + hash *resolved* on the host for legacy module-level wrappers.

    Returns None when hosted or absent so compat callers stay host-only.
    """
    if hosted_scope() is not None:
        return None
    # Same rule as tracking._file_version (#126622): metadata from path os.stat on both
    # sides; the handle is bound on every field except ctime, which os.stat and os.fstat
    # report differently on Windows with Python 3.12+.
    try:
        before = os.stat(resolved)
        if not stat.S_ISREG(before.st_mode):
            return None
        fd = os.open(resolved, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
        with os.fdopen(fd, "rb") as stream:
            handle = os.fstat(stream.fileno())
            if not stat.S_ISREG(handle.st_mode):
                return None
            if any(getattr(handle, name) != getattr(before, name) for name in _HANDLE_BIND_FIELDS):
                return None
            digest = hashlib.file_digest(stream, "sha256").digest()
        after = os.stat(resolved)
        snap = tuple(getattr(before, name) for name in _VERSION_FIELDS)
        if snap == tuple(getattr(after, name) for name in _VERSION_FIELDS):
            return version_from_snapshot((*snap, digest))
        return None
    except OSError:
        return None


class FileLedger:
    """Pure coordinator for per-task file views, cross-agent writer claims, and per-path locks."""

    def __init__(self) -> None:
        self._views: dict[tuple[str, str], dict[str, View]] = defaultdict(dict)
        self._writers: dict[tuple[str, str], tuple[str, int, float]] = {}
        # Versions seen in full in earlier turns of the same chat. They only ever allow a whole-file write.
        self._carried: dict[tuple[str, str], dict[str, Version]] = {}
        self._not_carried: dict[tuple[str, str], set[str]] = {}  # seen before the chat dropped history this turn
        self._seq = 0
        self._path_locks: dict[tuple[str, str], threading.Lock] = {}
        self._path_lock_users: dict[tuple[str, str], int] = {}
        self._meta_lock = threading.Lock()
        self._state_lock = threading.Lock()

    @staticmethod
    def _scope(scope: str | None) -> str:
        return _current_scope_key() if scope is None else scope

    @contextmanager
    def lock(self, resolved: str, *, scope: str | None = None):
        """Per-``(scope, path)`` lock; dropped once the last holder/waiter exits."""
        key = (self._scope(scope), resolved)
        with self._meta_lock:
            lock = self._path_locks.setdefault(key, threading.Lock())
            self._path_lock_users[key] = self._path_lock_users.get(key, 0) + 1
        lock.acquire()
        try:
            yield
        finally:
            lock.release()
            with self._meta_lock:
                users = self._path_lock_users[key] - 1
                if users:
                    self._path_lock_users[key] = users
                else:
                    self._path_lock_users.pop(key, None)
                    self._path_locks.pop(key, None)

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _put_view(self, scope: str, task_id: str, path: str, view: View) -> None:
        agent_views = self._views[(scope, task_id)]
        agent_views[path] = view
        _evict_oldest(agent_views, _MAX_PATHS_PER_AGENT)

    def saw(
        self,
        task_id: str,
        path: str,
        version: Version,
        *,
        complete: bool,
        scope: str | None = None,
    ) -> None:
        """Record that *task_id* read *path* at *version*.

        A narrower reread of unchanged bytes preserves an existing complete view.
        """
        s = self._scope(scope)
        now = time.time()
        with self._state_lock:
            existing = self._views.get((s, task_id), {}).get(path)
            kept_complete = bool(complete) or (
                existing is not None
                and existing.complete
                and version != UNKNOWN
                and existing.version == version
            )
            seq = self._next_seq()
            self._put_view(s, task_id, path, View(version=version, complete=kept_complete, seq=seq, read_ts=now))
            if complete:
                self._not_carried.get((s, task_id), set()).discard(path)

    def wrote(
        self,
        task_id: str,
        path: str,
        version: Version,
        *,
        scope: str | None = None,
        patched: bool = False,
    ) -> None:
        """Record a successful whole-file or vouched write: complete view + global writer claim.

        A *patched* file known only from an earlier turn stays known that way, so dropping history forgets it.
        """
        s = self._scope(scope)
        now = time.time()
        with self._state_lock:
            seq = self._next_seq()
            self._writers[(s, path)] = (task_id, seq, now)
            _evict_oldest(self._writers, _MAX_GLOBAL_WRITERS)
            existing = self._views.get((s, task_id), {}).get(path)
            carried = self._carried.get((s, task_id), {})
            inherited = patched and path in carried and not (existing and existing.complete)
            if inherited:
                carried[path] = version
            elif not patched:
                self._not_carried.get((s, task_id), set()).discard(path)
            self._put_view(s, task_id, path, View(
                version=version, complete=not inherited, seq=seq, read_ts=now, blind_patch=inherited))

    def note_blind_patch(
        self,
        task_id: str,
        path: str,
        version: Version,
        *,
        scope: str | None = None,
    ) -> None:
        """Record a patch made without a full-content baseline: writer claim + incomplete blind view."""
        s = self._scope(scope)
        now = time.time()
        with self._state_lock:
            seq = self._next_seq()
            self._writers[(s, path)] = (task_id, seq, now)
            _evict_oldest(self._writers, _MAX_GLOBAL_WRITERS)
            self._put_view(
                s,
                task_id,
                path,
                View(version=version, complete=False, seq=seq, read_ts=now, blind_patch=True),
            )

    def invalidate(self, task_id: str, path: str, *, scope: str | None = None) -> None:
        """Drop *task_id*'s view of *path* (for example, after a failed write)."""
        s = self._scope(scope)
        with self._state_lock:
            views = self._views.get((s, task_id))
            if views is not None:
                views.pop(path, None)

    def view_of(self, task_id: str, path: str, *, scope: str | None = None) -> View | None:
        s = self._scope(scope)
        with self._state_lock:
            return self._views.get((s, task_id), {}).get(path)

    def has_complete_view(
        self,
        task_id: str,
        path: str,
        current_version: Version | None,
        *,
        scope: str | None = None,
    ) -> bool:
        if current_version is None or current_version == UNKNOWN:
            return False
        view = self.view_of(task_id, path, scope=scope)
        return view is not None and view.complete and view.version == current_version

    def known_sha256(
        self,
        task_id: str,
        current_versions: Mapping[str, Version | None],
        *,
        scope: str | None = None,
    ) -> dict[str, str]:
        """``{path: sha256_hex}`` for each path whose complete view matches *current_versions*."""
        s = self._scope(scope)
        with self._state_lock:
            versions = dict(self._carried.get((s, task_id), {}))
            versions.update({p: v.version for p, v in self._views.get((s, task_id), {}).items() if v.complete})
        known: dict[str, str] = {}
        for path, current in current_versions.items():
            if current is None or current == UNKNOWN:
                continue
            if versions.get(path) == current:
                sha = version_sha256(current)
                if sha is not None:
                    known[path] = sha
        return known

    def decide(
        self,
        task_id: str,
        path: str,
        current_version: Version | None,
        *,
        whole_file: bool,
        scope: str | None = None,
    ) -> tuple[Refusal, str] | None:
        """Return ``(Refusal, model_message)`` if the edit is stale or unread, else ``None``.

        Returns ``None`` whenever *current_version* is ``None`` (net-new file) or
        ``UNKNOWN`` (backend cannot fingerprint yet).
        """
        if current_version is None or current_version == UNKNOWN:
            return None
        s = self._scope(scope)
        with self._state_lock:
            view = self._views.get((s, task_id), {}).get(path)
            writer = self._writers.get((s, path))
            carried = self._carried.get((s, task_id), {}).get(path)
        if whole_file and carried == current_version:
            return None
        changed = (
            Refusal.CHANGED,
            f"{path} was modified since you last read it "
            "on disk (external edit or unrecorded writer). "
            "Re-read the file before writing.",
        )

        if writer is not None:
            writer_tid, writer_seq, writer_ts = writer
            if writer_tid != task_id:
                if view is None:
                    return (
                        Refusal.SIBLING_WROTE,
                        f"{path} was modified by sibling subagent "
                        f"{writer_tid!r} but this agent never read it. "
                        "Read the file before writing to avoid overwriting "
                        "the sibling's changes.",
                    )
                if writer_seq > view.seq:
                    return (
                        Refusal.SIBLING_WROTE,
                        f"{path} was modified by sibling subagent "
                        f"{writer_tid!r} at {_fmt_ts(writer_ts)} — after "
                        f"this agent's last read at {_fmt_ts(view.read_ts)}. "
                        "Re-read the file before writing.",
                    )

        if view is not None:
            if view.version != UNKNOWN and view.version != current_version:
                return changed
            if whole_file and view.blind_patch:
                return (
                    Refusal.BLIND_PATCH,
                    "Your patch changed this file without a full view of its current content. "
                    "Read the current file in full before a whole-file overwrite, or continue "
                    "with targeted patches.",
                )
            if not view.complete and (whole_file or not view.blind_patch):
                return (
                    Refusal.PARTIAL,
                    f"{path} was last read with offset/limit pagination "
                    "(partial view). Read the remaining pages, or use patch, "
                    "before overwriting it.",
                )
            return None

        if whole_file and carried is not None:
            return changed
        if whole_file:
            return (
                Refusal.UNSEEN,
                f"{path} exists but this task has not seen its full current content "
                "(never read, patched without a prior full read, or only a redacted/partial view). "
                "Read the file — every page of it, if it needs offset/limit — or use patch for a "
                "targeted edit; a stale conversation copy must not overwrite the current disk content.",
            )
        return None

    def known_reads(self, task_id: str, *, scope: str | None = None) -> list[str]:
        s = self._scope(scope)
        with self._state_lock:
            return list(self._views.get((s, task_id), {}).keys())

    def writes_since(
        self,
        exclude_task_id: str,
        since_ts: float,
        paths: Iterable[str],
        *,
        scope: str | None = None,
    ) -> dict[str, list[str]]:
        s = self._scope(scope)
        paths_set = set(paths)
        out: dict[str, list[str]] = defaultdict(list)
        with self._state_lock:
            for (writer_scope, p), (writer_tid, _seq, ts) in self._writers.items():
                if writer_scope == s and writer_tid != exclude_task_id and ts >= since_ts and p in paths_set:
                    out[writer_tid].append(p)
        return dict(out)

    def history_dropped(self, task_id: str) -> None:
        """The chat lost earlier messages (compaction, undo, retry): what it saw before no longer lets a
        later turn overwrite a file it cannot see any more."""
        with self._state_lock:
            for key in [k for k in self._carried if k[1] == task_id]:
                del self._carried[key]
            for key in [k for k in self._views if k[1] == task_id]:
                self._not_carried.setdefault(key, set()).update(self._views[key])

    def forget_task(self, task_id: str, *, scope: str | None = None, next_turn_reuses_id: bool = False) -> None:
        """Release read views and writer claims owned by *task_id*.

        *next_turn_reuses_id* carries the versions it saw in full over to the chat's next turn.

        When called outside a hosted scope (``scope is None`` and no sandbox is bound),
        clears every scope's entries for *task_id* so cleanup never leaks hosted keys.
        """
        bound = _current_scope_key() if scope is None else scope
        with self._state_lock:
            for key in [k for k in {*self._views, *self._carried}
                        if k[1] == task_id and (k[0] == bound or (scope is None and not bound))]:
                dropped = self._not_carried.pop(key, set())
                carried = self._carried.pop(key, {})
                if next_turn_reuses_id:
                    carried.update({path: view.version for path, view in self._views.get(key, {}).items()
                                    if view.complete and view.version != UNKNOWN and path not in dropped})
                    _evict_oldest(carried, _MAX_PATHS_PER_AGENT)
                    if carried:
                        self._carried[key] = carried
            if scope is not None or bound:
                self._views.pop((bound, task_id), None)
                for key in [k for k, (wt, _s, _t) in self._writers.items() if k[0] == bound and wt == task_id]:
                    del self._writers[key]
            else:
                for key in [k for k in self._views if k[1] == task_id]:
                    del self._views[key]
                for key in [k for k, (wt, _s, _t) in self._writers.items() if wt == task_id]:
                    del self._writers[key]

    def clear(self) -> None:
        """Reset all state. Intended for tests only."""
        with self._state_lock:
            self._views.clear()
            self._carried.clear()
            self._not_carried.clear()
            self._writers.clear()
            self._seq = 0
        with self._meta_lock:
            self._path_locks.clear()
            self._path_lock_users.clear()

    # ── Compatibility methods (delegating to the pure ledger) ───────────────

    def lock_path(self, resolved: str):
        return self.lock(resolved)

    def record_read(
        self,
        task_id: str,
        resolved: str,
        *,
        partial: bool = False,
        mtime: Optional[float] = None,
        version: Optional[Version] = None,
    ) -> None:
        if guard_disabled():
            return
        if version is None:
            version = Version(f"mtime:{float(mtime)}") if mtime is not None else _host_version_for_compat(resolved)
        if version is None:
            return
        self.saw(task_id, resolved, version, complete=not partial)

    def note_write(
        self,
        task_id: str,
        resolved: str,
        *,
        mtime: Optional[float] = None,
        version: Optional[Version] = None,
    ) -> None:
        if guard_disabled():
            return
        if version is None:
            version = Version(f"mtime:{float(mtime)}") if mtime is not None else _host_version_for_compat(resolved)
        if version is None:
            return
        self.wrote(task_id, resolved, version)

    def check_stale(
        self,
        task_id: str,
        resolved: str,
        *,
        current_version: Optional[Version] = None,
    ) -> Optional[str]:
        if guard_disabled():
            return None
        now_ver = _host_version_for_compat(resolved) if current_version is None else current_version
        verdict = self.decide(task_id, resolved, now_ver, whole_file=False)
        return verdict[1] if verdict is not None else None


FileStateRegistry = FileLedger

_ledger = FileLedger()


def get_ledger() -> FileLedger:
    return _ledger


def get_registry() -> FileLedger:
    return _ledger


@contextmanager
def use_ledger(ledger: FileLedger):
    """Temporarily swap the process-wide ledger (for isolated tests)."""
    global _ledger
    previous = _ledger
    _ledger = ledger
    try:
        yield ledger
    finally:
        _ledger = previous


# Module-level wrappers used by agent/subagents/child_run.py and tests.
def record_read(task_id: str, resolved_or_path: str | Path, *, partial: bool = False) -> None:
    _ledger.record_read(task_id, str(resolved_or_path), partial=partial)


def note_write(task_id: str, resolved_or_path: str | Path) -> None:
    _ledger.note_write(task_id, str(resolved_or_path))


def check_stale(task_id: str, resolved_or_path: str | Path) -> Optional[str]:
    return _ledger.check_stale(task_id, str(resolved_or_path))


def lock_path(resolved_or_path: str | Path):
    return _ledger.lock(str(resolved_or_path))


def writes_since(exclude_task_id: str, since_ts: float, paths: Iterable[str | Path]) -> dict[str, list[str]]:
    if guard_disabled():
        return {}
    return _ledger.writes_since(exclude_task_id, since_ts, [str(p) for p in paths])


def known_reads(task_id: str) -> list[str]:
    if guard_disabled():
        return []
    return _ledger.known_reads(task_id)


__all__ = [
    "UNKNOWN",
    "FileLedger",
    "FileStateRegistry",
    "Refusal",
    "Version",
    "View",
    "check_stale",
    "get_ledger",
    "get_registry",
    "guard_disabled",
    "known_reads",
    "lock_path",
    "note_write",
    "record_read",
    "use_ledger",
    "version_from_snapshot",
    "version_sha256",
    "writes_since",
]
