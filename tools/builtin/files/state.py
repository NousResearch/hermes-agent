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
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import os
import secrets
import stat
import threading
import time
from pathlib import Path
from typing import Callable, Iterable, Mapping, NewType, Optional

from terminal_backends.hosted_scope import current_sandbox_key, hosted_scope

Version = NewType("Version", str)
UNKNOWN = Version("")

# Bounded so long sessions cannot accumulate unbounded state.
_MAX_PATHS_PER_AGENT = 4096
_MAX_GLOBAL_WRITERS = 4096
_MAX_DRAFTS = 16
_MAX_DRAFT_CHARS = 256_000


DraftOwner = tuple[Path, str | None]


@dataclass(slots=True)
class _WriteDraft:
    draft_id: str
    version: Version
    content: str = field(repr=False)
    reviewed: bool = False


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


def version_metadata_prefix(version: Version) -> str | None:
    """Return ``dev:ino:size:mtime_ns:ctime_ns`` prefix if *version* is a host snapshot token."""
    if not version or version.startswith("mtime:"):
        return None
    parts = version.rsplit(":", 1)
    if len(parts) != 2 or len(parts[1]) != 64:
        return None
    return parts[0]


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


def _host_version_for_compat(resolved: str) -> Version | None:
    """Stat + hash *resolved* on the host for legacy module-level wrappers.

    Returns None when hosted or absent so compat callers stay host-only.
    """
    if hosted_scope() is not None:
        return None
    try:
        st0 = os.stat(resolved)
        if not stat.S_ISREG(st0.st_mode):
            return None
        fd = os.open(resolved, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
        with os.fdopen(fd, "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                return None
            digest = hashlib.file_digest(stream, "sha256").digest()
            after = os.stat(resolved)
        fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        snap = tuple(getattr(before, name) for name in fields)
        if snap == tuple(getattr(after, name) for name in fields):
            return version_from_snapshot((*snap, digest))
        return None
    except OSError:
        return None


class FileLedger:
    """Pure coordinator for per-task file views, cross-agent writer claims, and per-path locks."""

    def __init__(self) -> None:
        self._views: dict[tuple[str, str], dict[str, View]] = defaultdict(dict)
        self._drafts: dict[tuple[str, str, str, DraftOwner], _WriteDraft] = {}
        self._writers: dict[tuple[str, str], tuple[str, int, float]] = {}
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
        reader: DraftOwner | None = None,
    ) -> None:
        """Record that *task_id* read *path* at *version*.

        A narrower reread of unchanged bytes preserves an existing complete view.
        """
        s = self._scope(scope)
        now = time.time()
        with self._state_lock:
            # Only pages actually served to the draft owner count. Another session
            # can share the task's view, but cannot review a draft on its behalf.
            if complete and reader is not None:
                draft = self._drafts.get((s, task_id, path, reader))
                if draft is not None and draft.version == version:
                    draft.reviewed = True
            existing = self._views.get((s, task_id), {}).get(path)
            kept_complete = bool(complete) or (
                existing is not None
                and existing.complete
                and version != UNKNOWN
                and existing.version == version
            )
            seq = self._next_seq()
            self._put_view(s, task_id, path, View(version=version, complete=kept_complete, seq=seq, read_ts=now))

    def wrote(
        self,
        task_id: str,
        path: str,
        version: Version,
        *,
        scope: str | None = None,
    ) -> None:
        """Record a successful whole-file or vouched write: complete view + global writer claim."""
        s = self._scope(scope)
        now = time.time()
        with self._state_lock:
            seq = self._next_seq()
            self._writers[(s, path)] = (task_id, seq, now)
            _evict_oldest(self._writers, _MAX_GLOBAL_WRITERS)
            self._put_view(s, task_id, path, View(version=version, complete=True, seq=seq, read_ts=now))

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

    def retain_draft(self, task_id: str, path: str, owner: DraftOwner,
                     version: Version, content: str) -> str | None:
        """Keep at most one refused replacement per owner and path, bounded across the process."""
        key = (self._scope(None), task_id, path, owner)
        with self._state_lock:
            self._drafts.pop(key, None)
            if not version or len(content) > _MAX_DRAFT_CHARS:
                return None
            draft = _WriteDraft(secrets.token_hex(12), version, content)
            self._drafts[key] = draft
            _evict_oldest(self._drafts, _MAX_DRAFTS)
            return draft.draft_id

    def take_draft(self, task_id: str, path: str, owner: DraftOwner,
                   version: Version | None, draft_id: str) -> str | None:
        """Consume under the caller's path lock, only after a full read of the original version."""
        scope = self._scope(None)
        key = (scope, task_id, path, owner)
        with self._state_lock:
            draft = self._drafts.get(key)
            if draft is None or draft.draft_id != draft_id:
                return None
            if draft.version != version:
                del self._drafts[key]
                return None
            view = self._views.get((scope, task_id), {}).get(path)
            if not draft.reviewed or view is None or not view.complete or view.version != version:
                return None
            return self._drafts.pop(key).content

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
            views = dict(self._views.get((s, task_id), {}))
        known: dict[str, str] = {}
        for path, current in current_versions.items():
            if current is None or current == UNKNOWN:
                continue
            view = views.get(path)
            if view is not None and view.complete and view.version == current:
                sha = version_sha256(current)
                if sha is not None:
                    known[path] = sha
        return known

    def snapshot_views(
        self,
        task_id: str | None = None,
        *,
        scope: str | None = None,
    ) -> list[tuple[str, str, str, View]]:
        """Return ``[(scope, task_id, path, view), ...]`` for out-of-lock staleness sweeps."""
        with self._state_lock:
            out: list[tuple[str, str, str, View]] = []
            target_scope = self._scope(scope) if task_id is not None else scope
            for (s, tid), paths in self._views.items():
                if task_id is not None and tid != task_id:
                    continue
                if target_scope is not None and s != target_scope:
                    continue
                for path, view in paths.items():
                    out.append((s, tid, path, view))
            return out

    def drop_views_matching(
        self,
        predicate: Callable[[str, View], bool],
        *,
        task_id: str | None = None,
        scope: str | None = None,
    ) -> None:
        """Drop views for which *predicate(path, view)* is True; runs *predicate* outside the lock."""
        candidates = self.snapshot_views(task_id, scope=scope)
        stale = [(s, tid, p, v) for s, tid, p, v in candidates if predicate(p, v)]
        if not stale:
            return
        with self._state_lock:
            for s, tid, p, v in stale:
                views = self._views.get((s, tid))
                if views is not None and views.get(p) == v:
                    views.pop(p, None)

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
                return (
                    Refusal.CHANGED,
                    f"{path} was modified since you last read it "
                    "on disk (external edit or unrecorded writer). "
                    "Re-read the file before writing.",
                )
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

    def forget_task(self, task_id: str, *, scope: str | None = None) -> None:
        """Release read views and writer claims owned by *task_id*.

        When called outside a hosted scope (``scope is None`` and no sandbox is bound),
        clears every scope's entries for *task_id* so cleanup never leaks hosted keys.
        """
        bound = _current_scope_key() if scope is None else scope
        with self._state_lock:
            for key in list(self._drafts):
                if key[1] == task_id and ((scope is None and not bound) or key[0] == bound):
                    del self._drafts[key]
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
            self._drafts.clear()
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
    "version_metadata_prefix",
    "version_sha256",
    "writes_since",
]
