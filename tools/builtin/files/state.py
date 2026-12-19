"""Per-task and cross-agent file version ledger.

One pure ``FileLedger`` tracks what each task has read or written on a path,
plus per-path locks keyed by ``(scope, target_id, path)``. ``FileLedger`` never
calls ``os.stat`` or reads ``os.environ``; callers at the I/O boundary mint
opaque ``Version`` tokens from bytes they read or wrote and pass them in.

``target_id`` defaults to ``""`` for local/unbound execution so local keys stay
unchanged. Remote targets bind a hub-assigned enrolled identity (``device:<id>``
or ``ssh:<id>``) — never a ``task_id`` and never an untrusted descriptor string.

``HERMES_DISABLE_FILE_STATE_GUARD=1`` disables refusal and warning decisions at
the boundary while keeping recording semantics clean.
"""

from collections import defaultdict
from contextlib import contextmanager
import contextvars
from dataclasses import dataclass
from enum import Enum
import hashlib
import logging
import os
import re
import stat
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, NewType, Optional

from terminal_backends.hosted_scope import current_sandbox_key, hosted_scope

logger = logging.getLogger(__name__)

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


def version_metadata_prefix(version: Version) -> str | None:
    """Return ``dev:ino:size:mtime_ns:ctime_ns`` prefix if *version* is a host snapshot token."""
    if not version or version.startswith(("mtime:", "remote:")):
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


_target_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("file_ledger_target_id", default="")
_task_targets_lock = threading.Lock()
_task_targets: dict[str, tuple[str, bool]] = {}
_TARGET_ID_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")


def is_valid_enrolled_target_id(value: object) -> bool:
    """True for a non-empty hub-assigned ``device:<id>`` or ``ssh:<id>`` identifier."""
    if not isinstance(value, str) or _TARGET_ID_CTRL_RE.search(value):
        return False
    prefix, sep, rest = value.partition(":")
    return sep == ":" and prefix in ("device", "ssh") and bool(rest.strip()) and rest == rest.strip()


def current_target_id() -> str:
    """Active ContextVar target id for file ledger scoping (``""`` locally)."""
    return _target_id_var.get()


def _current_target_key() -> str:
    return _target_id_var.get()


@contextmanager
def bind_target_id(target_id: str | None):
    """Bind *target_id* (``""`` or ``None`` for local) on the current execution context."""
    value = str(target_id) if isinstance(target_id, str) and target_id else ""
    token = _target_id_var.set(value)
    try:
        yield
    finally:
        _target_id_var.reset(token)


def set_task_target(task_key: str, target_id: str, *, windows: bool = False) -> None:
    """Bind *task_key* to a hub-assigned ``enrolled_target_id`` (``device:<id>`` or ``ssh:<id>``)."""
    if not task_key:
        return
    if not is_valid_enrolled_target_id(target_id):
        raise ValueError(f"Invalid enrolled_target_id {target_id!r}; expected 'device:<id>' or 'ssh:<id>'.")
    with _task_targets_lock:
        _task_targets[task_key] = (target_id, bool(windows))


def clear_task_target(task_key: str | None = None) -> None:
    """Remove *task_key*'s target binding (or all bindings when ``task_key is None``)."""
    with _task_targets_lock:
        if task_key is None:
            _task_targets.clear()
        else:
            _task_targets.pop(task_key, None)


def get_task_target(task_key: str) -> tuple[str, bool]:
    """Return ``(target_id, is_windows)`` registered for *task_key*, or ``("", False)``."""
    with _task_targets_lock:
        return _task_targets.get(task_key, ("", False))


def _lookup_task_target(task_id: str) -> tuple[str, bool]:
    with _task_targets_lock:
        if not _task_targets:
            return "", False
    qualified: str | None = None
    try:
        from tools.terminal_tool import _qualify_task_key  # health: allow PLC0415 -- avoids cycle with terminal_tool and keeps state.py import-light
        candidate = _qualify_task_key(task_id)
        if isinstance(candidate, str) and candidate and candidate != task_id:
            qualified = candidate
    except Exception:
        logger.debug("Could not qualify task_id %r for target lookup", task_id, exc_info=True)
    with _task_targets_lock:
        if qualified is not None and (entry := _task_targets.get(qualified)) is not None:
            return entry
        return _task_targets.get(task_id, ("", False))


def _loaded_device_binding() -> Any:
    binding = sys.modules.get("tools.user_device.binding")
    if binding is not None:
        return binding
    routes_mod = sys.modules.get("tools.user_device.routes")
    if routes_mod is not None and getattr(routes_mod, "_env_routes", None):
        from tools.user_device import binding as loaded  # health: allow PLC0415 -- avoids cycle with user_device.binding and keeps state.py import-light
        return loaded
    return None


def _resolve_device_target(task_id: str | None, is_windows: bool) -> tuple[str, bool]:
    binding = _loaded_device_binding()
    if binding is None:
        return "", is_windows
    try:
        mid = binding.current_machine_id()
        if isinstance(mid, str) and is_valid_enrolled_target_id(f"ssh:{mid.strip()}"):
            return f"ssh:{mid.strip()}", is_windows
        if isinstance(task_id, str) and task_id:
            route = binding.env_route_for_task(task_id)
            if route is not None:
                desc = getattr(route, "descriptor", None)
                if isinstance(desc, Mapping) and desc.get("os") == "windows":
                    is_windows = True
                enrolled = getattr(route, "enrolled_target_id", None)
                if isinstance(enrolled, str) and is_valid_enrolled_target_id(enrolled):
                    return enrolled, is_windows
    except Exception:
        logger.debug("target_id resolution skipped for task %r", task_id, exc_info=True)
    return "", is_windows


def resolve_target_for_task(task_id: str | None = None, file_ops: Any = None) -> tuple[str, bool]:
    """Resolve ``(target_id, is_windows)`` from hub-assigned bindings only.

    Never derives ``target_id`` from ``task_id`` or an untrusted worker descriptor string.
    Returns ``("", is_windows)`` for local/unbound execution.
    """
    env = getattr(file_ops, "env", None) if file_ops is not None else None
    is_windows = getattr(env, "uses_windows_native_paths", False) is True
    task_target, task_win = _lookup_task_target(task_id) if isinstance(task_id, str) and task_id else ("", False)
    is_windows = is_windows or task_win
    if bound := _target_id_var.get():
        return bound, is_windows
    if task_target:
        return task_target, is_windows
    return _resolve_device_target(task_id, is_windows)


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
        self._views: dict[tuple[str, str, str], dict[str, View]] = defaultdict(dict)
        self._writers: dict[tuple[str, str, str], tuple[str, int, float]] = {}
        self._seq = 0
        self._path_locks: dict[tuple[str, str, str], threading.Lock] = {}
        self._path_lock_users: dict[tuple[str, str, str], int] = {}
        self._meta_lock = threading.Lock()
        self._state_lock = threading.Lock()

    @staticmethod
    def _scope(scope: str | None) -> str:
        return _current_scope_key() if scope is None else scope

    @staticmethod
    def _target(target_id: str | None) -> str:
        return _current_target_key() if target_id is None else target_id

    @contextmanager
    def lock(self, resolved: str, *, scope: str | None = None, target_id: str | None = None):
        """Per-``(scope, target_id, path)`` lock; dropped once the last holder/waiter exits."""
        key = (self._scope(scope), self._target(target_id), resolved)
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

    def _put_view(self, scope: str, target_id: str, task_id: str, path: str, view: View) -> None:
        agent_views = self._views[(scope, target_id, task_id)]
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
        target_id: str | None = None,
    ) -> None:
        """Record that *task_id* read *path* at *version*.

        A narrower reread of unchanged bytes preserves an existing complete view.
        """
        s, t = self._scope(scope), self._target(target_id)
        now = time.time()
        with self._state_lock:
            existing = self._views.get((s, t, task_id), {}).get(path)
            kept_complete = bool(complete) or (
                existing is not None
                and existing.complete
                and version != UNKNOWN
                and existing.version == version
            )
            seq = self._next_seq()
            self._put_view(s, t, task_id, path, View(version=version, complete=kept_complete, seq=seq, read_ts=now))

    def wrote(
        self,
        task_id: str,
        path: str,
        version: Version,
        *,
        scope: str | None = None,
        target_id: str | None = None,
    ) -> None:
        """Record a successful whole-file or vouched write: complete view + global writer claim."""
        s, t = self._scope(scope), self._target(target_id)
        now = time.time()
        with self._state_lock:
            seq = self._next_seq()
            self._writers[(s, t, path)] = (task_id, seq, now)
            _evict_oldest(self._writers, _MAX_GLOBAL_WRITERS)
            self._put_view(s, t, task_id, path, View(version=version, complete=True, seq=seq, read_ts=now))

    def note_blind_patch(
        self,
        task_id: str,
        path: str,
        version: Version,
        *,
        scope: str | None = None,
        target_id: str | None = None,
    ) -> None:
        """Record a patch made without a full-content baseline: writer claim + incomplete blind view."""
        s, t = self._scope(scope), self._target(target_id)
        now = time.time()
        with self._state_lock:
            seq = self._next_seq()
            self._writers[(s, t, path)] = (task_id, seq, now)
            _evict_oldest(self._writers, _MAX_GLOBAL_WRITERS)
            self._put_view(
                s,
                t,
                task_id,
                path,
                View(version=version, complete=False, seq=seq, read_ts=now, blind_patch=True),
            )

    def invalidate(
        self,
        task_id: str,
        path: str,
        *,
        scope: str | None = None,
        target_id: str | None = None,
    ) -> None:
        """Drop *task_id*'s view of *path* (for example, after a failed write)."""
        s, t = self._scope(scope), self._target(target_id)
        with self._state_lock:
            views = self._views.get((s, t, task_id))
            if views is not None:
                views.pop(path, None)

    def view_of(
        self,
        task_id: str,
        path: str,
        *,
        scope: str | None = None,
        target_id: str | None = None,
    ) -> View | None:
        s, t = self._scope(scope), self._target(target_id)
        with self._state_lock:
            return self._views.get((s, t, task_id), {}).get(path)

    def has_complete_view(
        self,
        task_id: str,
        path: str,
        current_version: Version | None,
        *,
        scope: str | None = None,
        target_id: str | None = None,
    ) -> bool:
        if current_version is None or current_version == UNKNOWN:
            return False
        view = self.view_of(task_id, path, scope=scope, target_id=target_id)
        return view is not None and view.complete and view.version == current_version

    def known_sha256(
        self,
        task_id: str,
        current_versions: Mapping[str, Version | None],
        *,
        scope: str | None = None,
        target_id: str | None = None,
    ) -> dict[str, str]:
        """``{path: sha256_hex}`` for each path whose complete view matches *current_versions*."""
        s, t = self._scope(scope), self._target(target_id)
        with self._state_lock:
            views = dict(self._views.get((s, t, task_id), {}))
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

    def _snapshot_view_entries(
        self,
        task_id: str | None = None,
        *,
        scope: str | None = None,
        target_id: str | None = None,
    ) -> list[tuple[str, str, str, str, View]]:
        with self._state_lock:
            out: list[tuple[str, str, str, str, View]] = []
            target_scope = self._scope(scope) if task_id is not None else scope
            target_key = self._target(target_id) if task_id is not None else target_id
            for (s, t, tid), paths in self._views.items():
                if task_id is not None and tid != task_id:
                    continue
                if target_scope is not None and s != target_scope:
                    continue
                if target_key is not None and t != target_key:
                    continue
                for path, view in paths.items():
                    out.append((s, t, tid, path, view))
            return out

    def snapshot_views(
        self,
        task_id: str | None = None,
        *,
        scope: str | None = None,
        target_id: str | None = None,
    ) -> list[tuple[str, str, str, View]]:
        """Return ``[(scope, task_id, path, view), ...]`` for out-of-lock staleness sweeps."""
        return [
            (s, tid, path, view)
            for s, _t, tid, path, view in self._snapshot_view_entries(task_id, scope=scope, target_id=target_id)
        ]

    def drop_views_matching(
        self,
        predicate: Callable[[str, View], bool],
        *,
        task_id: str | None = None,
        scope: str | None = None,
        target_id: str | None = None,
    ) -> None:
        """Drop views for which *predicate(path, view)* is True; runs *predicate* outside the lock."""
        candidates = self._snapshot_view_entries(task_id, scope=scope, target_id=target_id)
        stale = [(s, t, tid, p, v) for s, t, tid, p, v in candidates if predicate(p, v)]
        if not stale:
            return
        with self._state_lock:
            for s, t, tid, p, v in stale:
                views = self._views.get((s, t, tid))
                if views is not None and views.get(p) == v:
                    views.pop(p, None)

    @staticmethod
    def _sibling_conflict(
        path: str,
        task_id: str,
        view: View | None,
        writer: tuple[str, int, float] | None,
        *,
        include_unseen: bool,
    ) -> tuple[Refusal, str] | None:
        if writer is None:
            return None
        writer_tid, writer_seq, writer_ts = writer
        if writer_tid == task_id:
            return None
        if view is None:
            if not include_unseen:
                return None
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
        return None

    def decide(
        self,
        task_id: str,
        path: str,
        current_version: Version | None,
        *,
        whole_file: bool,
        scope: str | None = None,
        target_id: str | None = None,
    ) -> tuple[Refusal, str] | None:
        """Return ``(Refusal, model_message)`` if the edit is stale or unread, else ``None``.

        Returns ``None`` whenever *current_version* is ``None`` (net-new file), or
        ``UNKNOWN`` for local/unbound targets. For remote targets (non-empty ``target_id``),
        ``UNKNOWN`` still checks ``SIBLING_WROTE`` against a sibling writer recorded after
        *task_id*'s last view.
        """
        if current_version is None:
            return None
        s, t = self._scope(scope), self._target(target_id)
        if current_version == UNKNOWN and not t:
            return None
        with self._state_lock:
            view = self._views.get((s, t, task_id), {}).get(path)
            writer = self._writers.get((s, t, path))

        if conflict := self._sibling_conflict(
            path, task_id, view, writer, include_unseen=(current_version != UNKNOWN),
        ):
            return conflict
        if current_version == UNKNOWN:
            return None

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

    def known_reads(
        self,
        task_id: str,
        *,
        scope: str | None = None,
        target_id: str | None = None,
    ) -> list[str]:
        s, t = self._scope(scope), self._target(target_id)
        with self._state_lock:
            return list(self._views.get((s, t, task_id), {}).keys())

    def writes_since(
        self,
        exclude_task_id: str,
        since_ts: float,
        paths: Iterable[str],
        *,
        scope: str | None = None,
        target_id: str | None = None,
    ) -> dict[str, list[str]]:
        s, t = self._scope(scope), self._target(target_id)
        paths_set = set(paths)
        out: dict[str, list[str]] = defaultdict(list)
        with self._state_lock:
            for (writer_scope, writer_target, p), (writer_tid, _seq, ts) in self._writers.items():
                if (
                    writer_scope == s
                    and writer_target == t
                    and writer_tid != exclude_task_id
                    and ts >= since_ts
                    and p in paths_set
                ):
                    out[writer_tid].append(p)
        return dict(out)

    def forget_task(
        self,
        task_id: str,
        *,
        scope: str | None = None,
        target_id: str | None = None,
    ) -> None:
        """Release read views and writer claims owned by *task_id*.

        When called unbound on ``scope`` (``scope is None`` and no sandbox is bound),
        clears every scope; likewise when called unbound on ``target_id`` (``target_id is None``
        and no target is bound), clears every target so cleanup never leaks remote keys.
        Passing an explicit ``scope=""`` or ``target_id=""`` restricts cleanup to that value.
        """
        bound_scope = _current_scope_key() if scope is None else scope
        scope_scoped = scope is not None or bool(bound_scope)
        bound_target = _current_target_key() if target_id is None else target_id
        target_scoped = target_id is not None or bool(bound_target)

        def _matches(key_scope: str, key_target: str) -> bool:
            return (not scope_scoped or key_scope == bound_scope) and (
                not target_scoped or key_target == bound_target
            )

        with self._state_lock:
            for key in [k for k in self._views if k[2] == task_id and _matches(k[0], k[1])]:
                del self._views[key]
            for key in [k for k, (wt, _s, _t) in self._writers.items() if wt == task_id and _matches(k[0], k[1])]:
                del self._writers[key]

    def clear(self) -> None:
        """Reset all state. Intended for tests only."""
        with self._state_lock:
            self._views.clear()
            self._writers.clear()
            self._seq = 0
        with self._meta_lock:
            self._path_locks.clear()
            self._path_lock_users.clear()

    # ── Compatibility methods (delegating to the pure ledger) ───────────────

    def lock_path(self, resolved: str, *, target_id: str | None = None):
        return self.lock(resolved, target_id=target_id) if target_id is not None else self.lock(resolved)

    def record_read(
        self,
        task_id: str,
        resolved: str,
        *,
        partial: bool = False,
        mtime: Optional[float] = None,
        version: Optional[Version] = None,
        target_id: str | None = None,
    ) -> None:
        if guard_disabled():
            return
        if version is None:
            version = Version(f"mtime:{float(mtime)}") if mtime is not None else _host_version_for_compat(resolved)
        if version is None:
            return
        if target_id is not None:
            self.saw(task_id, resolved, version, complete=not partial, target_id=target_id)
        else:
            self.saw(task_id, resolved, version, complete=not partial)

    def note_write(
        self,
        task_id: str,
        resolved: str,
        *,
        mtime: Optional[float] = None,
        version: Optional[Version] = None,
        target_id: str | None = None,
    ) -> None:
        if guard_disabled():
            return
        if version is None:
            version = Version(f"mtime:{float(mtime)}") if mtime is not None else _host_version_for_compat(resolved)
        if version is None:
            return
        if target_id is not None:
            self.wrote(task_id, resolved, version, target_id=target_id)
        else:
            self.wrote(task_id, resolved, version)

    def check_stale(
        self,
        task_id: str,
        resolved: str,
        *,
        current_version: Optional[Version] = None,
        target_id: str | None = None,
    ) -> Optional[str]:
        if guard_disabled():
            return None
        now_ver = _host_version_for_compat(resolved) if current_version is None else current_version
        verdict = (
            self.decide(task_id, resolved, now_ver, whole_file=False, target_id=target_id)
            if target_id is not None
            else self.decide(task_id, resolved, now_ver, whole_file=False)
        )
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
def record_read(
    task_id: str, resolved_or_path: str | Path, *, partial: bool = False, target_id: str | None = None,
) -> None:
    if target_id is not None:
        _ledger.record_read(task_id, str(resolved_or_path), partial=partial, target_id=target_id)
    else:
        _ledger.record_read(task_id, str(resolved_or_path), partial=partial)


def note_write(task_id: str, resolved_or_path: str | Path, *, target_id: str | None = None) -> None:
    if target_id is not None:
        _ledger.note_write(task_id, str(resolved_or_path), target_id=target_id)
    else:
        _ledger.note_write(task_id, str(resolved_or_path))


def check_stale(task_id: str, resolved_or_path: str | Path, *, target_id: str | None = None) -> Optional[str]:
    if target_id is not None:
        return _ledger.check_stale(task_id, str(resolved_or_path), target_id=target_id)
    return _ledger.check_stale(task_id, str(resolved_or_path))


def lock_path(resolved_or_path: str | Path, *, target_id: str | None = None):
    if target_id is not None:
        return _ledger.lock(str(resolved_or_path), target_id=target_id)
    return _ledger.lock(str(resolved_or_path))


def writes_since(
    exclude_task_id: str, since_ts: float, paths: Iterable[str | Path], *, target_id: str | None = None,
) -> dict[str, list[str]]:
    if guard_disabled():
        return {}
    path_list = [str(p) for p in paths]
    if target_id is not None:
        return _ledger.writes_since(exclude_task_id, since_ts, path_list, target_id=target_id)
    return _ledger.writes_since(exclude_task_id, since_ts, path_list)


def known_reads(task_id: str, *, target_id: str | None = None) -> list[str]:
    if guard_disabled():
        return []
    if target_id is not None:
        return _ledger.known_reads(task_id, target_id=target_id)
    return _ledger.known_reads(task_id)


__all__ = [
    "UNKNOWN",
    "FileLedger",
    "FileStateRegistry",
    "Refusal",
    "Version",
    "View",
    "bind_target_id",
    "check_stale",
    "clear_task_target",
    "current_target_id",
    "get_ledger",
    "get_registry",
    "get_task_target",
    "guard_disabled",
    "is_valid_enrolled_target_id",
    "known_reads",
    "lock_path",
    "note_write",
    "record_read",
    "resolve_target_for_task",
    "set_task_target",
    "use_ledger",
    "version_from_snapshot",
    "version_metadata_prefix",
    "version_sha256",
    "writes_since",
]
