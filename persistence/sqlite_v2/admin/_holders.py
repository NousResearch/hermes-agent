"""Which processes hold a store file open: the scans the physical admin verbs refuse or report on.

Every descriptor is judged by identity, ``(st_dev, st_ino)``, never by its name alone: Linux enumerates
``/proc/<pid>/fd``; macOS asks libproc, which keeps a descriptor's identity and last pathname after an unlink (psutil
hides unlinked descriptors there); Windows asks its Restart Manager, as the current store does; any other host falls back
to psutil's open-file list, matched by resolved path.
A scan that cannot finish never reads as quiet: ``foreign_holders`` reports it as a holder with pid -1.
"""

from __future__ import annotations

import logging
import os
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Iterator, Optional

try:  # a hard dependency; tolerated missing only in a stripped install
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore[assignment]

__all__ = ["count_holders", "deleted_sidecar_holders", "foreign_holders", "refusal_text"]

logger = logging.getLogger("hermes_state")

_SIDECARS = ("-wal", "-shm")
# One darwin walk may block in the kernel on a dead network share; it runs in a daemon thread its callers stop waiting
# for at their budget, and no second walk starts while it is alive or for the retry delay after it overran.
_DARWIN_SCAN_TIMEOUT_S = 5.0
_DARWIN_SCAN_RETRY_DELAY_S = 1.0
#: ``match(pid, target, identity)``: whether one descriptor is a holder the scan reports.
Match = Callable[[int, str, Optional[tuple[int, int]]], bool]


def _identity(path: str) -> Optional[tuple[int, int]]:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_dev, st.st_ino


def _family(db_path: Path) -> dict[str, str]:
    """The file and its ``-wal``/``-shm`` sidecars, each by its resolved path (the kernel reports resolved paths)."""
    base = os.path.realpath(os.fspath(db_path))
    return {suffix: base + suffix for suffix in ("", *_SIDECARS)}


# ------------------------------------------------------------------ descriptor enumeration

def _proc_targets() -> Iterator[tuple[int, str, Optional[tuple[int, int]]]]:
    """``(pid, link target, identity)`` for every readable ``/proc/<pid>/fd`` entry (Linux)."""
    for pid_text in os.listdir("/proc"):
        if not pid_text.isdigit():
            continue
        fd_dir = f"/proc/{pid_text}/fd"
        try:
            fds = os.listdir(fd_dir)
        except OSError:
            continue
        for fd in fds:
            fd_path = f"{fd_dir}/{fd}"
            try:
                target = os.readlink(fd_path)
                st = os.stat(fd_path)
            except OSError:            # closed mid-scan, the process exited, or not ours to inspect
                continue
            yield int(pid_text), target, (st.st_dev, st.st_ino)


_DARWIN_PIDLISTFDS = 1
_DARWIN_PIDFDVNODEPATHINFO = 2
_DARWIN_FDINFO_SIZE = 8           # struct proc_fdinfo { int32 proc_fd; uint32 proc_fdtype; }
_DARWIN_RECORD_SIZE = 1200        # PROC_PIDFDVNODEPATHINFO_SIZE
_DARWIN_DEV_OFFSET, _DARWIN_INO_OFFSET, _DARWIN_PATH_OFFSET = 24, 32, 176
_libproc = None


def _darwin_lib():
    global _libproc
    if _libproc is None:
        import ctypes

        lib = ctypes.CDLL(None, use_errno=True)
        lib.proc_listpids.restype = ctypes.c_int
        lib.proc_listpids.argtypes = (ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32)
        lib.proc_pidinfo.restype = ctypes.c_int
        lib.proc_pidinfo.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int)
        lib.proc_pidfdinfo.restype = ctypes.c_int
        lib.proc_pidfdinfo.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int)
        _libproc = lib
    return _libproc


def _darwin_targets() -> Iterator[tuple[int, str, Optional[tuple[int, int]]]]:
    """``(pid, last pathname, identity)`` for every vnode descriptor libproc reports (macOS); processes this user
    may not inspect are omitted by the kernel."""
    import ctypes

    lib = _darwin_lib()
    size = 4096 * 8
    while True:
        buffer = ctypes.create_string_buffer(size)
        used = lib.proc_listpids(1, 0, buffer, size)
        if used <= 0:
            return
        if used < size:
            break
        size *= 2
    pids = [pid for pid in struct.unpack_from(f"<{used // 4}i", buffer.raw) if pid > 0]
    for pid in pids:
        size = 4096
        while True:
            listing = ctypes.create_string_buffer(size)
            used = lib.proc_pidinfo(pid, _DARWIN_PIDLISTFDS, 0, listing, size)
            if used <= 0 or used < size:
                break
            size *= 2
        if used <= 0:
            continue
        for offset in range(0, used - _DARWIN_FDINFO_SIZE + 1, _DARWIN_FDINFO_SIZE):
            fd = struct.unpack_from("<i", listing.raw, offset)[0]
            record = ctypes.create_string_buffer(_DARWIN_RECORD_SIZE)
            if lib.proc_pidfdinfo(pid, fd, _DARWIN_PIDFDVNODEPATHINFO, record, _DARWIN_RECORD_SIZE) <= 0:
                continue
            raw = record.raw
            identity = (struct.unpack_from("<I", raw, _DARWIN_DEV_OFFSET)[0],
                        struct.unpack_from("<Q", raw, _DARWIN_INO_OFFSET)[0])
            target = raw[_DARWIN_PATH_OFFSET:].split(b"\x00", 1)[0].decode("utf-8", "replace")
            yield pid, target, identity


class _Incomplete(Exception):
    """A darwin walk that gave no full verdict (skipped, overran its budget or failed); ``found`` holds the holders it
    judged before that, which are real."""

    def __init__(self, reason: str, found: list[tuple[int, str]]) -> None:
        super().__init__(reason)
        self.found = found


class _Request:
    """One caller's match and, once a walk ends for it, the holders found for it."""

    def __init__(self, match: Match) -> None:
        self.match = match
        self.holders: list[tuple[int, str]] = []
        self.error: Optional[BaseException] = None
        self.done = threading.Event()


class _Walk:
    """One libproc walk: a full verdict for the requests registered before it started, a partial one (descriptors read
    after they arrived) for requests that join while it runs. Each descriptor is judged as the walk reads it, in this
    thread, so a holder found before a walk stalls in the kernel stays found."""

    def __init__(self, scan: _DarwinScan, requests: list[_Request], started: float) -> None:
        self.scan = scan
        self.requests: tuple[_Request, ...] = tuple(requests)
        self.full = frozenset(requests)
        self.started = started
        self.expired = False                   # this walk ran past the budget
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._run, name="sqlite-v2-holder-scan", daemon=True)

    def _run(self) -> None:
        error: Optional[BaseException] = None
        try:
            for pid, target, identity in _darwin_targets():
                for request in self.requests:  # re-read per descriptor: late requests join mid-walk
                    if request.match(pid, target, identity):
                        request.holders.append((pid, target))
        except Exception as exc:  # health: allow BLE001 -- handed to the requests this walk owes a verdict
            error = exc
        except BaseException as exc:  # never hand callers a partial walk as a full verdict
            error = exc
            raise
        finally:
            self.scan._ended(self, error)


class _DarwinScan:
    """The process's one darwin holder walk (main 537e9053935, 257c91f60b4, b4de599fab8, 4688543d4c9, 122f2b16307): the
    walk in flight, the callers waiting for the next one, and the retry window after a walk ran past the budget.

    A caller arriving while a walk runs is judged from the rest of that walk and queued for the next, which starts
    when the current one ends: a holder seen in either counts, and a full verdict needs a walk that started after the
    caller arrived. No second walk starts while one that overran is alive (it cannot be interrupted) or inside the retry
    window after one did; a caller there, or whose budget runs out, gets :class:`_Incomplete`."""

    def __init__(self) -> None:
        self._reset()

    def _reset(self) -> None:
        # Also run in a forked child: the walk thread does not exist there and the lock may have been held at fork.
        self.lock = threading.Lock()
        self.current: Optional[_Walk] = None
        self.queued: list[_Request] = []
        self.next_retry = 0.0

    def holders(self, match: Match) -> list[tuple[int, str]]:
        _register_fork_reset()
        request = _Request(match)
        arrived = time.monotonic()
        deadline = arrived + _DARWIN_SCAN_TIMEOUT_S
        with self.lock:
            running = self.current if self.current is not None and not self.current.done.is_set() else None
            if running is not None and running.expired:
                raise _Incomplete("an earlier descriptor scan is still running past its budget", [])
            if arrived < self.next_retry:
                raise _Incomplete("a descriptor scan timed out moments ago", [])
            if running is not None:
                running.requests = running.requests + (request,)
                self.queued.append(request)    # its full verdict comes from the next walk
            else:
                self._start([request], arrived)
        if not request.done.wait(max(0.0, deadline - time.monotonic())) and not self._give_up(request):
            raise _Incomplete(f"descriptor scan exceeded {_DARWIN_SCAN_TIMEOUT_S:g}s", list(request.holders))
        if request.error is not None:
            raise _Incomplete(f"descriptor scan failed: {request.error}", list(request.holders))
        return request.holders

    def _give_up(self, request: _Request) -> bool:
        """A caller's budget ran out: leave the queue, and open the retry window only if the walk in flight overran.
        Returns whether the request finished after all (its walk ended between the wait and the lock)."""
        with self.lock:
            if request.done.is_set():
                return True
            if request in self.queued:
                self.queued.remove(request)
            walk = self.current
            # Only a walk that has run a whole budget counts as overrun: a caller queued behind a slow walk times out
            # without blaming the fresh walk it was waiting for.
            if (walk is not None and not walk.done.is_set()
                    and time.monotonic() - walk.started >= _DARWIN_SCAN_TIMEOUT_S):
                walk.expired = True
                self.next_retry = time.monotonic() + _DARWIN_SCAN_RETRY_DELAY_S
            return False

    def _start(self, requests: list[_Request], started: Optional[float] = None) -> None:
        # Under the lock. A walk whose thread cannot start owes its requests an error, not a hang. A walk started for
        # one caller is timed from that caller's arrival, so its budget and the caller's match.
        walk = _Walk(self, requests, time.monotonic() if started is None else started)
        try:
            walk.thread.start()
        except Exception as exc:  # health: allow BLE001 -- the requests report it as an incomplete scan
            for request in requests:
                request.error = exc
                request.done.set()
            return
        self.current = walk

    def _ended(self, walk: _Walk, error: Optional[BaseException]) -> None:
        # One locked step, so no caller sees the walk ended before the queue has moved on.
        with self.lock:
            for request in walk.requests:
                if request in walk.full:
                    request.error = error
                    request.done.set()
                elif request.holders and request in self.queued:
                    self.queued.remove(request)  # a holder seen mid-walk counts without the next walk
                    request.done.set()
            walk.done.set()
            if self.current is walk and self.queued:
                batch, self.queued = self.queued, []
                self._start(batch)


_SCAN = _DarwinScan()
_FORK_RESET_REGISTERED = False


def _register_fork_reset() -> None:
    global _FORK_RESET_REGISTERED
    if not _FORK_RESET_REGISTERED and hasattr(os, "register_at_fork"):
        _FORK_RESET_REGISTERED = True
        os.register_at_fork(after_in_child=lambda: _SCAN._reset())


def _matching(match: Match) -> Optional[list[tuple[int, str]]]:
    """``(pid, target)`` of every inspectable descriptor ``match`` accepts, or None where only psutil's path list is
    available. A darwin walk without a full verdict raises :class:`_Incomplete`."""
    if sys.platform.startswith("linux"):
        return [(pid, target) for pid, target, identity in _proc_targets() if match(pid, target, identity)]
    if sys.platform == "darwin":
        return _SCAN.holders(match)
    return None


def _folded(path: str) -> str:
    return path.casefold() if sys.platform == "darwin" else path


# ------------------------------------------------------------------ the scans

def foreign_holders(db_path: Path) -> list[tuple[int, str]]:
    """``(pid, path)`` of every other process holding ``db_path`` or one of its sidecars, an unlinked generation of
    them included; a scan that cannot finish is reported as ``(-1, reason)``, never as quiet, beside the holders it
    found before it stopped."""
    family = _family(db_path)
    watched = {ident: path for path in family.values() if (ident := _identity(path)) is not None}
    sidecars = {_folded(family[s]) for s in _SIDECARS}
    own = os.getpid()

    def match(pid: int, target: str, identity: Optional[tuple[int, int]]) -> bool:
        # identity first; a sidecar generation the path no longer names by its name
        return pid != own and (identity in watched or _folded(target.removesuffix(" (deleted)")) in sidecars)

    holders: list[tuple[int, str]] = []
    try:
        if sys.platform == "win32":                       # psutil's open-file list takes seconds per file there
            from persistence.sqlite._state.holders import _windows_restart_manager_holders
            return _windows_restart_manager_holders(db_path)
        found = _matching(match)
        if found is None:
            return _psutil_holders(set(family.values()))
        holders.extend(found)
    except Exception as exc:  # health: allow BLE001 -- an incomplete scan is an unknown holder, never quiet
        holders.extend(getattr(exc, "found", ()))
        logger.warning("Could not prove %s has no foreign holders: %s", db_path, exc)
        holders.append((-1, f"open-file scan failed: {exc}"))
    return holders


def _psutil_holders(paths: set[str]) -> list[tuple[int, str]]:
    if psutil is None:
        return [(-1, "open-file scan unavailable")]
    holders: list[tuple[int, str]] = []
    try:
        for process in psutil.process_iter(["pid", "open_files"]):
            pid = int(process.info["pid"])
            if pid == os.getpid():
                continue
            for opened in process.info.get("open_files") or ():
                path = getattr(opened, "path", "")
                if path and os.path.realpath(path) in paths:
                    holders.append((pid, path))
    except Exception as exc:  # health: allow BLE001 -- an incomplete scan is an unknown holder
        holders.append((-1, f"open-file scan failed: {exc}"))
    return holders


def deleted_sidecar_holders(db_path: Path) -> list[tuple[int, str]]:
    """``(pid, path)`` of each process (this one included) holding a ``-wal`` or ``-shm`` generation of ``db_path``
    that the sidecar's path no longer names: an unlinked or replaced WAL generation. Empty on a host without
    descriptor identities; a failed scan (logged) reports the holders it found before it stopped."""
    family = _family(db_path)
    sidecars = {_folded(family[suffix]): family[suffix] for suffix in _SIDECARS}

    def match(_pid: int, target: str, identity: Optional[tuple[int, int]]) -> bool:
        literal = sidecars.get(_folded(target.removesuffix(" (deleted)")))
        return literal is not None and identity is not None and identity != _identity(literal)

    try:
        return _matching(match) or []
    except Exception as exc:  # health: allow BLE001 -- the deleted-generation scan reports, it never refuses
        logger.debug("deleted-sidecar holder scan failed for %s: %s", db_path, exc)
        return list(getattr(exc, "found", ()))


def count_holders(db_path: Path) -> Optional[int]:
    """Distinct pids (this one included) holding ``db_path`` itself; None on a host without descriptor identities
    or a scan without a full verdict."""
    identity = _identity(os.path.realpath(os.fspath(db_path)))
    if identity is None:
        return 0
    try:
        found = _matching(lambda _pid, _target, ident: ident == identity)
    except Exception:  # health: allow BLE001 -- a count that cannot be taken is unknown
        return None
    if found is None:
        return None
    return len({pid for pid, _target in found})


def refusal_text(db_path: Path, holders: list[tuple[int, str]], *, command: str,
                 force_hint: Optional[str]) -> str:
    """The operator-facing refusal for running ``hermes sessions <command>`` while ``holders`` hold the store."""
    from hermes_constants import profile_cli_selector
    from sqlite_support import describe_holder_pid
    from storage_user_copy import STORAGE_RECOVERY_DOCS_URL

    by_pid: dict[int, set[str]] = {}
    unknown: list[str] = []
    for pid, target in holders:
        if pid <= 0:
            unknown.append(target)
        else:
            by_pid.setdefault(pid, set()).add(Path(target.removesuffix(" (deleted)")).name)
    lines = [f"Refusing `hermes sessions {command}`: another process is using {db_path}."]
    lines += [f"  {describe_holder_pid(pid)}: {', '.join(sorted(by_pid[pid]))}" for pid in sorted(by_pid)]
    if unknown:
        lines.append(f"  cannot prove the database is quiet (holder scan incomplete: {unknown[0][:120]})")
    lines += [
        "Rewriting the database under a live writer is how every agent ends up refusing turns with the retired "
        "WAL error. Nothing is lost.",
        f"Stop them first (`hermes {profile_cli_selector()}gateway stop`, quit the Desktop app, pause cron), then "
        "re-run.",
    ]
    if force_hint:
        lines.append(f"Override with {force_hint} if you accept the risk.")
    lines.append(f"Recovery guide: {STORAGE_RECOVERY_DOCS_URL}")
    return "\n".join(lines)
