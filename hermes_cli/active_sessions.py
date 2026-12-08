"""Cross-process active chat session leases.

The session database records persisted conversations; this module records
currently open chat surfaces, including idle CLI/TUI sessions that have not
written a transcript row yet.
"""

from __future__ import annotations

import json
import logging
import collections
import errno
import math
import os
import re
import stat
import threading
import time
import uuid
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from hermes_constants import get_default_hermes_root, get_hermes_home, named_profile_is_live
from utils import atomic_json_write, default_new_file_mode

logger = logging.getLogger(__name__)


class ActiveSessionRegistryError(RuntimeError):
    """The liveness registry could not prove a safe ownership decision."""


def coerce_max_concurrent_sessions(value: Any, key: str = "max_concurrent_sessions") -> Optional[int]:
    """Return a positive integer cap, or None when disabled/invalid."""
    if value is None:
        return None
    try:
        if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
            raise ValueError(value)
        parsed = int(value.strip(), 10) if isinstance(value, str) else int(value)
    except (TypeError, ValueError):
        logger.warning(
            "Ignoring invalid %s=%r (expected a positive integer; 0/null disables)", key, value
        )
        return None
    return parsed if parsed > 0 else None


def resolve_max_concurrent_sessions(config: Any) -> Optional[int]:
    """Resolve top-level max_concurrent_sessions with gateway.* fallback."""
    raw: Any = None
    key = "max_concurrent_sessions"
    if isinstance(config, dict):
        if "max_concurrent_sessions" in config:
            raw = config.get("max_concurrent_sessions")
        else:
            gateway_cfg = config.get("gateway")
            if isinstance(gateway_cfg, dict):
                raw = gateway_cfg.get("max_concurrent_sessions")
                key = "gateway.max_concurrent_sessions"
    else:
        raw = getattr(config, "max_concurrent_sessions", None)
    return coerce_max_concurrent_sessions(raw, key=key)


def format_age(seconds: float) -> str:
    minutes = max(0, int(seconds // 60))
    if minutes < 60:
        return f"{minutes}m"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h" if not minutes else f"{hours}h{minutes}m"


def summarize_holders(entries: list[dict[str, Any]]) -> str:
    """Compact "who is holding the slots" phrase, e.g. ``desktop x4, cli``."""
    if not entries:
        return ""
    counts = collections.Counter(str(e.get("surface") or "unknown") for e in entries)
    held = ", ".join(
        f"{surface} x{n}" if n > 1 else surface
        for surface, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    )
    started = [t for t in (_optional_float(e.get("started_at")) for e in entries) if t]
    if started:
        held += f", oldest {format_age(time.time() - min(started))} ago"
    return held


def active_session_limit_message(
    active_count: int, max_sessions: int, entries: Optional[list[dict[str, Any]]] = None
) -> str:
    # Name the holders: slots are shared across CLI, desktop/TUI and gateway,
    # so the rejected surface is usually NOT the one squatting on them.
    held = summarize_holders(entries or [])
    detail = f" Held by: {held}." if held else ""
    return (
        f"Hermes is at the active session limit ({active_count}/{max_sessions})."
        f"{detail} Try again when another session finishes."
    )


# Machine-readable refusal reasons (the reason is the contract, the message is for
# people). Capacity = "busy, come back later"; ownership = "a live owner exists and
# writing would interleave with theirs".
SESSION_NOT_OWNED = "SESSION_NOT_OWNED"
MAX_CONCURRENT_SESSIONS = "MAX_CONCURRENT_SESSIONS"
# Ownership could not be PROVEN (registry unreadable/corrupt). Deliberately distinct
# from SESSION_NOT_OWNED: treating "can't tell" as a go-ahead is the fail-open hole
# that let two writers share one session.
# Distinct from SESSION_NOT_OWNED on purpose -- "someone else owns this" and "I cannot tell who owns this"
# call for different operator action, and collapsing the second into a silent go-ahead is exactly the
# fail-open hole that let two writers share one session (#94595 review, blocker 2).
SESSION_COORDINATION_UNAVAILABLE = "SESSION_COORDINATION_UNAVAILABLE"

# Advertised through the gateway. A module constant, not a config flag: it holds
# because try_acquire_active_session checks atomically, so it cannot drift from the
# enforcement without this file changing.
PER_SESSION_EXCLUSIVE_SUBMIT = True


# ── Desktop app-instance identity ─────────────────────────────────────────────
# One Desktop app instance (one Electron installation) is named by the 32-hex
# ``ownershipId`` its backend already carries on the argv:
# ``--ssh-session-token-file <home>/.hermes/desktop-ssh/<ownershipId>/<nonce>.token``.
# Leases record it so a NEW backend of the SAME Desktop instance can take over a chat its
# predecessor still leases — the Desktop dials a fresh ``serve --isolated`` child per
# connection, so a reconnect is always a different pid. A different Desktop instance, a
# foreign pid, another profile or a holder that still has a live client keeps refusing.
_DESKTOP_INSTANCE_ID: str = ""
_DESKTOP_INSTANCE_ID_RE = re.compile(r"[0-9a-f]{32}")


def set_desktop_instance_id(value: Any) -> bool:
    """Record this process's Desktop app-instance identity; False when it is not 32 lowercase hex.

    Called once at backend startup (``hermes_cli.web_server.start_server``), derived from the
    ``desktop-ssh/<ownershipId>/`` token path the Desktop already passes to its backend — the
    identity is a startup argument, never a new environment variable.
    """
    global _DESKTOP_INSTANCE_ID
    candidate = str(value or "").strip().lower()
    if not candidate:
        return False
    if not _DESKTOP_INSTANCE_ID_RE.fullmatch(candidate):
        logger.warning("Ignoring invalid Desktop instance identity (%d chars)", len(candidate))
        return False
    _DESKTOP_INSTANCE_ID = candidate
    return True


def desktop_instance_id() -> str:
    """This process's Desktop app-instance identity, or "" when it is not a Desktop backend."""
    return _DESKTOP_INSTANCE_ID


# Name of the lease-metadata key that records the Desktop instance above, and of the key a
# Desktop backend keeps current to say whether it still holds a LIVE client transport for the
# chat. Both are additive metadata: existing consumers read ``live_session_id`` and ignore
# anything else.
DESKTOP_INSTANCE_METADATA_KEY = "desktop_instance_id"
CLIENT_ATTACHED_METADATA_KEY = "client_attached"


def lease_client_attached(entry: dict[str, Any]) -> Optional[bool]:
    """``metadata.client_attached`` of a lease entry, or None when the holder never said.

    None is deliberately NOT False: only an explicit "my client is gone" may authorise a
    same-Desktop handoff (see ``try_acquire_active_session``'s ``supersede`` predicate).
    """
    value = (entry.get("metadata") or {}).get(CLIENT_ATTACHED_METADATA_KEY)
    return value if isinstance(value, bool) else None


class ActiveSessionRefusal(str):
    """Refusal message (a ``str``, so callers are untouched) with a machine-readable ``reason``."""

    reason: str

    def __new__(cls, message: str, reason: str) -> ActiveSessionRefusal:
        obj = super().__new__(cls, message)
        obj.reason = reason
        return obj

    def __getnewargs_ex__(self) -> tuple[tuple[str, str], dict[str, Any]]:
        # copy/pickle rebuild via __new__: without the reason, publishing a refused turn's
        # message.complete (deepcopy of the payload) raises and the viewer hangs.
        return (str(self), self.reason), {}


def format_refusal_stderr(message: str) -> str:
    """Keep the refusal contract across the one-shot CLI subprocess boundary."""
    reason = getattr(message, "reason", "")
    return f"hermes-refusal-reason: {reason}\n{message}" if reason else str(message)


def _is_same_writer(entry: dict[str, Any], metadata: Optional[dict[str, Any]]) -> bool:
    """True when an existing lease belongs to the very caller re-acquiring it.
    Identity is (pid, live_session_id): pid alone lets two live sessions in one process
    steal each other's lease; the live id alone lets another process with an equal id."""
    try:
        if int(entry.get("pid") or -1) != os.getpid():
            return False
    except (TypeError, ValueError):
        return False
    existing_live = str((entry.get("metadata") or {}).get("live_session_id") or "")
    incoming_live = str((metadata or {}).get("live_session_id") or "")
    return bool(existing_live and incoming_live) and existing_live == incoming_live


def _supersede_holder(predicate, entry: dict[str, Any]) -> bool:
    """Consult a caller-supplied supersede predicate; a raising one never grants a takeover."""
    try:
        return bool(predicate(entry))
    except Exception:
        logger.debug("Supersede predicate failed; refusing the takeover", exc_info=True)
        return False


def session_owner_details(session_id: str, entry: dict[str, Any]) -> str:
    """The ``Details:`` line shared by every owner-refusal message.

    Two things make a holder actionable in a bug report, and neither was in this line: its pid
    (nothing else names the process, so the holder cannot be found in a log or with ``ps``) and a
    correct reading of ``started_at``. That field is written when the entry is BUILT -- the claim --
    so a re-claim resets it: one stored session was reported as "opened by desktop 26m ago" and then
    as "opened by desktop 1h30m ago" within two hours, and both readings sent triage looking for a
    chat of that age instead of at the lease that was refusing.

    ``surface`` stays as the registry's own label. Several legitimate holders can record the same
    one, so it is not an identity by itself; the pid is.
    """
    surface = str(entry.get("surface") or "another surface")
    pid = _registry_pid(entry.get("pid"))
    holder = f"{surface} pid {pid}" if pid > 0 else surface
    started = _optional_float(entry.get("started_at"))
    age = f" for {format_age(time.time() - started)}" if started else ""
    return f"Details: session {session_id} is held by {holder}{age}."


# ``metadata[AUTHORITY_LEASE_KEY] == 1``: written by a tui_gateway host that re-checks the gateway's
# canonical ledger before every turn and takes the durable turn lease, so it coexists with canonical
# delivery the way it does on an already-adopted chat. Inside ``metadata`` (any dict to every strict
# reader) so old and new builds keep reading each other's registries.
AUTHORITY_LEASE_KEY = "authority"


def is_authority_lease(entry: dict[str, Any]) -> bool:
    metadata = entry.get("metadata")
    return (entry.get("track_liveness") is True and isinstance(metadata, dict)
            and metadata.get(AUTHORITY_LEASE_KEY) == 1)


def lease_holder_facts(entry: dict[str, Any]) -> dict[str, Any]:
    """Who holds a lease, for a refusal the user reads: surface, pid and age, never metadata."""
    surface = "".join(ch for ch in str(entry.get("surface") or "") if ch.isprintable())[:40]
    facts: dict[str, Any] = {"surface": surface or "unknown", "pid": _registry_pid(entry.get("pid"))}
    started = _optional_float(entry.get("started_at"))
    if started:
        facts["age_minutes"] = max(0, int((time.time() - started) // 60))
    return facts


def session_already_owned_message(session_id: str, entry: dict[str, Any]) -> str:
    """Refusal text for a session another live process holds.

    Contract shared with the TUI/Desktop surfaces: the FIRST line is the plain user sentence
    (no lease/pid/owner jargon); the second line is ``Details: ...`` for logs and bug reports.
    """
    return (
        "This chat is open in another Hermes window/terminal. Use it there, or start a new chat here.\n"
        + session_owner_details(session_id, entry)
    )


def _registry_home(registry_home: str | Path | None = None) -> Path:
    return Path(registry_home) if registry_home is not None else Path(get_hermes_home())


def _state_path(registry_home: str | Path | None = None) -> Path:
    return _registry_home(registry_home) / "runtime" / "active_sessions.json"


def _lock_path(registry_home: str | Path | None = None) -> Path:
    return _registry_home(registry_home) / "runtime" / "active_sessions.lock"


def _lease_paths(
    lease: Optional[ActiveSessionLease] = None, registry_home: str | Path | None = None
) -> tuple[Path, Path]:
    if lease is not None and lease.state_path is not None and lease.lock_path is not None:
        return lease.state_path, lease.lock_path
    home = _registry_home(registry_home)
    return home / "runtime" / "active_sessions.json", home / "runtime" / "active_sessions.lock"


def _flock(fh, *, lock: bool, timeout: Optional[float] = None) -> None:
    """Exclusive whole-file lock/unlock on ``fh`` (fcntl on POSIX, msvcrt on Windows). With ``timeout``
    the lock is retried only while another holder has it, then BlockingIOError is raised, so a holder
    stopped mid-write (SIGSTOP, a debugger) cannot stall the caller; other errors raise at once."""
    if lock and timeout is not None:
        from pm.filesystem import lock_fd
        if not lock_fd(fh.fileno(), wait=True, timeout=timeout):
            raise BlockingIOError(errno.EWOULDBLOCK, f"file lock still held after {timeout}s")
        return
    if os.name == "nt":
        import msvcrt
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK if lock else msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX if lock else fcntl.LOCK_UN)


class _FileLock:
    def __init__(self, path: Path, *, timeout: Optional[float] = None):
        self.path = path
        self.timeout = timeout
        self._fh = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "a+b")
        try:
            _flock(self._fh, lock=True, timeout=self.timeout)
        except Exception as exc:
            self._fh.close()
            self._fh = None
            raise RuntimeError(f"file lock unavailable: {self.path}") from exc
        return self

    def __exit__(self, exc_type, exc, tb):
        fh, self._fh = self._fh, None
        if fh is not None:
            with suppress(Exception):
                _flock(fh, lock=False)
            fh.close()


def _read_entries(path: Path, *, strict: bool = False) -> list[dict[str, Any]]:
    def invalid(what: str) -> ActiveSessionRegistryError:
        return ActiveSessionRegistryError(f"active session registry {what}: {path}")

    try:
        with open(path, "r", encoding="utf-8-sig") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        return []
    except Exception as exc:
        if strict:
            raise invalid("unreadable") from exc
        logger.warning("Ignoring corrupt active session registry at %s", path)
        return []
    # A registry an older build wrote world-readable is closed on the first read, not left
    # exposed until the next write (read-only callers like attach discovery never write).
    _strip_other_access(path)
    _strip_other_access(path.parent)
    entries = data.get("entries") if isinstance(data, dict) else data
    if not isinstance(entries, list):
        if strict:
            raise invalid("has invalid shape")
        return []
    valid = [entry for entry in entries if isinstance(entry, dict)]
    if not strict:
        return _without_queued_releases(path, valid)
    if len(valid) != len(entries):
        raise invalid("contains invalid entries")
    seen_leases: set[str] = set()
    for entry in valid:
        lease_id = entry.get("lease_id")
        # (problem-if-True predicate, message fragment) — checked lazily, in
        # this order, so an unhashable lease id is reported before the dup check.
        for bad, what in (
            (lambda: not _nonblank_str(lease_id), "an invalid lease id"),
            (lambda: lease_id in seen_leases, "a duplicate lease id"),
            (lambda: not _nonblank_str(entry.get("session_id")), "an invalid session id"),
            (lambda: _registry_pid(entry.get("pid")) <= 0, "an invalid pid"),
            (lambda: not _optional_isinstance(entry.get("surface"), str), "an invalid surface"),
            (lambda: not _optional_isinstance(entry.get("track_liveness"), bool), "an invalid liveness marker"),
            (lambda: not _optional_isinstance(entry.get("metadata"), dict), "invalid metadata"),
            (lambda: not _valid_process_start(entry.get("process_start_time")), "an invalid process start time"),
        ):
            if bad():
                raise invalid(f"contains {what}")
        seen_leases.add(lease_id)
    return _without_queued_releases(path, valid)


# Leases this process has queued for release (gateway/active_lease_io.py) whose durable drop has not
# landed yet, keyed by registry file. Every in-process read hides them, so a claim, count or
# ownership check made right after a turn end sees the registry as if the release had already run
# (a slot freed, the session unowned); the next locked write persists the drop. Other processes
# still see the entry until the release worker rewrites the file.
_queued_releases: dict[str, set[str]] = {}
_queued_releases_lock = threading.Lock()


def _registry_key(path: Path) -> str:
    return os.path.normcase(os.path.realpath(path))


def mark_release_queued(lease: ActiveSessionLease) -> None:
    """Retire ``lease`` from this process's view of the registry now; its file write comes later."""
    if not isinstance(lease, ActiveSessionLease) or not lease.enabled or lease.released:
        return
    state_path, _ = _lease_paths(lease)
    with _queued_releases_lock:
        _queued_releases.setdefault(_registry_key(state_path), set()).add(lease.lease_id)


def _unmark_release_queued(state_path: Path, lease_id: str) -> None:
    """Make ``lease_id`` visible again to the caller holding the registry lock, which drops it."""
    key = _registry_key(state_path)
    with _queued_releases_lock:
        queued = _queued_releases.get(key)
        if queued is not None:
            queued.discard(lease_id)
            if not queued:
                del _queued_releases[key]


def _without_queued_releases(path: Path, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not _queued_releases:
        return entries
    with _queued_releases_lock:
        queued = set(_queued_releases.get(_registry_key(path), ()))
    if not queued:
        return entries
    return [e for e in entries if str(e.get("lease_id") or "") not in queued]


def _nonblank_str(v: Any) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _optional_isinstance(v: Any, typ) -> bool:
    return v is None or isinstance(v, typ)


def _registry_pid(pid: Any) -> int:
    """Registry pid as int; 0 for bools, non-int/str, or unparseable values."""
    if isinstance(pid, bool) or not isinstance(pid, (int, str)):
        return 0
    try:
        return int(pid)
    except (TypeError, ValueError):
        return 0


def _valid_process_start(v: Any) -> bool:
    if v in (None, ""):
        return True
    parsed = _optional_float(v)
    return parsed is not None and math.isfinite(parsed)


def _write_entries(path: Path, entries: list[dict[str, Any]]) -> None:
    # The registry carries the lease ids that key the session-attach MACs, so other users must
    # never read it. Only the "other" bits are stripped: a shared-group HERMES_HOME (the NixOS
    # module's setgid 2770 home, UMask 0007) needs group rw for cross-user session fencing. The
    # mode is applied to the temp file before the replace, so the payload never lands world-readable.
    try:
        base = stat.S_IMODE(path.stat().st_mode)
    except OSError:
        base = default_new_file_mode() or 0o600
    atomic_json_write(path, {"entries": entries}, indent=None, sort_keys=True, mode=base & 0o770)
    _strip_other_access(path.parent)


def _strip_other_access(target: Path) -> None:
    """Best effort: clear the 'other' permission bits of *target*, keeping owner, group and setgid.

    Applied to the registry directory on every write and to a registry an older build left
    world-readable when it is read. Never raises: a non-owner, a shared mount or a filesystem
    without POSIX modes may refuse the chmod, and registry I/O must not fail because of that.
    """
    if os.name != "posix":
        return
    try:
        mode = stat.S_IMODE(os.stat(target).st_mode)
        if mode & 0o007:
            os.chmod(target, mode & ~0o007)
    except OSError:
        pass


def _process_start_time(pid: int) -> Optional[float]:
    # Pair pid with create_time when psutil can read it, so a recycled pid does not
    # keep a stale lease alive indefinitely.
    try:
        import psutil  # type: ignore
        return float(psutil.Process(pid).create_time())
    except Exception:
        return None


_OWN_START: tuple[int, float] | None = None  # (pid, create_time); published atomically, re-read after fork


def _own_start_time() -> Optional[float]:
    """This process's create_time, read from psutil once instead of per lease probe."""
    global _OWN_START
    pid = os.getpid()
    if _OWN_START is None or _OWN_START[0] != pid:
        start = _process_start_time(pid)
        if start is None:
            return None
        _OWN_START = (pid, start)
    return _OWN_START[1]


def _optional_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _pid_liveness(pid: Any, process_start_time: Any = None, *, lenient: bool = False) -> Optional[bool]:
    """True/False for live/dead, or None when unknowable. ``lenient`` never returns None:
    an unparseable pid or failed existence probe counts as dead, an unreadable start as alive."""
    unknown_dead = False if lenient else None
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        pid_int = 0
    if pid_int <= 0:
        return unknown_dead
    is_self = pid_int == os.getpid()  # trivially exists; the (pid, start) identity check still applies
    if not is_self:
        try:
            from gateway.status import _pid_exists
            if not _pid_exists(pid_int):
                return False
        except Exception:
            return unknown_dead
    expected_start = _optional_float(process_start_time)
    if expected_start is None:
        return True
    current_start = _own_start_time() if is_self else _process_start_time(pid_int)
    if current_start is None:
        return True if lenient else None
    return abs(current_start - expected_start) < 0.001


def _prune_dead(
    entries: list[dict[str, Any]], *, strict: bool = False,
    target_session_id: str | None = None, target_pid: int | None = None,
) -> list[dict[str, Any]]:
    """Keep entries whose owner is alive; tracked/strict entries must be provably so.

    With ``target_session_id`` only THAT session's owner has to be provable: an
    unrelated sibling whose liveness is unknowable (pid present, start time
    unreadable — an LXC ``/proc`` after a backend restart) stays in the live set,
    so it still fences its own session and still counts toward capacity, but no
    longer refuses every claim/release for a different session id. See #113683.
    ``target_pid`` scopes the same way by owner pid (the orphan sweep only ever
    reclaims this process's own leases).
    """
    targeted = target_session_id is not None or target_pid is not None
    live: list[dict[str, Any]] = []
    for entry in entries:
        tracked = strict or bool(entry.get("track_liveness"))
        state = _pid_liveness(
            entry.get("pid"), entry.get("process_start_time"), lenient=not tracked
        )
        if state is None:
            if (
                not targeted
                or (target_session_id is not None
                    and str(entry.get("session_id") or "") == str(target_session_id))
                or (target_pid is not None and entry.get("pid") == target_pid)
            ):
                raise ActiveSessionRegistryError("active session owner liveness is unknown")
            state = True
        if state:
            live.append(entry)
    return live


@dataclass
class ActiveSessionLease:
    lease_id: str
    session_id: str
    surface: str
    enabled: bool = True
    released: bool = False
    # Pinned at acquisition: a lease taken under the root HERMES_HOME must release
    # against the same registry even inside a profile-home override, or phantom
    # leases fill the session cap.
    # See #85431.
    state_path: Optional[Path] = None
    lock_path: Optional[Path] = None
    track_liveness: bool = False

    def release(self) -> None:
        if self.released or not self.enabled:
            return
        release_active_session(self)


def _clean_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    return {str(k): v for k, v in metadata.items() if isinstance(k, str)}


def _drop_lease(
    state_path: Path, entries: list[dict[str, Any]], lease_id: str
) -> list[dict[str, Any]]:
    """Remove ``lease_id`` from ``entries``, writing the registry only if it was present."""
    kept = [e for e in entries if str(e.get("lease_id") or "") != lease_id]
    if len(kept) != len(entries):
        _write_entries(state_path, kept)
    return kept


def _session_holders(entries: list[dict[str, Any]], session_id: str) -> list[dict[str, Any]]:
    target = str(session_id or "")
    return [e for e in entries if target and str(e.get("session_id") or "") == target]


def _holds_session(entries: list[dict[str, Any]], session_id: str) -> bool:
    return bool(_session_holders(entries, session_id))


def _read_live_entries(
    state_path: Path, *, track_liveness: bool, warn: str,
    target_session_id: str | None = None, target_pid: int | None = None,
) -> Optional[tuple[list[dict[str, Any]], list[dict[str, Any]]]]:
    """``(raw, pruned)`` from the registry, or None when it is unreadable.

    Liveness-tracked callers re-raise instead (they must not proceed on an unprovable
    registry); untracked callers get ``warn`` logged and decide how to degrade.
    ``target_session_id`` is the session the caller is about to claim/release (see
    ``_prune_dead``).
    """
    try:
        raw_entries = _read_entries(state_path, strict=True)
        return raw_entries, _prune_dead(
            raw_entries, strict=track_liveness,
            target_session_id=target_session_id, target_pid=target_pid,
        )
    except ActiveSessionRegistryError:
        if track_liveness:
            raise
        logger.warning(warn)
        return None


def _lease_entry(
    *, lease_id: str, session_id: str, surface: str,
    metadata: Optional[dict[str, Any]] = None, track_liveness: bool = False,
) -> dict[str, Any]:
    now = time.time()
    entry: dict[str, Any] = {
        "lease_id": lease_id,
        "session_id": str(session_id),
        "surface": str(surface),
        "pid": os.getpid(),
        "process_start_time": _own_start_time(),
        "started_at": now,
        "updated_at": now,
    }
    if track_liveness:
        entry["track_liveness"] = True
    if metadata:
        entry["metadata"] = _clean_metadata(metadata)
    return entry


def try_acquire_active_session(
    *, session_id: str, surface: str, config: Any, metadata: Optional[dict[str, Any]] = None,
    registry_home: str | Path | None = None, track_liveness: bool = False,
    supersede: Optional[Callable[[dict[str, Any]], bool]] = None,
) -> tuple[Optional[ActiveSessionLease], Optional[str]]:
    """Acquire an active-session slot: ``(lease, None)`` or ``(None, ActiveSessionRefusal)``.

    Per-session exclusivity is CORRECTNESS, enforced unconditionally (at most one live
    owner per stored session); ``max_concurrent_sessions`` is resource POLICY, applied
    only when configured. ``registry_home`` lets profile-scoped backends share the owning
    profile's registry. Ownership uncertainty fails CLOSED (SESSION_COORDINATION_UNAVAILABLE).

    ``supersede`` is an optional predicate over the CURRENT holder's registry entry; when it
    returns True the holder's entry is REPLACED by this caller's (new lease id, this pid)
    instead of refusing. It is how a Desktop backend re-dials a chat its own predecessor still
    leases (see ``tui_gateway.session_lifecycle._same_desktop_holder_may_be_superseded``); the
    decision is made under the same file lock that just proved the holder alive, so it can
    never forget a live owner. The fresh lease id matters: the superseded runtime still holds
    its old token and releases it on its own finalize, and a release must never drop a lease
    that runtime no longer owns.

    Liveness tracking keeps richer desktop lifecycle semantics; ``registry_home`` lets profile-scoped
    backends share the owning profile's registry even when launched from another home. See #94595.
    """
    max_sessions = resolve_max_concurrent_sessions(config)
    lease_id = uuid.uuid4().hex
    key = str(session_id or "")

    # No stored id yet => nothing to fence or record, tracked or not: the strict
    # schema refuses empty session ids, so one such entry would make every strict
    # reader (guards, claims, the owner's own release) raise.
    if not key:
        return ActiveSessionLease(
            lease_id=lease_id, session_id=key, surface=str(surface), enabled=False
        ), None

    entry = _lease_entry(
        lease_id=lease_id, session_id=key, surface=str(surface), metadata=metadata,
        track_liveness=track_liveness,
    )
    state_path, lock_path = _lease_paths(registry_home=registry_home)
    lease = ActiveSessionLease(
        lease_id=lease_id, session_id=key, surface=str(surface), state_path=state_path,
        lock_path=lock_path, track_liveness=track_liveness,
    )
    with _FileLock(lock_path):
        # A capacity cap could degrade open; exclusivity cannot: "could not
        # prove ownership" must never become "no owner exists".
        loaded = _read_live_entries(
            state_path, track_liveness=track_liveness,
            warn="Active-session registry is unavailable; refusing the session "
                 "rather than risking a concurrent writer",
            target_session_id=key,
        )
        if loaded is None:
            return None, ActiveSessionRefusal(
                "Hermes could not read the active-session registry at "
                f"{state_path}, so it cannot prove this session has no other "
                "live owner. Fix or remove that file and try again.",
                SESSION_COORDINATION_UNAVAILABLE,
            )
        raw_entries, entries = loaded
        pruned = len(raw_entries) - len(entries)
        if pruned:
            logger.info("Pruned %d stale active session lease(s)", pruned)

        def refuse(message: str, reason: str, log: str, *args) -> tuple[None, ActiveSessionRefusal]:
            _write_entries(state_path, entries)  # persist the prune even when refusing
            logger.info(log, *args)
            return None, ActiveSessionRefusal(message, reason)

        # Correctness first, under the same lock that just pruned dead owners.
        for index, existing in enumerate(entries):
            if str(existing.get("session_id") or "") != key:
                continue
            # The same writer is not a second writer: a live session that
            # leaked its lease reference would otherwise be fenced out of
            # its own session permanently (pruning only removes entries
            # whose PROCESS is dead). Re-entrancy, not concurrency.
            if _is_same_writer(existing, metadata):
                entries[index] = entry
                _write_entries(state_path, entries)
                return lease, None
            # Same-Desktop-instance handoff (see the ``supersede`` contract above): the
            # predicate ran against the entry the holder itself wrote, and the entry was
            # just proven live by ``_prune_dead`` - so this replaces a live owner, never
            # an unprovable one.
            if supersede is not None and _supersede_holder(supersede, existing):
                entries[index] = entry
                _write_entries(state_path, entries)
                logger.info(
                    "Took over active session %s from pid=%s surface=%s (superseded holder)",
                    key, existing.get("pid"), existing.get("surface"),
                )
                return lease, None
            return refuse(
                session_already_owned_message(key, existing), SESSION_NOT_OWNED,
                "Refused active session %s: already held by pid=%s surface=%s",
                key, existing.get("pid"), existing.get("surface"),
            )

        # Capacity second, and only when an operator asked for one.
        if max_sessions is not None and len(entries) >= max_sessions:
            return refuse(
                active_session_limit_message(len(entries), max_sessions, entries),
                MAX_CONCURRENT_SESSIONS,
                "Active session limit reached: active=%d max=%d surface=%s",
                len(entries), max_sessions, surface,
            )
        entries.append(entry)
        _write_entries(state_path, entries)

    return lease, None


def mark_active_session_client_attachment(lease: ActiveSessionLease, *, attached: bool) -> bool:
    """Publish whether ``lease``'s runtime still holds a LIVE client transport for its chat.

    A peer runtime of the same Desktop instance may take the lease over only while the holder has
    no client for the chat (``tui_gateway.session_lifecycle._same_desktop_holder_may_be_superseded``),
    and only the holder can answer that — so the holder keeps the answer in its own registry entry.
    Returns True when the entry was found and rewritten; False when it is gone (the lease was
    superseded, or already released) or the registry could not be read.
    """
    if lease is None or lease.released or not lease.enabled:
        return False
    state_path, lock_path = _lease_paths(lease)
    try:
        with _FileLock(lock_path):
            loaded = _read_live_entries(
                state_path, track_liveness=lease.track_liveness,
                warn="Active-session registry is unavailable; keeping the previous "
                     "client-attachment marker",
                target_session_id=lease.session_id,
            )
            if loaded is None:
                return False
            entries = loaded[1]
            own = next((e for e in entries if str(e.get("lease_id") or "") == lease.lease_id), None)
            if own is None:
                return False
            metadata = dict(own.get("metadata") or {})
            metadata[CLIENT_ATTACHED_METADATA_KEY] = bool(attached)
            own["metadata"] = _clean_metadata(metadata)
            own["updated_at"] = time.time()
            _write_entries(state_path, entries)
            return True
    except Exception:
        logger.debug("Failed to record client attachment for lease %s", lease.lease_id, exc_info=True)
        return False


def active_session_lease_is_current(lease: ActiveSessionLease) -> Optional[bool]:
    """Whether ``lease`` is still the registry's entry for its session, or None when unprovable.

    The lease id IS the ownership token: a superseding claim (``try_acquire_active_session``'s
    ``supersede``) replaces the entry under a NEW id, and a same-process handoff
    (``transfer_active_session``) deliberately keeps the id while the stored session id rotates —
    so membership of the lease id, never of the session id or the surface, answers "is this token
    still mine". A caller that cannot get an answer must fail CLOSED: serving a turn under a token
    the registry no longer holds is the second writer the fence exists to prevent.

    Read-only by construction: the row of whoever holds the session now is left exactly as it is.
    The read is TARGETED at ``lease.session_id`` for the same reason the claim path's is (#113683):
    an unrelated entry whose liveness cannot be judged must not turn this into "unprovable". It runs
    against the lease's OWN registry (``_lease_paths``), like every other operation on this token —
    that registry can be pinned to a different home than the caller's profile (#85431).
    """
    state_path, lock_path = _lease_paths(lease)
    try:
        with _FileLock(lock_path):
            loaded = _read_live_entries(
                state_path, track_liveness=lease.track_liveness,
                warn="Active-session registry is unavailable; cannot verify a cached lease",
                target_session_id=lease.session_id,
            )
    except Exception:
        logger.debug("Active-session registry unreadable while verifying lease %s",
                     lease.lease_id, exc_info=True)
        return None
    if loaded is None:
        return None
    lease_id = str(lease.lease_id)
    return any(str(entry.get("lease_id") or "") == lease_id for entry in loaded[1])


def release_active_session(lease: ActiveSessionLease) -> None:
    # Prefer the registry the lease was acquired against: the caller may be
    # running under a profile HERMES_HOME override.
    # See #85431.
    state_path, lock_path = _lease_paths(lease)
    with _FileLock(lock_path):
        _unmark_release_queued(state_path, lease.lease_id)
        if lease.released:
            return
        loaded = _read_live_entries(
            state_path, track_liveness=lease.track_liveness,
            warn="Active-session registry is unavailable; preserving it while "
                 "releasing an untracked lease",
            target_session_id=lease.session_id,
        )
        if loaded is not None:
            _drop_lease(state_path, loaded[1], lease.lease_id)
        lease.released = True


def transfer_active_session(
    lease: ActiveSessionLease, *, session_id: str, metadata: Optional[dict[str, Any]] = None
) -> bool:
    """Move an existing lease to a new session id without dropping the slot."""
    new_session_id = str(session_id or "")
    if not new_session_id or lease.released:
        return False
    if not lease.enabled:
        lease.session_id = new_session_id
        return True

    state_path, lock_path = _lease_paths(lease)
    with _FileLock(lock_path):
        # release() may have won after the optimistic precheck but before this
        # thread acquired the file lock. Never resurrect a durably removed lease.
        if lease.released:
            return False
        loaded = _read_live_entries(
            state_path, track_liveness=lease.track_liveness,
            warn="Active-session registry is unavailable; refusing to overwrite "
                 "it during lease transfer",
            target_session_id=lease.session_id,
        )
        if loaded is None:
            return False
        entries = loaded[1]
        own = next((e for e in entries if str(e.get("lease_id") or "") == lease.lease_id), None)
        if own is not None:
            own["session_id"] = new_session_id
            own["updated_at"] = time.time()
            if metadata:
                own["metadata"] = _clean_metadata(metadata)
        elif lease.track_liveness:
            entries.append(_lease_entry(
                lease_id=lease.lease_id, session_id=new_session_id, surface=lease.surface,
                metadata=metadata, track_liveness=True,
            ))
        else:
            return False
        _write_entries(state_path, entries)
        lease.session_id = new_session_id
        return True


# A lease this process wrote in the last few seconds may not be in the caller's
# ``own_live_lease_ids`` yet: ``try_acquire_active_session`` writes the registry entry under
# the file lock and the server attaches the lease to its session record only after that
# returns. A concurrent finalize that snapshotted its live ids in between would otherwise
# read the brand-new lease as an orphan and drop it. Real orphans are minutes old.
# See #101415.
_SELF_ORPHAN_GRACE_SECONDS = 30.0


def _drop_self_orphans(
    entries: list[dict[str, Any]], own_live_lease_ids: set[str] | None
) -> list[dict[str, Any]]:
    """Drop this process's leases only when its caller can vouch for owners."""
    if own_live_lease_ids is None:
        return entries
    pid = os.getpid()
    cutoff = time.time() - _SELF_ORPHAN_GRACE_SECONDS
    return [
        entry for entry in entries
        if entry.get("pid") != pid
        or str(entry.get("lease_id") or "") in own_live_lease_ids
        or (_optional_float(entry.get("started_at")) or 0.0) > cutoff
    ]


def _release_orphaned_leases_in_home(registry_home: Path, live_lease_ids: set[str]) -> int:
    state_path = _state_path(registry_home)
    # No registry file yet means no leases have ever been written under this
    # home — don't take a lock (or create its file) on the idle-reaper tick.
    if not state_path.exists():
        return 0
    with _FileLock(_lock_path(registry_home)):
        loaded = _read_live_entries(
            state_path, track_liveness=False,
            warn="Active-session registry is unavailable; skipping orphaned-lease sweep",
            target_pid=os.getpid(),
        )
        if loaded is None:
            return 0
        entries = loaded[1]
        kept = _drop_self_orphans(entries, live_lease_ids)
        dropped = len(entries) - len(kept)
        if dropped:
            _write_entries(state_path, kept)
        return dropped


def release_orphaned_leases(live_lease_ids: set[str]) -> int:
    """Drop this process's registry entries that no live session owns.

    ``_prune_dead`` only reclaims leases of dead processes, so on a days-long server a
    lease whose session skipped teardown is held until restart. The owning process is the
    only authority on its own leases — exact, no heartbeat on the turn path, no threshold.
    Sweeps the root home and every profile home (a multiplexed server leases across them).
    """
    root = get_default_hermes_root()
    homes = [root]
    try:
        homes.extend(p for p in (root / "profiles").iterdir() if named_profile_is_live(p))
    except OSError:
        pass

    dropped = 0
    for home in homes:
        try:
            dropped += _release_orphaned_leases_in_home(home, live_lease_ids)
        except OSError as exc:
            logger.debug("orphaned-lease sweep failed for %s: %s", home, exc)
    return dropped


def active_session_registry_snapshot(
    registry_home: str | Path | None = None, *, strict: bool = False,
) -> list[dict[str, Any]]:
    """Return live leases; attachment callers require provable liveness.

    The per-entry liveness probes in ``_prune_dead`` run AFTER the file lock
    is released: holding an exclusive, unfair lock across process-introspection
    syscalls starves concurrent pollers once a handful of leases exist
    (#115578). The prune write-back re-locks and drops only the lease ids
    already proven dead, so a lease created between the snapshot and the
    write-back is never lost.
    """
    state_path, lock_path = _lease_paths(registry_home=registry_home)
    with _FileLock(lock_path):
        raw_entries = _read_entries(state_path, strict=True)
    entries = _prune_dead(raw_entries, strict=strict)
    if entries != raw_entries:
        live_lease_ids = {str(entry.get("lease_id") or "") for entry in entries}
        dead_lease_ids = {
            str(entry.get("lease_id") or "")
            for entry in raw_entries
            if str(entry.get("lease_id") or "") not in live_lease_ids
        }
        with _FileLock(lock_path):
            current_entries = _read_entries(state_path, strict=True)
            kept_entries = [
                entry for entry in current_entries
                if str(entry.get("lease_id") or "") not in dead_lease_ids
            ]
            if len(kept_entries) != len(current_entries):
                _write_entries(state_path, kept_entries)
    return entries


@contextmanager
def active_session_holders_guard(
    session_id: str, *, registry_home: str | Path | None = None,
    own_live_lease_ids: set[str] | None = None,
) -> Iterator[list[dict[str, Any]]]:
    """``active_session_liveness_guard`` naming the live entries that lease ``session_id``
    (``[]`` when none), so a caller can tell holders apart and say which one refused it. A
    list, not one entry: a transfer onto an already-held id can leave two."""
    state_path, lock_path = _lease_paths(registry_home=registry_home)
    with _FileLock(lock_path):
        entries = _prune_dead(
            _read_entries(state_path, strict=True), strict=True, target_session_id=session_id,
        )
        entries = _drop_self_orphans(entries, own_live_lease_ids)
        _write_entries(state_path, entries)
        yield [dict(e) for e in _session_holders(entries, session_id)]


@contextmanager
def active_session_liveness_guard(
    session_id: str, *, registry_home: str | Path | None = None,
    own_live_lease_ids: set[str] | None = None,
) -> Iterator[bool]:
    """Hold the registry lock while reporting whether ``session_id`` is leased, so no
    new backend can acquire a lease between the check and the caller's ``end_session``."""
    with active_session_holders_guard(
        session_id, registry_home=registry_home, own_live_lease_ids=own_live_lease_ids,
    ) as holders:
        yield bool(holders)


@contextmanager
def release_active_session_liveness_guard(
    lease: ActiveSessionLease, session_id: str, *, own_live_lease_ids: set[str] | None = None,
) -> Iterator[bool]:
    """Remove ``lease`` and hold its registry lock through a lifecycle write, making
    cleanup one atomic decision (release, check siblings, end the durable row)."""
    if not lease.enabled or lease.released:
        home = lease.state_path.parent.parent if lease.state_path is not None else None
        with active_session_liveness_guard(
            session_id, registry_home=home, own_live_lease_ids=own_live_lease_ids,
        ) as active:
            yield active
        return

    state_path, lock_path = _lease_paths(lease)
    with _FileLock(lock_path):
        _unmark_release_queued(state_path, lease.lease_id)
        entries = _prune_dead(
            _read_entries(state_path, strict=True), strict=True, target_session_id=session_id,
        )
        kept = [e for e in entries if str(e.get("lease_id") or "") != lease.lease_id]
        kept = _drop_self_orphans(kept, own_live_lease_ids)
        if len(kept) != len(entries):
            _write_entries(state_path, kept)
        lease.released = True
        yield _holds_session(kept, session_id)
