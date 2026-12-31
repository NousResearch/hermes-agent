"""Per-profile change-notice attribution and monotonic sequencing (S5).

Keeps ``tui_gateway/change_watcher.py``'s ``sessions.changed`` and ``projects.changed`` payloads
profile- and chat-scoped; the only DB writes it relies on are the revision triggers' change journal:

- Idle watch ticks stay O(profiles) stat-only (handled by ``change_watcher._db_content_sig``).
- Heartbeat-only writes hit ``session_projection_revision()`` and never reach this module.
- Only when a profile's session projection actually moves (and outside the broadcast floor) do we
  read its compact projection fingerprints through a read-only store handle
  (``SessionMaintenance.session_change_window``), diff against the last-broadcast snapshot for that
  profile, and assign a monotonic per-profile ``seq``.
- The trigger-written change journal names the rows each revision bump touched since the last broadcast, so
  a diff reads those rows alone, whatever the store's size, and carries every other baseline row forward.
- Without that answer (see below) a store is read whole, or its 10,000 most recently active rows when larger.
- Unreadable/foreign DBs, file swaps/restores, bulk changes (> 64 rows), a journal that does not cover the
  revision span (pruned, or a revision trigger missing on either side), crossing the 10,000-row window, and compression-lineage rotations fall back to ``full_refresh=True``.
"""

from __future__ import annotations

import threading
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_cli.sqlite_safe_read import UntrackableConnectionError
from persistence.core.errors import PersistenceError
from persistence.housekeeping.maintenance import SessionChangeWindow, SessionFingerprint

MAX_TRACKED_ROWS = 10_000
MAX_DELTA_SESSION_IDS = 64

_MTIME_FALLBACK_TAG = "mtime-fallback"
# Sources always excluded from project trees (_PROJECT_TREE_EXCLUDED_SOURCES).
_ALWAYS_EXCLUDED_TREE_WORKER_SOURCES = frozenset({"kanban", "oneshot"})
# Sources excluded from project trees only when they are delegated children
# (parent_session_id set and not a user-facing /branch child; see include_children=False).
_DELEGATE_CHILD_WORKER_SOURCES = frozenset({"subagent", "tool"})


def _is_tree_excluded_worker(fp: SessionFingerprint) -> bool:
    if fp.source in _ALWAYS_EXCLUDED_TREE_WORKER_SOURCES:
        return True
    return fp.source in _DELEGATE_CHILD_WORKER_SOURCES and bool(fp.parent_session_id) and not fp.is_branch
@dataclass(slots=True)
class ProfileSessionSig:
    """Per-profile signature stored in ``_change_sigs['sessions.changed']``.

    ``fingerprints`` is excluded from equality so ``_sessions_sig()`` stays O(1) revision-only
    and never scans the table; fingerprints are populated on seed and on actual broadcasts only.
    """

    db_path: Path | None
    db_identity: tuple[int, int] | None
    sig: Any
    fingerprints: Mapping[str, SessionFingerprint] | None = field(default=None, compare=False)
    # Read in the same snapshot as ``fingerprints``: the list revision they reflect (None when the store keeps
    # no change journal) and whether they are only the recent window of a larger store.
    revision: int | None = field(default=None, compare=False)
    truncated: bool = field(default=False, compare=False)

    def inherit_baseline(self, prev: ProfileSessionSig) -> None:
        self.fingerprints, self.revision, self.truncated = prev.fingerprints, prev.revision, prev.truncated


def read_session_fingerprints(
    db_path: Path | None,
    *,
    busy_timeout_s: float = 0.05,
    max_rows: int = MAX_TRACKED_ROWS,
) -> Mapping[str, SessionFingerprint] | None:
    """Fingerprints of the ``max_rows`` most recently active rows of ``db_path``'s ``sessions`` table.

    Returns ``{}`` when no DB file exists yet, or ``None`` when the DB is unreadable, lacks an
    ``id`` column, or is a legacy store too large to window (all of which fall back to
    ``full_refresh=True``).
    """
    window = _read_session_window(db_path, (), busy_timeout_s=busy_timeout_s, max_rows=max_rows)
    return None if window is None else window.rows


def seed_session_baseline(sig: ProfileSessionSig) -> None:
    """Populate ``sig``'s fingerprints, revision and overflow state from one snapshot (watcher seed)."""
    window = None if sig.sig is None else _read_session_window(sig.db_path, ())
    sig.fingerprints = {} if sig.sig is None else None if window is None else window.rows
    sig.revision = None if window is None else window.revision
    sig.truncated = window is not None and window.overflow


def _read_session_window(
    db_path: Path | None,
    tracked_ids: Collection[str],
    since_revision: int | None = None,
    *,
    touched_only: bool = False,
    busy_timeout_s: float = 0.05,
    max_rows: int = MAX_TRACKED_ROWS,
) -> SessionChangeWindow | None:
    if db_path is None or not db_path.is_file():
        return SessionChangeWindow({}, {}, False)
    from persistence_assembly import open_persistence_reader

    try:
        # A failed watch read is this module's own fallback, never the process's store diagnostic.
        with open_persistence_reader(db_path, patience_s=busy_timeout_s, record_init_error=False) as store:
            return store.maintenance.session_change_window(
                max_rows=max_rows, named_ids=tracked_ids, since_revision=since_revision,
                max_outside=MAX_DELTA_SESSION_IDS, touched_only=touched_only,
                busy_timeout_s=busy_timeout_s,
            )
    # ConfigBackendUnavailable is a SystemExit: the reader loads the profile's config, and a backend that
    # cannot serve it must read as unknown here, not end the shared watcher thread.
    except (PersistenceError, UntrackableConnectionError, OSError, ValueError, ConfigBackendUnavailable):  # unreadable, locked, foreign or unknown-provider store, or no config backend
        return None


def _is_mtime_fallback(sig: Any) -> bool:
    return isinstance(sig, tuple) and len(sig) >= 1 and sig[0] == _MTIME_FALLBACK_TAG


def _revision_cookie(sig: Any) -> int | None:
    if (
        isinstance(sig, tuple)
        and len(sig) == 3
        and sig[0] == "revision"
        and isinstance(sig[2], tuple)
        and len(sig[2]) == 2
    ):
        return sig[2][1]
    return None


def _requires_full_refresh(before: ProfileSessionSig | None, after: ProfileSessionSig | None) -> bool:
    if before is None or after is None:
        return True
    if _is_mtime_fallback(after.sig) or after.sig is None:
        return True
    # File swap (different inode after a previously existing DB) or SQLite backup() cookie change.
    if before.db_identity is not None and after.db_identity != before.db_identity:
        return True
    before_cookie, after_cookie = _revision_cookie(before.sig), _revision_cookie(after.sig)
    if before_cookie is not None and after_cookie is not None and before_cookie != after_cookie:
        return True
    return before.fingerprints is None


def _has_lineage_transition(
    changed_ids: list[str],
    before_fps: Mapping[str, SessionFingerprint],
    after_fps: Mapping[str, SessionFingerprint],
) -> bool:
    for sid in changed_ids:
        after_fp = after_fps[sid]
        before_fp = before_fps.get(sid)
        if after_fp.end_reason == "compression" and (before_fp is None or before_fp.end_reason != "compression"):
            return True
        if before_fp is None and after_fp.parent_session_id and not _is_tree_excluded_worker(after_fp):
            return True
    return False


def _affects_project_tree(
    sid: str,
    before_fps: Mapping[str, SessionFingerprint],
    current: Mapping[str, SessionFingerprint],
) -> bool:
    after_fp = current[sid]
    before_fp = before_fps.get(sid)
    if _is_tree_excluded_worker(after_fp) and (before_fp is None or _is_tree_excluded_worker(before_fp)):
        return False
    return before_fp is None or before_fp.placement != after_fp.placement
class ChangeNoticeLog:
    """Thread-safe per-profile monotonic sequence counters.

    Watermarks are retained for the lifetime of the current replay epoch so a
    returning profile never resets back to ``seq=1`` while connected clients
    still hold a higher watermark for the same epoch.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions_seq: dict[str, int] = {}
        self._projects_seq: dict[str, int] = {}

    def _bump_counter(self, table: dict[str, int], key: str) -> int:
        seq = table.get(key, 0) + 1
        table[key] = seq
        return seq

    def next_sessions_seq(self, profile: str) -> int:
        with self._lock:
            return self._bump_counter(self._sessions_seq, profile)

    def next_projects_seq(self, profile: str) -> int:
        with self._lock:
            return self._bump_counter(self._projects_seq, profile)

    def reset(self) -> None:
        with self._lock:
            self._sessions_seq.clear()
            self._projects_seq.clear()


def diff_profile_sessions(
    profile: str,
    before: ProfileSessionSig | None,
    after: ProfileSessionSig | None,
    log: ChangeNoticeLog,
) -> dict[str, Any] | None:
    """Compute one ``ProfileSessionsChangePayload`` dict for a moved profile and update ``after``'s baseline.

    A store that keeps its change journal reads only the rows named since the baseline's revision. When the
    journal cannot cover that span, or names more than ``MAX_DELTA_SESSION_IDS`` rows, the store (its most
    recently active rows when over ``MAX_TRACKED_ROWS``) is read again. A large store then falls back to a
    full refresh unless the journal covers the span; any store does when it crosses the window size.
    """
    before_fps = before.fingerprints if before is not None else None
    since = before.revision if before is not None else None
    # The journal's rows alone answer only while both sides carry a trigger-kept revision: a trigger replaced
    # between its DROP and its CREATE lets a write commit unjournaled, and a window read that sees the trigger
    # back would then answer with no journal rows at all. A pair that is a full refresh anyway reads a new baseline.
    touched_only = (
        not _requires_full_refresh(before, after)
        and before is not None
        and after is not None
        and _revision_cookie(before.sig) is not None
        and _revision_cookie(after.sig) is not None
    )
    window = (
        _read_session_window(after.db_path, before_fps or (), since, touched_only=touched_only)
        if after is not None else None
    )
    if window is not None and window.partial and after is not None and before is not None and window.overflow != before.truncated:
        # Crossing the window size is a full refresh, which needs a new baseline rather than the journal's rows.
        window = _read_session_window(after.db_path, before_fps or (), since)
    if after is not None:
        after.fingerprints = None if window is None else window.rows
        after.revision = None if window is None else window.revision
        after.truncated = window is not None and window.overflow

    full_refresh = {"profile": profile, "full_refresh": True, "tree_changed": True}
    if (
        _requires_full_refresh(before, after)
        or window is None
        or window.outside is None
        or before is None
        or after is None
        # A window only sees what the journal names, so both sides need a trigger-kept revision; entering or
        # leaving the digest fallback (a missing trigger) cannot vouch for writes to older rows.
        or (window.overflow and (
            window.touched is None or _revision_cookie(before.sig) is None or _revision_cookie(after.sig) is None
        ))
        or window.overflow != before.truncated  # crossing the window size: the old baseline cannot vouch for it
    ):
        return {**full_refresh, "seq": log.next_sessions_seq(profile)}

    assert before_fps is not None
    if window.partial:
        # Every row the journal did not name still stands as the baseline recorded it.
        touched = window.touched or frozenset()
        carried = {**{sid: fp for sid, fp in before_fps.items() if sid not in touched}, **window.rows}
        if len(carried) > 2 * MAX_TRACKED_ROWS:  # a large store's new chats pile up: keep the last written
            carried = dict(list(carried.items())[-MAX_TRACKED_ROWS:])
        after.fingerprints = carried
    current = {**window.outside, **window.rows}
    changed_ids = sorted(sid for sid, fp in current.items() if before_fps.get(sid) != fp)
    # A partial window vouches only for the rows the journal touched; a full one for every baseline row too.
    candidates = (window.touched or ()) if window.partial else (*before_fps, *(window.touched or ()))
    # A complete baseline never held a chat created and deleted since: no client heard of it.
    deleted_ids = sorted({sid for sid in candidates if sid not in current and (before.truncated or sid in before_fps)})

    if not changed_ids and not deleted_ids:
        # Revision moved and reverted within the floor window; nothing visible differs.
        return None

    if (
        len(changed_ids) + len(deleted_ids) > MAX_DELTA_SESSION_IDS
        or _has_lineage_transition(changed_ids, before_fps, current)
    ):
        return {**full_refresh, "seq": log.next_sessions_seq(profile)}

    tree_changed = any(
        (fp := before_fps.get(sid)) is None or not _is_tree_excluded_worker(fp)
        for sid in deleted_ids
    ) or any(_affects_project_tree(sid, before_fps, current) for sid in changed_ids)
    entry: dict[str, Any] = {
        "profile": profile,
        "seq": log.next_sessions_seq(profile),
        "full_refresh": False,
        "tree_changed": tree_changed,
    }
    if changed_ids:
        entry["session_ids"] = changed_ids
    if deleted_ids:
        entry["deleted_ids"] = deleted_ids
    return entry
