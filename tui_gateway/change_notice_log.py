"""Per-profile change-notice attribution and monotonic sequencing (S5).

Keeps ``tui_gateway/change_watcher.py``'s ``sessions.changed`` and ``projects.changed`` payloads
profile- and chat-scoped; the only DB writes it relies on are the revision triggers' change journal:

- Idle watch ticks stay O(profiles) stat-only (handled by ``change_watcher._db_content_sig``).
- Heartbeat-only writes hit ``session_projection_revision()`` and never reach this module.
- Only when a profile's session projection actually moves (and outside the broadcast floor) do we
  read its compact projection fingerprints via a tracked read-only SQLite connection (HX015), diff
  against the last-broadcast snapshot for that profile, and assign a monotonic per-profile ``seq``.
- A store over 10,000 rows diffs its most recently active rows, and names writes to older rows from the
  trigger-written change journal (the rows each revision bump touched since the last broadcast).
- Unreadable/foreign DBs, file swaps/restores, bulk changes (> 64 rows), a journal that does not cover the
  revision span (pruned, or a revision trigger missing on either side), crossing the 10,000-row window, and compression-lineage rotations fall back to ``full_refresh=True``.
"""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from collections.abc import Collection, Iterable
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

from hermes_cli.sqlite_safe_read import UntrackableConnectionError, connect_tracked
from persistence.housekeeping.maintenance import (
    SESSION_CHANGE_JOURNAL,
    SESSION_PROJECTION_FIELDS,
    SESSIONS_LIST_REVISION_KEY,
    SESSIONS_LIST_REVISION_TRIGGERS,
)
from sqlite_support import read_only_db_uri

MAX_TRACKED_ROWS = 10_000
MAX_DELTA_SESSION_IDS = 64

_PLACEMENT_FIELDS = frozenset({
    "archived", "cwd", "git_branch", "git_repo_root", "hidden", "parent_session_id", "project_id", "source",
})
_MTIME_FALLBACK_TAG = "mtime-fallback"


@dataclass(frozen=True, slots=True)
class RowFingerprint:
    """Compact per-session digest used to detect changed rows and structural tree moves."""

    content: bytes
    placement: bytes
    end_reason: str = ""
    parent_session_id: str = ""


@dataclass(slots=True)
class ProfileSessionSig:
    """Per-profile signature stored in ``_change_sigs['sessions.changed']``.

    ``fingerprints`` is excluded from equality so ``_sessions_sig()`` stays O(1) revision-only
    and never scans the table; fingerprints are populated on seed and on actual broadcasts only.
    """

    db_path: Path | None
    db_identity: tuple[int, int] | None
    sig: Any
    fingerprints: dict[str, RowFingerprint] | None = field(default=None, compare=False)
    # Read in the same snapshot as ``fingerprints``: the list revision they reflect (None when the store keeps
    # no change journal) and whether they are only the recent window of a larger store.
    revision: int | None = field(default=None, compare=False)
    truncated: bool = field(default=False, compare=False)

    def inherit_baseline(self, prev: ProfileSessionSig) -> None:
        self.fingerprints, self.revision, self.truncated = prev.fingerprints, prev.revision, prev.truncated


def _digest_tuple(values: tuple[Any, ...]) -> bytes:
    h = hashlib.blake2b(digest_size=12)
    h.update(repr(values).encode("utf-8", "backslashreplace"))
    return h.digest()


class _SessionWindow(NamedTuple):
    """Fingerprints of the most recently active rows, plus rows that left that window since the last read."""

    rows: dict[str, RowFingerprint]
    # Previously tracked or journaled rows outside ``rows`` that still exist; ``None`` when too many to recheck.
    left: dict[str, RowFingerprint] | None
    truncated: bool
    revision: int | None = None
    # Rows the journal says changed since the caller's revision; ``None`` when it cannot prove the whole span.
    touched: frozenset[str] | None = None


def read_session_fingerprints(
    db_path: Path | None,
    *,
    busy_timeout_s: float = 0.05,
    max_rows: int = MAX_TRACKED_ROWS,
) -> dict[str, RowFingerprint] | None:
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
    sig.truncated = window is not None and window.truncated


def _read_session_window(
    db_path: Path | None,
    tracked_ids: Collection[str],
    since_revision: int | None = None,
    *,
    busy_timeout_s: float = 0.05,
    max_rows: int = MAX_TRACKED_ROWS,
) -> _SessionWindow | None:
    if db_path is None or not db_path.is_file():
        return _SessionWindow({}, {}, False)
    try:
        uri = read_only_db_uri(db_path)
        with closing(connect_tracked(uri, uri=True, timeout=busy_timeout_s, tracking_path=db_path)) as conn:
            conn.execute("PRAGMA query_only = ON")
            conn.execute(f"PRAGMA busy_timeout = {max(1, int(busy_timeout_s * 1000))}")
            available = {row[1] for row in conn.execute("PRAGMA table_info(sessions)")}
            if "id" not in available:
                return None
            fields = tuple(col for col in SESSION_PROJECTION_FIELDS if col in available)
            if not fields:
                return None
            return _scan_window(conn, fields, available, tracked_ids, since_revision, max_rows)
    except (sqlite3.Error, OSError, UntrackableConnectionError):
        return None


def _has_overflow_row(conn: sqlite3.Connection, max_rows: int) -> bool:
    """Index-only existence probe at ``OFFSET max_rows``: does the table outgrow the window?"""
    return conn.execute(
        "SELECT 1 FROM sessions LIMIT 1 OFFSET ?", (max(0, max_rows),),
    ).fetchone() is not None


def _journal_revision(conn: sqlite3.Connection) -> int | None:
    """The list revision, when the store keeps the change journal and every trigger that bumps and journals it."""
    names = (SESSION_CHANGE_JOURNAL, *SESSIONS_LIST_REVISION_TRIGGERS)
    found = conn.execute(
        f"SELECT COUNT(*) FROM sqlite_schema WHERE name IN ({', '.join('?' * len(names))})", names,
    ).fetchone()[0]
    if found != len(names):  # an older build or an interrupted trigger replacement: bumps may go unjournaled
        return None
    row = conn.execute("SELECT CAST(value AS INTEGER) FROM state_meta WHERE key = ?", (SESSIONS_LIST_REVISION_KEY,)).fetchone()
    return 0 if row is None else int(row[0])


def _journaled_ids(conn: sqlite3.Connection, since: int | None, revision: int | None) -> frozenset[str] | None:
    """Rows touched in revisions ``(since, revision]``; None unless every bump in that span is still journaled."""
    if since is None or revision is None or revision < since:
        return None
    rows = conn.execute(
        f"SELECT session_id FROM {SESSION_CHANGE_JOURNAL} WHERE revision > ? AND revision <= ?", (since, revision),
    ).fetchall()
    return frozenset(row[0] for row in rows) if len(rows) == revision - since else None


def _fingerprint_rows(rows: Iterable[tuple], fields: tuple[str, ...]) -> dict[str, RowFingerprint]:
    id_idx = fields.index("id")
    placement_indices = tuple(i for i, col in enumerate(fields) if col in _PLACEMENT_FIELDS)
    msg_idx = fields.index("message_count") if "message_count" in fields else -1
    end_idx = fields.index("end_reason") if "end_reason" in fields else -1
    parent_idx = fields.index("parent_session_id") if "parent_session_id" in fields else -1

    result: dict[str, RowFingerprint] = {}
    for row in rows:
        sid = row[id_idx]
        if not sid:
            continue
        placement_vals = tuple(row[i] for i in placement_indices)
        if msg_idx >= 0:
            placement_vals = (*placement_vals, bool((row[msg_idx] or 0) > 0))
        result[str(sid)] = RowFingerprint(
            content=_digest_tuple(row),
            placement=_digest_tuple(placement_vals),
            end_reason=str(row[end_idx] or "") if end_idx >= 0 else "",
            parent_session_id=str(row[parent_idx] or "") if parent_idx >= 0 else "",
        )
    return result


def _scan_window(
    conn: sqlite3.Connection,
    fields: tuple[str, ...],
    available: set[str],
    tracked_ids: Collection[str],
    since_revision: int | None,
    max_rows: int,
) -> _SessionWindow | None:
    started_txn = not conn.in_transaction
    if started_txn:
        conn.execute("BEGIN")
    try:
        columns = ", ".join(fields)
        revision = _journal_revision(conn)
        if not _has_overflow_row(conn, max_rows):
            rows = _fingerprint_rows(conn.execute(f"SELECT {columns} FROM sessions"), fields)
            return _SessionWindow(rows, {}, False, revision)
        if not {"last_activity_at", "started_at"} <= available:
            return None  # Legacy store without the activity index columns: no stable window to diff.
        # Walks idx_sessions_effective_activity, so only the window's rows are read and hashed.
        rows = _fingerprint_rows(conn.execute(
            f"SELECT {columns} FROM sessions "
            "ORDER BY COALESCE(last_activity_at, started_at) DESC, started_at DESC LIMIT ?",
            (max_rows,),
        ), fields)
        # A row that left the window is usually just older than newer activity, not deleted; a journaled
        # row outside it is a write the window cannot see.
        touched = _journaled_ids(conn, since_revision, revision)
        missing = sorted({sid for sid in (*tracked_ids, *(touched or ())) if sid not in rows})
        if len(missing) > MAX_DELTA_SESSION_IDS:
            return _SessionWindow(rows, None, True, revision, touched)
        left = _fingerprint_rows(conn.execute(
            f"SELECT {columns} FROM sessions WHERE id IN ({', '.join('?' * len(missing))})", missing,
        ), fields) if missing else {}
        return _SessionWindow(rows, left, True, revision, touched)
    finally:
        if started_txn and conn.in_transaction:
            conn.rollback()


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
    before_fps: dict[str, RowFingerprint],
    after_fps: dict[str, RowFingerprint],
) -> bool:
    for sid in changed_ids:
        after_fp = after_fps[sid]
        before_fp = before_fps.get(sid)
        if after_fp.end_reason == "compression" and (before_fp is None or before_fp.end_reason != "compression"):
            return True
        if before_fp is None and after_fp.parent_session_id:
            return True
    return False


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

    Profiles over ``MAX_TRACKED_ROWS`` diff their most recently active rows plus every row the change
    journal names since the baseline's revision; when the journal cannot cover that span, the store
    crosses the window size, or too many rows left the window, this falls back to a full refresh.
    """
    before_fps = before.fingerprints if before is not None else None
    window = (
        _read_session_window(after.db_path, before_fps or (), before.revision if before is not None else None)
        if after is not None else None
    )
    if after is not None:
        after.fingerprints = None if window is None else window.rows
        after.revision = None if window is None else window.revision
        after.truncated = window is not None and window.truncated

    full_refresh = {"profile": profile, "full_refresh": True, "tree_changed": True}
    if (
        _requires_full_refresh(before, after)
        or window is None
        or window.left is None
        or before is None
        or after is None
        # A window only sees what the journal names, so both sides need a trigger-kept revision; entering or
        # leaving the digest fallback (a missing trigger) cannot vouch for writes to older rows.
        or (window.truncated and (
            window.touched is None or _revision_cookie(before.sig) is None or _revision_cookie(after.sig) is None
        ))
        or window.truncated != before.truncated  # crossing the window size: the old baseline cannot vouch for it
    ):
        return {**full_refresh, "seq": log.next_sessions_seq(profile)}

    assert before_fps is not None
    current = {**window.left, **window.rows}
    changed_ids = sorted(sid for sid, fp in current.items() if before_fps.get(sid) != fp)
    deleted_ids = sorted({sid for sid in (*before_fps, *(window.touched or ())) if sid not in current})

    if not changed_ids and not deleted_ids:
        # Revision moved and reverted within the floor window; nothing visible differs.
        return None

    if (
        len(changed_ids) + len(deleted_ids) > MAX_DELTA_SESSION_IDS
        or _has_lineage_transition(changed_ids, before_fps, current)
    ):
        return {**full_refresh, "seq": log.next_sessions_seq(profile)}

    tree_changed = bool(deleted_ids) or any(
        sid not in before_fps or before_fps[sid].placement != current[sid].placement
        for sid in changed_ids
    )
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
