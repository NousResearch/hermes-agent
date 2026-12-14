"""Per-profile change-notice attribution and monotonic sequencing (S5).

Keeps ``tui_gateway/change_watcher.py``'s ``sessions.changed`` and ``projects.changed`` payloads
profile- and chat-scoped without adding DB writes or schema migrations:

- Idle watch ticks stay O(profiles) stat-only (handled by ``change_watcher._db_content_sig``).
- Heartbeat-only writes hit ``session_projection_revision()`` and never reach this module.
- Only when a profile's session projection actually moves (and outside the broadcast floor) do we
  read its compact projection fingerprints via a tracked read-only SQLite connection (HX015), diff
  against the last-broadcast snapshot for that profile, and assign a monotonic per-profile ``seq``.
- Unreadable/foreign DBs, file swaps/restores, bulk changes (> 64 rows), oversized stores
  (> 10,000 rows), and compression-lineage rotations cleanly fall back to ``full_refresh=True``.
"""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hermes_cli.sqlite_safe_read import UntrackableConnectionError, connect_tracked
from persistence.housekeeping.maintenance import SESSION_PROJECTION_FIELDS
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


def _digest_tuple(values: tuple[Any, ...]) -> bytes:
    h = hashlib.blake2b(digest_size=12)
    h.update(repr(values).encode("utf-8", "backslashreplace"))
    return h.digest()


def read_session_fingerprints(
    db_path: Path | None,
    *,
    busy_timeout_s: float = 0.05,
    max_rows: int = MAX_TRACKED_ROWS,
) -> dict[str, RowFingerprint] | None:
    """Read compact per-row fingerprints from ``db_path``'s ``sessions`` table.

    Returns ``{}`` when no DB file exists yet, or ``None`` when the DB is unreadable, lacks an
    ``id`` column, or exceeds ``max_rows`` (all of which fall back to ``full_refresh=True``).
    """
    if db_path is None or not db_path.is_file():
        return {}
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
            return _scan_fingerprints(conn, fields, max_rows)
    except (sqlite3.Error, OSError, UntrackableConnectionError):
        return None


def _has_overflow_row(conn: sqlite3.Connection, max_rows: int) -> bool:
    """Index-only existence probe at ``OFFSET max_rows`` so oversized stores bail before hashing."""
    return conn.execute(
        "SELECT 1 FROM sessions LIMIT 1 OFFSET ?", (max(0, max_rows),),
    ).fetchone() is not None


def _scan_fingerprints(
    conn: sqlite3.Connection, fields: tuple[str, ...], max_rows: int,
) -> dict[str, RowFingerprint] | None:
    started_txn = not conn.in_transaction
    if started_txn:
        conn.execute("BEGIN")
    try:
        # Check for overflow within the same read snapshot before fetching or hashing rows.
        if _has_overflow_row(conn, max_rows):
            return None

        id_idx = fields.index("id")
        placement_indices = tuple(i for i, col in enumerate(fields) if col in _PLACEMENT_FIELDS)
        msg_idx = fields.index("message_count") if "message_count" in fields else -1
        end_idx = fields.index("end_reason") if "end_reason" in fields else -1
        parent_idx = fields.index("parent_session_id") if "parent_session_id" in fields else -1

        result: dict[str, RowFingerprint] = {}
        cursor = conn.execute(f"SELECT {', '.join(fields)} FROM sessions LIMIT ?", (max_rows + 1,))
        for count, row in enumerate(cursor, 1):
            if count > max_rows:
                return None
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
    """Compute one ``ProfileSessionsChangePayload`` dict for a moved profile and update ``after``'s baseline."""
    after_fps = read_session_fingerprints(after.db_path) if after is not None else None
    if after is not None:
        after.fingerprints = after_fps

    if _requires_full_refresh(before, after) or after_fps is None:
        return {
            "profile": profile,
            "seq": log.next_sessions_seq(profile),
            "full_refresh": True,
            "tree_changed": True,
        }

    assert before is not None and before.fingerprints is not None
    before_fps = before.fingerprints
    changed_ids = sorted(sid for sid, fp in after_fps.items() if before_fps.get(sid) != fp)
    deleted_ids = sorted(sid for sid in before_fps if sid not in after_fps)

    if not changed_ids and not deleted_ids:
        # Revision moved and reverted within the floor window; nothing visible differs.
        return None

    if (
        len(changed_ids) + len(deleted_ids) > MAX_DELTA_SESSION_IDS
        or _has_lineage_transition(changed_ids, before_fps, after_fps)
    ):
        return {
            "profile": profile,
            "seq": log.next_sessions_seq(profile),
            "full_refresh": True,
            "tree_changed": True,
        }

    tree_changed = bool(deleted_ids) or any(
        sid not in before_fps or before_fps[sid].placement != after_fps[sid].placement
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
