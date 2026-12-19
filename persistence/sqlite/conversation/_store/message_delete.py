"""Per-message and per-exchange deletion with tool-call and compression-lineage cleanup."""

from __future__ import annotations

from typing import Any

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.identity import _uid_list
from persistence.sqlite.conversation._store.messages import (
    _check_transcript_write_guards,
    _is_explicit_fork_child_row,
)
from persistence.sqlite.conversation._store.messages_sql import (
    _parse_tool_calls,
    _tool_calls_len,
)
from persistence.sqlite.conversation._store.sql_common import _placeholders


_DELETE_BOOKKEEPING_ROLES = ("system", "session_meta")

_LINEAGE_SESSION_SQL = "SELECT id, parent_session_id, end_reason, source, model_config FROM sessions WHERE id = ?"

_DELETE_ROWS_SQL = (
    "SELECT id, active, role, tool_calls, tool_call_id, message_uid, absorbed_message_uids, _compressed_summary "
    "FROM messages WHERE session_id = ? ORDER BY id"
)


def _extract_tool_call_ids(raw_tool_calls: Any) -> set[str]:
    """Return all non-empty string tool-call ids declared by an assistant row's ``tool_calls`` column."""
    parsed = _parse_tool_calls(raw_tool_calls)
    if not isinstance(parsed, list):
        return set()
    ids: set[str] = set()
    for tc in parsed:
        if isinstance(tc, dict):
            tc_id = tc.get("id")
            if isinstance(tc_id, str) and tc_id:
                ids.add(tc_id)
    return ids


def _is_exchange_boundary_row(row: Any) -> bool:
    """True for bookkeeping rows (``system``/``session_meta``/``_compressed_summary``) that must
    not be absorbed into an adjacent exchange deletion."""
    return row["role"] in _DELETE_BOOKKEEPING_ROLES or bool(row["_compressed_summary"])


def _select_exchange_ids(rows: list[Any], target_idx: int) -> set[int]:
    """Select the exchange row ids containing *target_idx* without consuming ``system``,
    ``session_meta``, or ``_compressed_summary`` rows."""
    target = rows[target_idx]
    if _is_exchange_boundary_row(target):
        return {int(target["id"])}
    start = target_idx
    while start > 0 and rows[start]["role"] != "user":
        if _is_exchange_boundary_row(rows[start - 1]):
            break
        start -= 1
    end = target_idx + 1
    while end < len(rows) and rows[end]["role"] != "user" and not _is_exchange_boundary_row(rows[end]):
        end += 1
    return {int(rows[i]["id"]) for i in range(start, end)}


def _compression_ancestor_ids_on(holder: StoreHolder, conn, session_id: str) -> list[str]:
    """Verified compression ancestors of *session_id* (parent-first, excluding *session_id*) read on
    the caller's write connection so lineage cleanup commits in the same transaction."""
    row = conn.execute(_LINEAGE_SESSION_SQL, (session_id,)).fetchone()
    if row is None:
        return []
    current = dict(row)
    if _is_explicit_fork_child_row(holder, current, include_reset=True):
        return []
    ancestors: list[str] = []
    seen = {session_id}
    for _ in range(1000):
        parent_id = current.get("parent_session_id")
        if not parent_id or parent_id in seen or _is_explicit_fork_child_row(holder, current, include_reset=True):
            break
        parent_row = conn.execute(_LINEAGE_SESSION_SQL, (parent_id,)).fetchone()
        if parent_row is None:
            break
        parent = dict(parent_row)
        if parent.get("end_reason") != "compression":
            break
        ancestors.append(parent_id)
        seen.add(parent_id)
        current = parent
    return ancestors


def _row_uids(row: Any) -> set[str]:
    """All non-empty message uids represented by *row* (its own ``message_uid`` plus absorbed uids)."""
    uids: set[str] = set()
    uid = row["message_uid"]
    if uid:
        uids.add(str(uid))
    uids.update(_uid_list(row["absorbed_message_uids"]))
    return uids


def _expand_delete_ids(all_rows: list[Any], initial_ids: set[int]) -> set[int]:
    """Expand *initial_ids* across all session rows (active and archived) to preserve tool-call pairing
    and remove copies sharing ``message_uid``."""
    all_delete_ids: set[int] = set(initial_ids)
    tc_ids: set[str] = set()
    uids: set[str] = set()
    row_tc_map: dict[int, set[str]] = {
        int(row["id"]): _extract_tool_call_ids(row["tool_calls"])
        for row in all_rows
        if row["role"] == "assistant"
    }

    changed = True
    while changed:
        changed = False
        for row in all_rows:
            rid = int(row["id"])
            if rid not in all_delete_ids:
                continue
            r_uids = _row_uids(row)
            if not r_uids.issubset(uids):
                uids.update(r_uids)
                changed = True
            role = row["role"]
            if role == "assistant":
                r_tcs = row_tc_map.get(rid, set())
                if not r_tcs.issubset(tc_ids):
                    tc_ids.update(r_tcs)
                    changed = True
            elif role == "tool" and row["tool_call_id"]:
                tc_id = str(row["tool_call_id"])
                if tc_id not in tc_ids:
                    tc_ids.add(tc_id)
                    changed = True

        for row in all_rows:
            rid = int(row["id"])
            if rid in all_delete_ids:
                continue
            uid = row["message_uid"]
            if uid and str(uid) in uids:
                all_delete_ids.add(rid)
                changed = True
                continue
            role = row["role"]
            if role == "assistant":
                r_tcs = row_tc_map.get(rid, set())
                if r_tcs and (r_tcs & tc_ids):
                    all_delete_ids.add(rid)
                    tc_ids.update(r_tcs)
                    changed = True
            elif role == "tool" and row["tool_call_id"] and str(row["tool_call_id"]) in tc_ids:
                all_delete_ids.add(rid)
                changed = True

    return all_delete_ids


def _delete_session_rows_and_recount(conn, session_id: str, all_rows: list[Any], delete_ids: set[int]) -> list[Any]:
    """Delete *delete_ids* from *session_id*, recompute counters, bump ``transcript_revision``, and
    return the remaining active rows."""
    ordered_ids = sorted(delete_ids)
    conn.execute(
        f"DELETE FROM messages WHERE session_id = ? AND id IN ({_placeholders(ordered_ids)})",
        [session_id, *ordered_ids],
    )
    remaining_active = [r for r in all_rows if r["active"] and int(r["id"]) not in delete_ids]
    remaining_tool_calls = sum(_tool_calls_len(r["tool_calls"], scalar=1) for r in remaining_active)
    conn.execute(
        "UPDATE sessions SET message_count = ?, tool_call_count = ?, "
        "transcript_revision = transcript_revision + 1 WHERE id = ?",
        (len(remaining_active), remaining_tool_calls, session_id),
    )
    return remaining_active


def _find_target_owner(
    conn,
    lineage_ids: list[str],
    row_id: int,
) -> tuple[str | None, list[Any], Any | None, list[Any]]:
    """Locate *row_id* across *lineage_ids* (tip-first), returning ``(owner_id, owner_rows, target_row, tip_rows)``."""
    tip_rows = conn.execute(_DELETE_ROWS_SQL, (lineage_ids[0],)).fetchall()
    for seg_id in lineage_ids:
        seg_rows = tip_rows if seg_id == lineage_ids[0] else conn.execute(_DELETE_ROWS_SQL, (seg_id,)).fetchall()
        target_row = next((r for r in seg_rows if int(r["id"]) == row_id), None)
        if target_row is not None:
            return seg_id, seg_rows, target_row, tip_rows
    return None, [], None, tip_rows


def _collect_new_uids(rows: list[Any], deleted_ids: set[int], seen_uids: set[str]) -> set[str]:
    """Collect any previously unseen ``message_uid`` / ``absorbed_message_uids`` from *deleted_ids*."""
    new_uids: set[str] = set()
    for row in rows:
        if int(row["id"]) not in deleted_ids:
            continue
        for uid in _row_uids(row):
            if uid not in seen_uids:
                seen_uids.add(uid)
                new_uids.add(uid)
    return new_uids


def _propagate_lineage_uids(
    conn,
    lineage_ids: list[str],
    tip_session_id: str,
    tip_active: list[Any],
    initial_uids: set[str],
    total_deleted_ids: set[int],
) -> list[Any]:
    """Delete matching ``message_uid`` copies across all verified compression-lineage segments."""
    seen_uids = set(initial_uids)
    pending_uids = set(initial_uids)
    while pending_uids:
        uid_list = sorted(pending_uids)
        pending_uids.clear()
        for seg_id in lineage_ids:
            seg_matches = conn.execute(
                f"SELECT id FROM messages WHERE session_id = ? AND message_uid IN ({_placeholders(uid_list)})",
                [seg_id, *uid_list],
            ).fetchall()
            if not seg_matches:
                continue
            seg_rows = conn.execute(_DELETE_ROWS_SQL, (seg_id,)).fetchall()
            seg_delete_ids = _expand_delete_ids(seg_rows, {int(r["id"]) for r in seg_matches})
            seg_remaining = _delete_session_rows_and_recount(conn, seg_id, seg_rows, seg_delete_ids)
            if seg_id == tip_session_id:
                tip_active = seg_remaining
            total_deleted_ids.update(seg_delete_ids)
            pending_uids.update(_collect_new_uids(seg_rows, seg_delete_ids, seen_uids))
    return tip_active


def delete_message(
    holder: StoreHolder,
    session_id: str,
    row_id: int,
    *,
    scope: str = "message",
    reject_active_turn_lease: bool = True,
    reject_active_compression_lock: bool = True,
) -> dict[str, Any]:
    """Permanently delete a specific message (or its enclosing user exchange when ``scope='exchange'``)
    from *session_id* or its verified compression ancestors without removing later messages. Preserves
    tool-call pairing across active and archived rows, preserves ``system``/``session_meta``/
    ``_compressed_summary`` bookkeeping rows, removes any compaction-archived and compression-lineage copies sharing
    ``message_uid`` (never crossing explicit fork boundaries), recomputes session counters, and bumps
    ``transcript_revision`` in one write transaction under the transcript write guards."""
    if scope not in ("message", "exchange"):
        raise ValueError(f"Unsupported delete scope {scope!r}; expected 'message' or 'exchange'")
    if not session_id or isinstance(row_id, bool) or not isinstance(row_id, int) or row_id <= 0:
        return {"deleted_ids": [], "remaining_message_count": 0, "has_compressed_summary": False}

    def _do(conn) -> dict[str, Any]:
        _check_transcript_write_guards(
            holder,
            conn,
            session_id,
            None,
            reject_active_turn_lease=reject_active_turn_lease,
            reject_active_compression_lock=reject_active_compression_lock,
        )
        ancestors = _compression_ancestor_ids_on(holder, conn, session_id)
        lineage_ids = [session_id, *ancestors]
        owner_id, owner_rows, target_row, tip_rows = _find_target_owner(conn, lineage_ids, row_id)
        tip_active = [r for r in tip_rows if r["active"]]
        if target_row is None or owner_id is None:
            return {
                "deleted_ids": [],
                "remaining_message_count": len(tip_active),
                "has_compressed_summary": any(bool(r["_compressed_summary"]) for r in tip_active),
            }

        if scope == "exchange":
            owner_active = [r for r in owner_rows if r["active"]]
            partition = owner_active if target_row["active"] else [r for r in owner_rows if not r["active"]]
            target_idx = next(i for i, r in enumerate(partition) if int(r["id"]) == row_id)
            initial_ids = _select_exchange_ids(partition, target_idx)
        else:
            initial_ids = {row_id}

        owner_delete_ids = _expand_delete_ids(owner_rows, initial_ids)
        owner_remaining = _delete_session_rows_and_recount(conn, owner_id, owner_rows, owner_delete_ids)
        if owner_id == session_id:
            tip_active = owner_remaining

        total_deleted_ids: set[int] = set(owner_delete_ids)
        deleted_uids = _collect_new_uids(owner_rows, owner_delete_ids, set())
        if deleted_uids:
            tip_active = _propagate_lineage_uids(
                conn, lineage_ids, session_id, tip_active, deleted_uids, total_deleted_ids,
            )

        return {
            "deleted_ids": sorted(total_deleted_ids),
            "remaining_message_count": len(tip_active),
            "has_compressed_summary": any(bool(r["_compressed_summary"]) for r in tip_active),
        }

    return holder._execute_write(_do)
