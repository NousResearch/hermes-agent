"""Re-fold split display generations by the recomputed display key, without holding the writer for the whole chat.

A compaction archives rows and never deletes them, so a long chat's history only grows, and folding it means a key
(a hash of the body) per row. :func:`check_display_keys` does that reading on a pooled reader before the write.
Inside the write, :func:`reconcile_display_orders` then visits only the rows whose slot can change. A row that keeps
its own slot and shares neither its key nor its uid with another shown row folds onto nothing, and nothing folds
onto it. The original of a carried message is not shown (its copy replaced it), so past tails cost nothing again.

Between the check and the write the store itself reports what moved: the ``messages_display_identity_update`` trigger
clears the key of a row whose keyed columns change (whichever process writes it), and a new row has a higher id.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any, Iterable, NamedTuple, Optional

from session_rules.turns import STEER_DISPLAY_KIND
from persistence.sqlite.conversation._store.messages_sql import ROW_BODY_BYTES_SQL, logger
from persistence.sqlite.conversation._store.sql_common import _id_chunks, _placeholders
from persistence.sqlite.conversation._store.uid_rows import uid_keys_source, uid_source

_KEY_COLUMNS = ("id", "role", "content", "timestamp", "tool_call_id", "tool_calls", "tool_name", "api_content",
                "display_kind", "display_metadata")
_COLUMNS = ", ".join((*_KEY_COLUMNS, "display_order", "display_identity", "message_uid", "absorbed_message_uids",
                      "_compressed_summary", "active", "compacted"))
_VISIBLE_SQL = "(active = 1 OR compacted = 1)"
# A removed steer row gets its identity again too (its slot is never read): one stored before the
# steer sidecar was keyed holds the prompt's identity, which the removed-row reads compare by.
_WALKED_SQL = f"(active = 1 OR compacted = 1 OR display_kind = '{STEER_DISPLAY_KIND}')"
_IDENTITY_INDEX = "idx_messages_display_identity"
_WALK_PAGE = 1000
_CHECK_PAGE = 128
_MAX_REKEYED = 2000  # more rows to key again than this (a chat from an older build): walk all of it, once
_CHECK_PAGE_BYTES = 1 << 20
# One result row per page. SQLite gives up the GIL at every row it returns, and beside a busy thread each return can
# wait a switch interval. ``%!.17g`` keeps every bit of the timestamp, which is part of the key. A page ends at 128
# rows or with the row that passes 1 MiB (``octet_length`` reads a row's header, not its body).
_BODY_BYTES_SQL = " + ".join(f"COALESCE(octet_length({column}), 0)" for column in ("content", "tool_calls", "api_content"))
_CHECK_SQL = (
    "SELECT json_group_array(json_array(" + ", ".join(
        "printf('%!.17g', timestamp)" if column == "timestamp" else column for column in _KEY_COLUMNS) +
    ", hex(display_identity), absorbed_message_uids IS NOT NULL, " + _VISIBLE_SQL + ")) "
    "FROM messages WHERE id IN (SELECT row_id FROM ("
    "SELECT row_id, SUM(size) OVER (ORDER BY row_id ROWS UNBOUNDED PRECEDING) - size AS before FROM ("
    f"SELECT id AS row_id, {_BODY_BYTES_SQL} AS size FROM messages INDEXED BY idx_messages_session_id "
    f"WHERE session_id = ? AND id > ? AND {_WALKED_SQL} ORDER BY id LIMIT {_CHECK_PAGE})) "
    f"WHERE before < {_CHECK_PAGE_BYTES})")


class DisplayCheck(NamedTuple):
    """Rows up to *upto* store the key they hash to, except *suspects* and rows without a stored key."""

    upto: int
    suspects: tuple[int, ...]


def check_display_keys(holder: Any, session_id: str) -> Optional[DisplayCheck]:
    """Compare every stored key of *session_id* with its row, on a pooled reader. ``None`` (no reader, a body
    JSON cannot carry, or a chat mostly without keys) makes the write walk the whole chat. Each page's read ends
    before it is hashed, so a WAL checkpoint never waits on this."""
    from persistence.sqlite.conversation._store.messages import _display_dedupe_key, _display_identity

    upto, unkeyed, suspects = 0, 0, []
    try:
        while True:
            with holder._read_ctx(pooled_only=True, pooled_wait=True) as conn:
                if conn is None or (not upto and uid_source(conn) is None):
                    return None
                page = conn.execute(_CHECK_SQL, (session_id, upto)).fetchone()[0]
            rows = json.loads(page)
            if not rows:
                return DisplayCheck(upto, tuple(suspects))
            for *values, stored, folds, visible in rows:
                row = dict(zip(_KEY_COLUMNS, values))
                row["timestamp"] = float(row["timestamp"])
                upto = max(upto, row["id"])
                if folds or (stored or not visible) and stored != _display_identity(
                        _display_dedupe_key(holder, row)).hex().upper():
                    suspects.append(row["id"])
                unkeyed += not stored
            if unkeyed + len(suspects) > _MAX_REKEYED:
                return None
    except (sqlite3.Error, ValueError, TypeError):
        logger.debug("display key check skipped for %s; the write walks the whole chat", session_id, exc_info=True)
        return None


def reconcile_display_orders(holder: Any, conn, session_id: str, check: Optional[DisplayCheck] = None) -> None:
    """Give every row of *session_id* the slot and key of its first copy. *check*: see the module docstring."""
    if check is not None and (by_uid := uid_source(conn)):
        pages = _rows_by_id(conn, _movable_ids(holder, conn, session_id, check, by_uid))
    else:
        pages = _all_rows(conn, session_id)
    _fold(holder, conn, session_id, pages)


def walked_body_bytes(conn, session_id: str) -> int:
    """The stored body bytes of every row a whole walk of *session_id* loads, summed in SQL without loading one."""
    return int(conn.execute(
        f"SELECT COALESCE(SUM({ROW_BODY_BYTES_SQL}), 0) FROM messages INDEXED BY idx_messages_session_id "
        f"WHERE session_id = ? AND {_WALKED_SQL}", (session_id,)).fetchone()[0])


def _all_rows(conn, session_id: str) -> Iterable[Iterable[Any]]:
    """Pages of rows, each streamed: a page of large bodies is never in memory at once."""
    last_id = 0

    def stream(rows):
        nonlocal last_id
        for row in rows:
            last_id = row["id"]
            yield row

    while True:
        page_start = last_id
        yield stream(conn.execute(
            f"SELECT {_COLUMNS} FROM messages INDEXED BY idx_messages_session_id "
            f"WHERE session_id = ? AND id > ? AND {_WALKED_SQL} ORDER BY id LIMIT {_WALK_PAGE}", (session_id, last_id)))
        if last_id == page_start:
            return


def _rows_by_id(conn, ids: Iterable[int]) -> Iterable[Iterable[Any]]:
    for chunk in _id_chunks(sorted(ids)):
        yield conn.execute(f"SELECT {_COLUMNS} FROM messages WHERE id IN ({_placeholders(chunk)}) AND {_WALKED_SQL} "
                           "ORDER BY id", chunk)


def _movable_ids(holder: Any, conn, session_id: str, check: DisplayCheck, by_uid: str) -> set[int]:
    """The rows whose slot or key can change, plus every row they can fold onto. *by_uid*: a ``uid_source``."""
    from persistence.sqlite.conversation._store.identity import _uid_list
    from persistence.sqlite.conversation._store.messages import _display_dedupe_key, _display_identity

    def ids(sql: str, *params: Any) -> set[int]:
        return set(json.loads(conn.execute(f"SELECT json_group_array(id) FROM ({sql})", params).fetchone()[0]))

    def ids_in(source: str, column: str, values: Iterable[Any]) -> set[int]:
        return {row[0] for chunk in _id_chunks(values) for row in conn.execute(
            f"SELECT m.id FROM {source.format('m')} WHERE m.session_id = ? AND m.{column} IN ({_placeholders(chunk)}) "
            f"AND m.{column} IS NOT NULL AND (m.active = 1 OR m.compacted = 1)", (session_id, *chunk))}

    # New rows, rows whose key was cleared or never stored, and the ones the check named.
    rekeyed = ids("SELECT id FROM messages INDEXED BY idx_messages_session_id WHERE session_id = ? AND id > ?",
                  session_id, check.upto)
    rekeyed |= ids("SELECT id FROM messages INDEXED BY idx_messages_display_backfill WHERE session_id = ? "
                   f"AND (display_order IS NULL OR display_identity IS NULL) AND {_VISIBLE_SQL}", session_id)
    rekeyed.update(check.suspects)
    # Off its own slot, or sharing a key or a uid with another shown row. Both scans walk an index and read at most a
    # row's header, never its body.
    shared = ids("SELECT m.id FROM (SELECT display_identity AS shared FROM messages "
                 f"INDEXED BY {_IDENTITY_INDEX} WHERE session_id = ? AND display_identity IS NOT NULL AND {_VISIBLE_SQL} "
                 "GROUP BY display_identity HAVING COUNT(*) > 1 OR MAX(display_order != id)) "
                 f"CROSS JOIN messages m INDEXED BY {_IDENTITY_INDEX} ON m.session_id = ? "
                 "AND m.display_identity = shared AND (m.active = 1 OR m.compacted = 1)", session_id, session_id)
    # Rows taken back do not count: the original of every message a compaction ever carried has its copy's uid.
    copies = conn.execute(
        "SELECT json_group_array(json(copies)) FROM (SELECT json_group_array(m.id) AS copies FROM ("
        f"SELECT message_uid AS shared FROM {uid_keys_source(conn)} "
        "WHERE session_id = ? AND message_uid IS NOT NULL GROUP BY message_uid HAVING COUNT(*) > 1) "
        f"CROSS JOIN {by_uid.format('m')} WHERE m.session_id = ? AND m.message_uid IS NOT NULL AND m.message_uid = shared "
        "AND (m.active = 1 OR m.compacted = 1) GROUP BY shared HAVING COUNT(*) > 1)", (session_id, session_id)).fetchone()[0]
    shared.update(row_id for group in json.loads(copies) for row_id in group)
    movable, pending = rekeyed | shared, rekeyed | shared
    # What those can fold onto: the first copy of a uid they carry, the owner of a slot they point at, and the
    # rows that already store the key they are about to get.
    while pending:
        uids: set[str] = set()
        slots: set[int] = set()
        keys: set[bytes] = set()
        for rows in _rows_by_id(conn, pending):
            for row in rows:
                uids.update(uid for uid in (row["message_uid"], *_uid_list(row["absorbed_message_uids"])) if uid)
                if row["display_order"] is not None:
                    slots.add(row["display_order"])
                if row["id"] in rekeyed:
                    keys.add(_display_identity(_display_dedupe_key(holder, row)))
        pending = (ids_in(by_uid, "message_uid", uids)
                   | ids_in(f"messages AS {{0}} INDEXED BY {_IDENTITY_INDEX}", "display_identity", keys)
                   | ids_in("messages AS {0} INDEXED BY idx_messages_session_id", "id", slots)) - movable
        movable |= pending
    return movable


def _fold(holder: Any, conn, session_id: str, pages: Iterable[Iterable[Any]]) -> None:
    from persistence.sqlite.conversation._store.messages import (
        _display_dedupe_key, _display_identity, _fold_summary_carrier, _restated_uids,
    )

    first_id: dict[bytes, int] = {}
    uid_identity: dict[str, bytes] = {}  # message_uid -> its first copy's identity (the carrier rule)
    uid_slots: dict[tuple[str, bytes], int] = {}
    multiple = {r[0] for r in conn.execute(
        "SELECT message_uid FROM messages WHERE session_id = ? AND active = 1 AND message_uid IS NOT NULL "
        "GROUP BY message_uid HAVING COUNT(*) > 1", (session_id,))}
    owners: dict[int, str] = {}
    for rows in pages:
        updates = []
        for row in rows:
            row_id = row["id"]
            identity = _display_identity(_display_dedupe_key(holder, row))
            if not row["active"] and not row["compacted"]:
                if identity != row["display_identity"]:
                    updates.append((row["display_order"], identity, row_id))
                continue
            identity = _fold_summary_carrier(row, identity, uid_identity)
            if not row["active"] and (row["display_order"] or 0) > row_id:
                continue  # explicitly linked legacy display copy
            kept = row["display_order"] if row["display_identity"] == identity else None
            order = first_id.setdefault(identity, row_id if kept is None else kept)
            # A payload hash can point at a different turn on the same clock tick. Preserve
            # legacy carriers but never assign an identified message another uid's slot.
            if uid := row["message_uid"]:
                if order in owners and owners[order] != uid and not _restated_uids(row):
                    order = row_id
                order = uid_slots.setdefault((uid, identity), order)
                owners.setdefault(order, uid)
            if not uid or (row["active"] and uid in multiple):
                order = row_id
            if order != row["display_order"] or identity != row["display_identity"]:
                updates.append((order, identity, row_id))
        conn.executemany(
            "UPDATE messages SET display_order = ?, display_identity = ? WHERE id = ?", updates)
