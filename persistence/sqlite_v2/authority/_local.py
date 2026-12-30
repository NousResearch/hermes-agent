"""Local creation receipts on sqlite-v2: a local conversation's ``create`` receipt (key ``create:<creation id>``,
``result_json`` the stored receipt) names its segments (``lineage``, the creation id alone when absent) and its current
target (``entry.session_id``). A segment finds its conversation through its origin's ``chat_id``, the creation id
every segment of a local conversation carries.

The lineage and target are read from the receipt's typed cells (``r_lineage``, ``r_target``) through the creation
receipts' covering index, never by decoding the stored body (most of it the creation policy). Every writer stores a JSON
object as a create receipt's body (``bindings.receipt.put``, ``runtime.local.receipt.put``, ``bindings.receipt.set``,
the profile repair's rewrite of an existing object, and the migration, which carries only a legacy receipt that decodes
to an object), so a receipt's presence is the decoded receipt's object test.
"""

from __future__ import annotations

import json
from typing import Any, NamedTuple, Optional

from .. import sql_registry

__all__ = ["CREATE_PREFIX", "CreateCells", "create_cells", "local_lineage_ids", "local_lineage_owner",
           "local_receipt", "receipt_target"]

#: The key prefix of a local conversation's creation receipt.
CREATE_PREFIX = "create:"

_RECEIPT = sql_registry.declare(
    "local.receipt", "hot read", "SELECT result_json FROM receipts WHERE key = ?1 AND kind = 'create'")
_CELLS = sql_registry.declare(
    "local.receipt.cells", "hot read",
    "SELECT r_target, r_lineage FROM receipts INDEXED BY receipts_create_cover WHERE key = ?1 AND kind = 'create'",
    reason="one creation receipt's typed target and lineage by the creation receipts' covering index (no body read)",
    expect="COVERING INDEX receipts_create_cover (key=?)")
_ORIGIN_CHAT = sql_registry.declare(
    "local.origin_chat", "hot read", "SELECT chat_id FROM session_origins WHERE session_id = ?1")


class CreateCells(NamedTuple):
    """A creation receipt's typed cells: its ``entry.session_id`` when a non-empty string, its ``lineage`` when a
    list."""

    target: Optional[str]
    lineage: Optional[list[Any]]


def local_receipt(conn: Any, creation_id: str) -> Optional[dict[str, Any]]:
    """The decoded creation receipt of ``creation_id``, or None when it has none (or it does not decode to an
    object)."""
    row = conn.execute(_RECEIPT, (CREATE_PREFIX + creation_id,)).fetchone()
    if row is None or row[0] is None:
        return None
    try:
        value = json.loads(row[0])
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def create_cells(conn: Any, creation_id: str) -> Optional[CreateCells]:
    """The typed cells of ``creation_id``'s creation receipt, or None when it has none."""
    row = conn.execute(_CELLS, (CREATE_PREFIX + creation_id,)).fetchone()
    if row is None:
        return None
    target, lineage = row
    if any(isinstance(cell, str) and "\ufffd" in cell for cell in row):
        # A typed cell may hold U+FFFD where the body holds a lone surrogate (``ddl.state._text``): the body says which.
        receipt = local_receipt(conn, creation_id)
        entry = receipt.get("entry") if receipt is not None else None
        target = entry.get("session_id") if isinstance(entry, dict) else None
        lineage = receipt.get("lineage") if receipt is not None else None
        return CreateCells(target if isinstance(target, str) and target else None,
                           lineage if isinstance(lineage, list) else None)
    return CreateCells(target if isinstance(target, str) and target else None,
                       json.loads(lineage) if isinstance(lineage, str) else None)


def receipt_target(cells: CreateCells, owner: str) -> str:
    """The receipt's current target: its entry's session, else the last lineage segment, else ``owner``."""
    if cells.target is not None:
        return cells.target
    lineage = cells.lineage
    if lineage and isinstance(lineage[-1], str) and lineage[-1]:
        return lineage[-1]
    return owner


def _lineage(cells: CreateCells, creation_id: str) -> list[str]:
    lineage = cells.lineage
    return [sid for sid in lineage if isinstance(sid, str)] if lineage is not None else [creation_id]


def _owner_cells(conn: Any, session_id: str) -> tuple[str, Optional[CreateCells]]:
    """``(owner, its cells)``: the creation id of the local conversation ``session_id`` is a segment of, else
    ``session_id`` itself (with its cells, None without a receipt)."""
    own = create_cells(conn, session_id)
    if own is not None:
        return session_id, own
    row = conn.execute(_ORIGIN_CHAT, (session_id,)).fetchone()
    owner = row[0] if row else None
    if owner and owner != session_id:
        cells = create_cells(conn, owner)
        if cells is not None and session_id in _lineage(cells, owner):
            return owner, cells
    return session_id, None


def local_lineage_owner(conn: Any, session_id: str) -> str:
    """The creation id of the local conversation ``session_id`` is a segment of, else ``session_id`` itself."""
    return _owner_cells(conn, session_id)[0]


def local_lineage_ids(conn: Any, session_id: str) -> set[str]:
    """Every id of ``session_id``'s local conversation: its creation id, the segments its receipt names and its
    current target; ``{session_id}`` for a session outside one."""
    owner, cells = _owner_cells(conn, session_id)
    ids = {session_id, owner}
    if cells is not None:
        ids.update(_lineage(cells, owner))
        if cells.target is not None:
            ids.add(cells.target)
    return ids
