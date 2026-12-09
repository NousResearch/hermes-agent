"""Parent-bound lineage intent shared by the reference repositories."""

from typing import Any, Mapping, Optional

from persistence.conversation.sessions import END_REASON_COMPRESSION, SessionLineageKind


def direct_lineage_kind(row: Mapping[str, Any]) -> SessionLineageKind:
    """Inherited intent is not a fork of this parent; absent origins retain legacy meaning."""
    origin = row.get("lineage_origin_id")
    if origin is not None and origin != row.get("parent_session_id"):
        return SessionLineageKind.NONE
    return row.get("lineage_kind", SessionLineageKind.NONE)


def continues_compression(child: Mapping[str, Any], parent: Optional[Mapping[str, Any]]) -> bool:
    """The continuation edge: the parent ended by compression and the child is not a tool session nor a branch, delegate or reset fork of it."""
    if parent is None or parent.get("end_reason") != END_REASON_COMPRESSION or child.get("source") == "tool":
        return False
    if direct_lineage_kind(child) not in (None, SessionLineageKind.NONE):
        return False
    config = child.get("model_config") or {}
    return all(config.get(marker) != parent["session_id"] for marker in ("_branched_from", "_delegate_from", "_reset_from"))


def pinned_tail(table: Mapping[str, Mapping[str, Any]]) -> set[str]:
    """Unpinned continuations a pinned segment covers."""
    tail: set[str] = set()
    frontier = [sid for sid, row in table.items() if row.get("pinned")]
    while frontier:
        parent = table[frontier.pop()]
        for sid, row in table.items():
            if sid not in tail and row.get("parent_session_id") == parent["session_id"] and continues_compression(row, parent):
                tail.add(sid)
                frontier.append(sid)
    return tail
