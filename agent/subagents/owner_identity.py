"""Which conversation and profile own a delegated child: its durable owner id and its profile home.

Separate from ``registry``: a v1.0.8 process that outlives ``hermes update`` keeps its old ``registry`` in memory and
loads ``continuation`` from the new files, so names added to ``registry`` would fail ``delegate_task(action='continue')``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from agent.agent_init_session import agent_interface
from agent.runtime_session_store import call_off_event_loop

logger = logging.getLogger("agent.subagents.spawn")  # log-record parity with the origin module


def profile_home(parent_agent: Any, store: Any = None) -> Optional[Path]:
    """Resolve the owning profile home from bound persistence/store state rather than ambient env."""
    for candidate in (store, getattr(parent_agent, "persistence", None)):
        prof_dir = getattr(getattr(candidate, "scope", None), "profile_dir", None)
        if isinstance(prof_dir, (str, Path)):
            return Path(prof_dir)
    db = getattr(parent_agent, "_session_db", None)
    db_path = getattr(db, "db_path", None)
    if isinstance(db_path, (str, Path)):
        return Path(db_path).parent
    return None


def durable_owner_id(
    session_id: Optional[str], parent_agent: Any, store: Any = None, *, strict: bool = False,
) -> str:
    """The durable identity of the conversation *session_id* belongs to: the root of its compression chain
    (including tool-source rotations), read from *store*, the parent's storage handle, or legacy ``_session_db``.
    Only validated compression hops are walked, so a fork, branch, delegate child or another conversation is its
    own root and never inherits this one's children. When ``strict=True``, lookup failures raise instead of
    falling back to *session_id*."""
    sid = str(session_id or "")
    if not sid:
        return ""
    try:
        if store is None:
            store = agent_interface(parent_agent)
        if store is not None:
            chain = tuple(call_off_event_loop(store.lineage.lineage, sid))
            root = str(chain[0]) if chain else sid
            if root == sid:
                tool_root = call_off_event_loop(store.lineage.tool_rotation_root, sid)
                if tool_root:
                    root = str(tool_root)
            return root
        db = getattr(parent_agent, "_session_db", None)
        chain = tuple(call_off_event_loop(db.get_compression_lineage, sid)) if db is not None else ()
        root = str(chain[0]) if chain else sid
        if root == sid and db is not None and hasattr(db, "get_tool_rotation_root"):
            tool_root = call_off_event_loop(db.get_tool_rotation_root, sid)
            if tool_root:
                root = str(tool_root)
        return root
    except Exception:
        logger.debug("compression lineage lookup failed for %s", sid, exc_info=True)
        if strict:
            raise
        return sid
