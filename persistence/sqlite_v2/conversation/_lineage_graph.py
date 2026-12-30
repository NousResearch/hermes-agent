"""The compression component of a session read in one statement, for the lineage walks.

A walk over a compression chain (the chain forward to its tip, the verified ancestors up to the root, the component,
the resume descent) reads the component of its start once: every node reached by climbing continuation links and then
descending them (``sessions.component_nodes``; its writer form inside a write), with each node's continuation children
recorded. The walk then runs on nodes already held, so its statement count does not grow with the chain's length; a
node outside the component (a fork parent, a child under another link kind) is read on demand by the lazy graph.

The resume descent reads the component's narrow form (``sessions.component_nodes.descent``): only the cells the descent
reads, so no view, runtime, rollup or message-time read per node.

A read that only shows messages also crosses an overflow reset (``across_overflow_resets``): the move Hermes itself made
of a local chat to an empty session because the chat no longer fitted its model.
"""

from __future__ import annotations

import json
import re
from itertools import pairwise
from typing import Any, Callable, Iterable, Optional, Sequence

from persistence.conversation.sessions import parse_model_config

from .. import sql_registry
from ._session_graph import (
    _COMPONENT_NODES, _G_COMPONENT, _HAS_MIN, Graph, Node, _decode, _node_statement, _on_writer, newest_prefix,
)

__all__ = ["across_overflow_resets", "component_graph", "compression_tips", "descent_graph"]

_W_COMPONENT_NODES = _node_statement(
    "sessions.component_nodes.writer", _G_COMPONENT, rollup=False,
    reason="inside a write: recursive walks up the links primary key and down links_from over continuation links from "
           "the requested ids; the CTE scans and the unions' dedupe run over the reached rows only, and each row's "
           "joins are primary-key or index seeks",
    expect="links_from (from_session_id=? AND kind=?)",
)

# The cells of a descent node, in the statement's order: what the descent and the component's child order read
# (start, end, link, source, routing key, the newest prefix's config for the fork markers, the creating surface for a
# chat's subagent-created rows, the message-count probe).
_DESCENT_COLUMNS = ("id", "started", "ended_at", "end_reason", "link_kind", "link_from_session", "source", "session_key",
                    "model_config_json", "created_source", "has_min")
_DESCENT_NODES = sql_registry.declare(
    "sessions.component_nodes.descent", "user read",
    f"""WITH {_G_COMPONENT},
        q(sid, started, ended_at, end_reason, link_kind, link_from_session, source, session_key, model_config_json,
          created_source)
        AS MATERIALIZED (
        SELECT g.id, s.created_at, s.ended_at, s.end_reason, k.kind, k.from_session_id, o.source, o.session_key,
               x.model_config_json, o.created_source
        FROM g CROSS JOIN sessions s ON s.id = g.id
        LEFT JOIN session_origins o ON o.session_id = g.id
        LEFT JOIN links k ON k.session_id = g.id
        LEFT JOIN prefixes x INDEXED BY p1_prefixes_narrow ON x.sha256 = {newest_prefix('g.id')})
    SELECT q.*, {_HAS_MIN} FROM q""",
    reason="recursive walks up the links primary key and down links_from over continuation links from the requested "
           "ids; the CTE scans and the unions' dedupe run over the reached rows only, and each row's joins are "
           "primary-key or index seeks",
    expect="links_from (from_session_id=? AND kind=?)",
)

# The most segments a display read walks (legacy's bound on the same walk).
_DISPLAY_SEGMENTS = 100
# The id an automatic reset gives the new session (``gateway/session_lifecycle.py::_new_session_id``). A reset the user
# asked for mints a bare uuid.
_AUTOMATIC_RESET_ID = re.compile(r"\d{8}_\d{6}_[0-9a-f]{8}")
# The parent a local chat was reset from (both carry the chat's id), the child's config, and whether the chat's newest
# settled turn that ran in the parent ended with no room left to compress: the one ending after which Hermes resets a
# chat by itself. A stored result keeps both fields for good.
_OVERFLOW_RESET = sql_registry.declare(
    "lineage.overflow_reset", "hot read",
    f"""SELECT p.id,
           (SELECT x.model_config_json FROM prefixes x INDEXED BY p1_prefixes_narrow
            WHERE x.sha256 = {newest_prefix('k.session_id')}),
           (SELECT json_extract(t.result_text, '$.result.compression_exhausted') FROM turns t
            WHERE t.session_id = o.chat_id AND t.status = 'terminal'
              AND CASE WHEN json_valid(t.result_text) THEN json_extract(t.result_text, '$.result.session_id') END = p.id
            ORDER BY t.ordinal DESC LIMIT 1)
    FROM links k CROSS JOIN sessions p ON p.id = k.from_session_id
    CROSS JOIN session_origins o ON o.session_id = k.session_id
    CROSS JOIN session_origins po ON po.session_id = p.id
    WHERE k.session_id = ?1 AND p.end_reason = 'session_reset' AND o.chat_id != '' AND po.chat_id = o.chat_id""",
)


def _overflow_parent(conn: Any, sid: str) -> Optional[str]:
    """The session Hermes itself moved a local chat from, to the empty ``sid``, because the chat no longer fitted its
    model (legacy ``is_overflow_reset``, main 91f651d26fa, f1e0ce37a27); None for every other session, whose reset is a
    boundary. The id tells the move from a reset the user asked for after such a turn, before any read."""
    if not _AUTOMATIC_RESET_ID.fullmatch(sid):
        return None
    row = conn.execute(_OVERFLOW_RESET, (sid,)).fetchone()
    if row is None or not row[2] or parse_model_config(row[1]).get("_reset_from") != row[0]:
        return None
    return str(row[0])


def across_overflow_resets(conn: Any, chain: Sequence[str], segments: Callable[[str], Sequence[str]]) -> list[str]:
    """``chain`` (a session's segments, root first) with the segments before each overflow reset its root came from;
    ``segments`` answers the chain ending at a session."""
    out = list(chain)
    while len(out) < _DISPLAY_SEGMENTS and (parent := _overflow_parent(conn, out[0])) is not None and parent not in out:
        out = [*(sid for sid in segments(parent) if sid not in out), *out]
    return out


def compression_tips(conn: Any, chain: Sequence[str]) -> list[str]:
    """The last segment of each compression run of a display ``chain``. An overflow reset starts an empty session, so no
    run holds a copy of another's row."""
    return [parent for parent, child in pairwise(chain) if _overflow_parent(conn, child) == parent] + [chain[-1]]


def _hold(graph: Graph, found: list[Node]) -> Graph:
    """Add ``found`` (a component read) to ``graph``, each held node's continuation children recorded in start order."""
    graph.add(found)
    held = {n.id for n in found}
    out: dict[str, list[str]] = {sid: [] for sid in held}
    for node in sorted(found, key=lambda n: (n.started, n.id)):
        parent = node.parent_id
        if parent in out and node["link_kind"] == "continuation":
            out[parent].append(node.id)
    graph._continuations.update(out)
    return graph


def component_graph(conn: Any, ids: Iterable[Optional[str]], *, min_messages: int = 0) -> Graph:
    """A lazy graph holding the compression components of ``ids`` (one statement), each held node's continuation
    children recorded in start order."""
    graph = Graph.lazy(conn, min_messages=min_messages)
    wanted = [sid for sid in dict.fromkeys(ids) if sid]
    if not wanted:
        return graph
    statement = _W_COMPONENT_NODES if _on_writer(conn) else _COMPONENT_NODES
    return _hold(graph, _decode(conn.execute(statement, (json.dumps(wanted), int(min_messages))).fetchall()))


def descent_graph(conn: Any, sid: str, *, min_messages: int) -> Graph:
    """``component_graph`` of ``sid`` for the resume descent, on a reader: its held nodes carry only the cells the
    descent reads (:data:`_DESCENT_COLUMNS`; any other cell raises ``KeyError``), with the ``min_messages`` probe as
    ``has_min``. A writer connection reads the whole component."""
    if _on_writer(conn):
        return component_graph(conn, [sid], min_messages=min_messages)
    graph = Graph.lazy(conn, min_messages=min_messages)
    if not sid:
        return graph
    rows = conn.execute(_DESCENT_NODES, (json.dumps([sid]), int(min_messages))).fetchall()
    return _hold(graph, [Node(dict(zip(_DESCENT_COLUMNS, row))) for row in rows])
