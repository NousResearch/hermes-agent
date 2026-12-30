"""The compression component of a session read in one statement, for the lineage walks.

A walk over a compression chain (the chain forward to its tip, the verified ancestors up to the root, the component,
the resume descent) reads the component of its start once: every node reached by climbing continuation links and then
descending them (``sessions.component_nodes``; its writer form inside a write), with each node's continuation children
recorded. The walk then runs on nodes already held, so its statement count does not grow with the chain's length; a
node outside the component (a fork parent, a child under another link kind) is read on demand by the lazy graph.

The resume descent reads the component's narrow form (``sessions.component_nodes.descent``): only the cells the descent
reads, so no view, runtime, rollup or message-time read per node.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Optional

from .. import sql_registry
from ._session_graph import (
    _COMPONENT_NODES, _G_COMPONENT, _HAS_MIN, Graph, Node, _decode, _node_statement, _on_writer, newest_prefix,
)

__all__ = ["component_graph", "descent_graph"]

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
