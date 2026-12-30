"""The session graph's statements read sessions only.

The node reads of ``conversation/_session_graph.py`` name neither ``session_aliases`` nor a segment column, and on a
store that holds a compression lineage, a branch, a reset and view state they read the nodes, edges and markers the
lineage rules need. The node row keeps its shape: the cells a folded segment once filled are constants.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, SessionLineageKind
from persistence.sqlite_v2 import sql_registry
from persistence.sqlite_v2.conversation import _session_graph as graph_mod
from tests.persistence_sqlite_v2.test_stmt_budgets import store

GRAPH_STATEMENTS = (
    "sessions.catalog", "sessions.nodes", "sessions.children", "sessions.recent_nodes", "sessions.activity_nodes",
    "sessions.descendant_nodes", "sessions.started_nodes", "sessions.component_nodes", "sessions.since_nodes",
    "sessions.nodes.writer", "sessions.children.writer", "sessions.catalog.writer",
)
# The alias table, the segment-keyed prefix index, and every segment column (bare or qualified).
ALIAS_OR_SEGMENT = re.compile(
    r"session_aliases|messages_prefix_segment|(?<![\w])(?:\w+\.)?(?:segment|from_segment|origin_segment)\b")


def _sql(name: str) -> str:
    return sql_registry.get(name).sql


def _seed(store: Any) -> None:
    s, m = store.sessions, store.messages

    def mk(sid: str, n: int = 2, **kw: Any) -> None:
        s.create(NewSession(SessionId(sid), kw.pop("source", "cli"), **kw))
        if n:
            m.append_batch(SessionId(sid), [NewMessage("user" if k % 2 == 0 else "assistant", f"{sid} {k}")
                                            for k in range(n)])

    mk("root", model_config={"probe": 1})
    s.patch_model_config(SessionId("root"), {"probe": 2})          # a second prefix entry: the newest one counts
    s.end(SessionId("root"), "compression")
    mk("tip", parent_session_id=SessionId("root"))
    mk("fork", parent_session_id=SessionId("root"), lineage_kind=SessionLineageKind.BRANCH)
    mk("lone", n=0)
    s.set_hidden(SessionId("lone"), True)
    s.touch_activity(SessionId("tip"), time.time())


def _read(store: Any, fn: Any) -> Any:
    with store.holder().read() as conn:
        return fn(conn)


def test_the_graph_statements_name_no_alias_table_and_no_segment_column():
    named = {name: ALIAS_OR_SEGMENT.findall(_sql(name)) for name in GRAPH_STATEMENTS}
    assert {name: found for name, found in named.items() if found} == {}


def test_a_node_keeps_its_row_shape_with_the_segment_cells_constant(store: Any):
    _seed(store)
    found = _read(store, lambda conn: graph_mod.nodes(conn, ["root", "tip", "absent"]))
    assert sorted(found) == ["root", "tip"]
    for node in found.values():
        assert tuple(node.cells) == graph_mod.NODE_COLUMNS
        assert (node["sid"], node["seg"], node["first_seq"], node["next_start"], node["next_seq"],
                node["prev_segment"], node["link_from_segment"]) == (node.id, None, 1, None, None, None, None)
        assert not hasattr(node, "is_root") and not hasattr(node, "is_tip")
    assert found["tip"].parent_id == "root" and found["tip"]["link_kind"] == "continuation"
    assert found["root"].end_reason == "compression" and found["root"].parent_id is None
    assert found["root"].config.get("probe") == 2                  # the newest prefix entry's config


def test_the_catalog_reads_every_session_once_in_key_order(store: Any):
    _seed(store)
    # Started out of key order: the catalog still walks the primary key, as it always did.
    store.sessions.create(NewSession(SessionId("aaa-late"), "cli"))
    graph = _read(store, lambda conn: graph_mod.Graph(conn))
    assert list(graph.by_id) == sorted(graph.by_id)
    assert set(graph.by_id) == {"aaa-late", "fork", "lone", "root", "tip"}
    assert graph.chain_root("tip") == "root" and graph.forward_chain("root") == ["root", "tip"]
    assert graph.children["root"] == ["tip", "fork"]                # start order


def test_the_writer_forms_read_the_same_nodes(store: Any):
    _seed(store)
    ids = ["root", "tip", "fork"]
    read = _read(store, lambda conn: (graph_mod.nodes(conn, ids), sorted(graph_mod.Graph(conn).by_id)))

    def inside_write(conn: Any) -> Any:
        assert graph_mod._on_writer(conn)
        root = graph_mod.nodes(conn, ["root"])["root"]
        return (graph_mod.nodes(conn, ids), sorted(graph_mod.Graph(conn).by_id),
                sorted(n.id for n in graph_mod.children_of(conn, root)))

    written = store.holder().write(inside_write)
    assert {k: v.cells["title"] for k, v in written[0].items()} == {k: v.cells["title"] for k, v in read[0].items()}
    assert written[1] == read[1]
    assert written[2] == ["fork", "tip"]


def test_children_descendants_and_components_follow_the_links(store: Any):
    _seed(store)

    def reads(conn: Any) -> Any:
        root = graph_mod.nodes(conn, ["root"])["root"]
        lazy = graph_mod.Graph.lazy(conn)
        lazy.prefetch_components(["tip"])
        return (sorted(n.id for n in graph_mod.children_of(conn, root)),
                sorted(graph_mod.descendant_nodes(conn, "root", 5)),
                sorted(graph_mod.descendant_nodes(conn, "root", 0)),
                sorted(lazy.by_id), lazy.continuation_kids("root"))

    children, deep, shallow, component, kids = _read(store, reads)
    assert children == ["fork", "tip"]
    assert deep == ["root", "tip"] and shallow == ["root"]          # only continuation links, capped by depth
    assert component == ["root", "tip"] and kids == ["tip"]


def test_component_and_descendant_reads_return_ids_in_key_order_not_walk_order(store: Any):
    """The reads return their sessions in id order (the order the UNION with the alias arm produced), not in the order
    the walk reached them: a chain whose ids run against its links pins it, in the read and the write forms."""
    s = store.sessions
    s.create(NewSession(SessionId("z-root"), "cli"))
    s.end(SessionId("z-root"), "compression")
    s.create(NewSession(SessionId("m-mid"), "cli", parent_session_id=SessionId("z-root")))
    s.end(SessionId("m-mid"), "compression")
    s.create(NewSession(SessionId("a-tip"), "cli", parent_session_id=SessionId("m-mid")))
    key_order = ["a-tip", "m-mid", "z-root"]

    def ids(conn: Any, name: str, params: tuple) -> list[str]:
        return [row[0] for row in conn.execute(_sql(name), params).fetchall()]

    with store.holder().read() as conn:
        assert list(graph_mod.descendant_nodes(conn, "z-root", 5)) == key_order
        assert ids(conn, "sessions.component_nodes", (json.dumps(["a-tip"]), 0)) == key_order
        assert ids(conn, "sessions.descendant_nodes", ("z-root", 0, 5)) == key_order
    written = store.holder().write(lambda conn: (ids(conn, "sessions.component_nodes.writer",
                                                     (json.dumps(["z-root"]), 0)),
                                                 [n.id for n in graph_mod._decode(conn.execute(
                                                     _sql("sessions.catalog.writer"), (None, 0)).fetchall())]))
    assert written == (key_order, key_order)


def test_the_bounded_walks_read_sessions_by_their_keys(store: Any):
    _seed(store)

    def reads(conn: Any) -> Any:
        return ([n.id for n in graph_mod.bounded_nodes(conn, recent=False, limit=10)],
                [n.id for n in graph_mod.bounded_nodes(conn, recent=False, limit=10, hidden=False)],
                [n.id for n in graph_mod.bounded_nodes(conn, recent=True, limit=1)],
                [n.id for n in graph_mod.activity_nodes(conn, limit=1)],
                sorted(n.id for n in graph_mod.nodes_since(conn, 0.0)))

    started, visible, recent, active, since = _read(store, reads)
    assert set(started) == {"root", "tip", "fork", "lone"} and "lone" not in visible
    assert recent == ["tip"] and active == ["tip"]
    assert since == ["fork", "lone", "root", "tip"]


def test_the_delegate_filter_reads_the_newest_prefix_of_each_session(store: Any):
    _seed(store)
    store.sessions.create(NewSession(SessionId("deleg"), "cli", parent_session_id=SessionId("tip"),
                                     lineage_kind=SessionLineageKind.DELEGATE))
    store.sessions.touch_activity(SessionId("deleg"), time.time() + 5)

    def reads(conn: Any) -> Any:
        return ([n.id for n in graph_mod.activity_nodes(conn, limit=1, exclude_delegates=True)],
                [n.id for n in graph_mod.activity_nodes(conn, limit=1)])

    assert _read(store, reads) == (["tip"], ["deleg"])


def test_the_statements_bind_as_their_callers_bind_them(store: Any):
    """The children read takes the parent session alone (its segment parameter is gone)."""
    _seed(store)
    with store.holder().read() as conn:
        rows = conn.execute(_sql("sessions.children"), (None, 0, "root")).fetchall()
        assert sorted(r[0] for r in rows) == ["fork", "tip"]
        assert conn.execute(_sql("sessions.nodes"), (json.dumps(["tip"]), 0)).fetchall()[0][0] == "tip"
