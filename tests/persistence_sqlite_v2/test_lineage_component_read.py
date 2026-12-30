"""The lineage walks' component read inside a write reads sessions only.

``sessions.component_nodes.writer`` (``conversation/_lineage_graph.py``, assembled from the session graph's fragments)
names neither ``session_aliases`` nor a segment column, and inside a write on a store that holds a compression lineage
of three members and a branch it reads the whole component, with each member's continuation children.
"""

from __future__ import annotations

from typing import Any

from persistence import SessionId
from persistence.conversation.sessions import NewSession, SessionLineageKind
from persistence.sqlite_v2 import sql_registry
from persistence.sqlite_v2.conversation._lineage_graph import component_graph
from tests.persistence_sqlite_v2.test_session_graph_statements import ALIAS_OR_SEGMENT
from tests.persistence_sqlite_v2.test_stmt_budgets import store


def test_the_component_read_inside_a_write_names_no_alias_table_and_no_segment_column():
    assert ALIAS_OR_SEGMENT.findall(sql_registry.get("sessions.component_nodes.writer").sql) == []


def _lineage(store: Any) -> None:
    s = store.sessions
    s.create(NewSession(SessionId("one"), "cli"))
    s.end(SessionId("one"), "compression")
    s.create(NewSession(SessionId("two"), "cli", parent_session_id=SessionId("one")))
    s.end(SessionId("two"), "compression")
    s.create(NewSession(SessionId("three"), "cli", parent_session_id=SessionId("two")))
    s.create(NewSession(SessionId("side"), "cli", parent_session_id=SessionId("two"),
                        lineage_kind=SessionLineageKind.BRANCH))


def test_the_component_of_any_member_is_the_whole_lineage_in_both_forms(store: Any):
    _lineage(store)

    def shape(graph: Any) -> Any:
        return sorted(graph.by_id), {sid: graph.continuation_kids(sid) for sid in ("one", "two", "three")}

    with store.holder().read() as conn:
        read = shape(component_graph(conn, ["three"]))
    written = store.holder().write(lambda conn: shape(component_graph(conn, ["one"])))
    assert read == written == (["one", "three", "two"], {"one": ["two"], "two": ["three"], "three": []})
    with store.holder().read() as conn:
        graph = component_graph(conn, ["two"])
        assert graph.forward_chain("one") == ["one", "two", "three"] and graph.chain_root("three") == "one"
