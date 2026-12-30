"""Sessions, follow-up: one test per item the task names.

O22: ``sessions.last_active`` reads the four recency cells (``sessions.activity``) instead of the whole session node
(``sessions.nodes``). The narrow statement is adopted only because it returns the node statement's cells, and so the
same ``last_active``, for every shape the call can meet; the shapes are built here on one store, on the reader and on
the writer connection. A message time outside the trust window cannot be stored through the API (the append clamps it
to the store's clock), so the two time filters of the message tail are not exercised by a stored value: the narrow
statement embeds the node statement's own tail expression (``_session_graph._NEWEST``), so they are the same text.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence.sqlite_v2 import sql_registry
from persistence.sqlite_v2.conversation import _session_graph
from persistence.sqlite_v2.projections import rollup
from tests.persistence_sqlite_v2.test_stmt_budgets import _traced_connections, measuring, store  # noqa: F401


def _names(window: Any) -> list[str]:
    by_sql = {st.sql: st.name for st in sql_registry.all_statements()}
    return [by_sql.get(sql, "<unregistered>") for sql, _many in window.statements]


# ------------------------------------------------------------------ O22 sessions.last_active: the recency cells alone

_CELLS = ("started", "activity_at", "tail_msg_at", "rollup_msg_at")
_NOW = 1_800_000_000.0


def _msgs(sid: str, *stamps: float) -> list[NewMessage]:
    return [NewMessage("user" if k % 2 == 0 else "assistant", f"{sid}-{k}", timestamp=t) for k, t in enumerate(stamps)]


def _set(store: Any, sql: str, *args: Any) -> None:
    store.holder().write(lambda conn: conn.execute(sql, args))


def _shapes(store: Any) -> list[str]:
    """One session per shape the recency cells can take; returns the ids (plus one absent id)."""
    s, m = store.sessions, store.messages

    def new(sid: str, **kw: Any) -> str:
        s.create(NewSession(SessionId(sid), kw.pop("source", "cli"), **kw))
        return sid

    ids = [new("bare")]                                                        # no runtime row, no message, no rollup
    _set(store, "UPDATE sessions SET created_at = ?2 WHERE id = ?1", new("start.neg"), -5.0)        # untrusted starts
    _set(store, "UPDATE sessions SET created_at = ?2 WHERE id = ?1", new("start.far"), 5.0e9)
    ids += ["start.neg", "start.far"]
    s.touch_activity(SessionId(new("stamped")), _NOW + 50)                     # an activity stamp alone
    ids.append("stamped")
    new("stamp.null")
    s.touch_activity(SessionId("stamp.null"), _NOW)
    _set(store, "UPDATE session_runtime SET activity_at = NULL WHERE session_id = ?1", "stamp.null")  # a row, no stamp
    ids.append("stamp.null")
    for sid, at in (("stamp.neg", -1.0), ("stamp.far", 4.3e9)):                # untrusted stamps
        s.touch_activity(SessionId(new(sid)), _NOW)
        _set(store, "UPDATE session_runtime SET activity_at = ?2 WHERE session_id = ?1", sid, at)
        ids.append(sid)
    m.append_batch(SessionId(new("log.unfolded")), _msgs("u", _NOW + 1, _NOW + 3, _NOW + 2))  # no fold: the whole log
    m.append_batch(SessionId(new("log.untrusted")), _msgs("x", -3.0, 4.5e9))    # times the store clamps to its clock
    m.append_batch(SessionId(new("fold.only")), _msgs("f", _NOW + 10, _NOW + 11))
    m.append_batch(SessionId(new("fold.tail")), _msgs("t", _NOW + 20))
    m.append_batch(SessionId(new("fold.untrusted")), _msgs("y", 4.9e9))
    m.append_batch(SessionId(new("stamp.vs.log")), _msgs("v", _NOW + 30))
    s.touch_activity(SessionId("stamp.vs.log"), _NOW + 29)                    # the log newer than the stamp
    m.append_batch(SessionId(new("tie")), _msgs("e", _NOW + 40))
    s.touch_activity(SessionId("tie"), _NOW + 40)                              # a stamp equal to the newest message
    new("child", parent_session_id="fold.only")                                # a link, origins, views, a prefix
    s.set_title(SessionId("child"), "A child")
    ids += ["log.unfolded", "log.untrusted", "fold.only", "fold.tail", "fold.untrusted", "stamp.vs.log", "tie", "child"]
    rollup.fold_now(store.holder())                                            # rollup rows, head_seq past the log
    m.append_batch(SessionId("fold.tail"), _msgs("t2", _NOW + 25, _NOW + 21))  # a tail past the rollup's head
    m.append_batch(SessionId("fold.untrusted"), _msgs("y2", -9.0))          # (the append clamps it too)
    s.touch_activity(SessionId("fold.only"), _NOW + 5)                         # a stamp older than the rollup's time
    m.append_batch(SessionId(new("after.fold")), _msgs("a", _NOW + 60))         # created after the fold: no rollup row
    m.compact(SessionId("log.unfolded"), _msgs("c", _NOW + 70))               # compaction and edit entries
    s.set_pinned(SessionId("child"), True)                                     # a view row
    s.set_archived(SessionId("child"), True)
    return ids + ["after.fold", "absent"]


def _old_cells(conn: Any, sid: str) -> Any:
    node = _session_graph.nodes(conn, [sid]).get(sid)
    return None if node is None else (tuple(node[c] for c in _CELLS), node.last_active())


def _new_cells(conn: Any, sid: str) -> Any:
    statement = _session_graph._W_ACTIVITY if _session_graph._on_writer(conn) else _session_graph._ACTIVITY
    row = conn.execute(statement, (json.dumps([sid]),)).fetchone()
    return None if row is None else (tuple(row), _session_graph.last_active(conn, sid))


def test_the_activity_read_returns_the_node_statements_cells_for_every_shape(store: Any):
    ids = _shapes(store)
    with store.holder().read() as conn:
        old = {sid: _old_cells(conn, sid) for sid in ids}
        new = {sid: _new_cells(conn, sid) for sid in ids}
    assert new == old
    on_writer = store.holder().write(lambda conn: ({sid: _old_cells(conn, sid) for sid in ids},
                                                   {sid: _new_cells(conn, sid) for sid in ids}))
    assert on_writer[1] == on_writer[0]
    # the shapes are the ones named: every cell is both set and unset somewhere, and the call meets each answer kind
    cells = [found[0] for found in old.values() if found is not None]
    for k in range(1, 4):                                                      # started is NOT NULL
        assert any(c[k] is None for c in cells) and any(c[k] is not None for c in cells), _CELLS[k]
    answers = {sid: store.sessions.last_active(SessionId(sid)) for sid in ids}
    assert answers == {sid: (None if old[sid] is None else old[sid][1]) for sid in ids}
    assert answers["absent"] is None and answers["start.neg"] is None and answers["start.far"] is None
    assert answers["fold.tail"] == _NOW + 25 and answers["stamp.vs.log"] == _NOW + 30 and answers["stamped"] == _NOW + 50
    assert store.sessions.last_active(SessionId("")) is None


def test_last_active_runs_the_activity_statement_not_the_node(store: Any):
    store.sessions.create(NewSession(SessionId("one"), "cli"))
    store.messages.append_batch(SessionId("one"), _msgs("o", _NOW))
    with measuring(store) as window:
        got = store.sessions.last_active(SessionId("one"))
    assert _names(window) == ["sessions.activity"] and got == _NOW, _names(window)
    assert "sessions.nodes" not in json.dumps(_names(window))


def test_odd_ids_answer_as_the_node_read_did(store: Any):
    """An id the JSON binding escapes (a lone surrogate) is an absent id, not an error; the empty
    id still goes through the store's read (a closed backend refuses it as the base did)."""
    store.sessions.create(NewSession(SessionId("ok"), "cli"))
    for odd in ("file-\udcff", "\x00", "ok\u0000", '"ok"'):
        with store.holder().read() as conn:
            assert _new_cells(conn, odd) == _old_cells(conn, odd) is None
        assert store.sessions.last_active(SessionId(odd)) is None
    sessions = store.sessions
    store._backend.close()
    for sid in ("", "ok"):
        with pytest.raises(RuntimeError, match="used after close"):
            sessions.last_active(SessionId(sid))
