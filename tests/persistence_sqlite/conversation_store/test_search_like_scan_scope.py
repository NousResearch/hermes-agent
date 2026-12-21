"""LIKE search routes read only the text a match can come from (refs #134779).

``search_messages`` answers some queries with a LIKE scan of the canonical ``messages`` rows instead of an
FTS index: a CJK token shorter than three characters (the trigram tokenizer has nothing to match), a store
whose FTS was detached (``fts_stale``), and the not-yet-indexed id range of a deferred rebuild. Two kinds of
text can never produce a hit there, and both were read anyway:

- rows the search's own filters exclude. session_search asks for ``role_filter=["user", "assistant"]``, but
  the LIKE predicate came first in the WHERE clause and SQLite tests the terms on a row in the order written,
  so every tool row's output was matched before ``m.role`` was checked;
- ``tool_calls`` for a term holding a non-ASCII character. The column is ``json.dumps`` output, which writes
  every non-ASCII character as a ``\\uXXXX`` escape, so a Hangul or Han term never occurs in it.

The guard records what the LIKE function is handed (deterministic), never wall-clock time.
"""

from __future__ import annotations

import contextlib
import sqlite3

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._schema_ddl import FTS_STALE_KEY
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.search import search_messages
from persistence.sqlite.conversation._store.sessions import create_session

TERM = "검색"
# The call session_search's discovery makes (tools/session_search_tool.py::_search_rows).
DISCOVERY = dict(role_filter=["user", "assistant"], exclude_sources=["kanban", "subagent", "tool"], limit=300)
ROUTES = ("short_cjk", "fts_stale", "rebuild_gap")


@pytest.fixture
def db(tmp_path):
    holder = StoreHolder(db_path=tmp_path / "state.db")
    yield holder
    holder.close()


@pytest.fixture
def like_inputs(db, monkeypatch):
    """The values every LIKE on TERM is handed, on each connection the search reads through."""
    examined: list = []
    builtin = sqlite3.connect(":memory:")  # SQLite's own LIKE decides, so recording changes no result

    def like(pattern, value, escape):
        if TERM in pattern:
            examined.append(value)
        return builtin.execute("SELECT ? LIKE ? ESCAPE ?", (value, pattern, escape)).fetchone()[0]

    real_read_ctx = db._read_ctx

    @contextlib.contextmanager
    def recording_read_ctx(**kwargs):
        with real_read_ctx(**kwargs) as conn:
            if conn is not None:
                conn.create_function("like", 3, like)
            yield conn

    monkeypatch.setattr(db, "_read_ctx", recording_read_ctx)
    yield examined
    builtin.close()


def _seed(db: StoreHolder) -> dict:
    create_session(db, session_id="chat", source="cli")
    asked = append_message(db, "chat", role="user", content="어제 검색한 자료 다시 보여줘")
    call = append_message(db, "chat", role="assistant", content="", tool_calls=[{
        "id": "c1", "type": "function",
        "function": {"name": "web_search", "arguments": '{"query": "검색 엔진 비교 nimbus"}'}}])
    output = "검색 결과 3건: 엔진 비교표"
    append_message(db, "chat", role="tool", content=output, tool_name="web_search", tool_call_id="c1")
    append_message(db, "chat", role="assistant", content="자료를 정리했어")
    stored_calls = db._read_one("SELECT tool_calls FROM messages WHERE id = ?", (call,))[0]
    return {"asked": asked, "call": call, "output": output, "stored_calls": stored_calls}


def _take_route(db: StoreHolder, route: str) -> None:
    if route == "fts_stale":  # another process detached the FTS indexes
        db.set_meta(FTS_STALE_KEY, "1")
    elif route == "rebuild_gap":  # a deferred rebuild has not indexed any row yet
        last_id = db._read_one("SELECT MAX(id) FROM messages")[0]
        db.set_meta("fts_rebuild_high_water", str(last_id))
        db.set_meta("fts_rebuild_progress", "0")


@pytest.mark.parametrize("route", ROUTES)
def test_like_routes_skip_filtered_rows_and_json_a_term_cannot_occur_in(db, like_inputs, route):
    seeded = _seed(db)
    _take_route(db, route)
    like_inputs.clear()

    hits = search_messages(db, TERM, **DISCOVERY)

    assert [hit["id"] for hit in hits] == [seeded["asked"]]
    assert like_inputs, "LIKE was never called: this guard no longer observes the route"
    assert seeded["output"] not in like_inputs, "a tool row the role filter excludes was LIKE-matched"
    assert TERM not in seeded["stored_calls"] and "\\u" in seeded["stored_calls"]
    assert seeded["stored_calls"] not in like_inputs, "tool_calls JSON was LIKE-matched for a non-ASCII term"


@pytest.mark.parametrize(("route", "query", "expected"), [
    ("short_cjk", f"{TERM} nimbus", {"asked", "call"}),  # CJK route: tokens are alternatives
    ("fts_stale", "nimbus", {"call"}),
])
def test_an_ascii_term_still_matches_tool_call_arguments(db, route, query, expected):
    seeded = _seed(db)
    _take_route(db, route)

    hits = search_messages(db, query, **DISCOVERY)

    assert {hit["id"] for hit in hits} == {seeded[key] for key in expected}
