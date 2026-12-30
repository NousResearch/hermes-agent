"""Message reads: each ledger line's test, red at 3f0a7265d0c3 and green at its fix.

- C1 cause: an ALL transcript page of ``limit`` rows returns ``limit`` rows, the pre-prune originals (twins) placed
  among them by position before the limit applies, as legacy pages its stored rows by id.
- L50 V2C-F16: a preview read decodes no spilled user or assistant body in SQL to count its characters.
- L44 V2C-F01, L45 V2C-F02, C2: see their sections.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import quote

import pytest

import persistence_assembly
from persistence import SessionId
from persistence.conversation.messages import (
    HeldMessage, NewMessage, PrunedRowChange, TranscriptRead, TranscriptView,
)
from persistence.sqlite_v2._backend import SQLiteV2Backend
from persistence.sqlite_v2.conversation._messages_rows import load_page
from persistence.sqlite_v2.conversation._parts import sqlite_length
from tests.persistence_sqlite_v2 import test_stmt_budgets as budgets

_traced_connections = budgets._traced_connections      # autouse: every holder connection carries the budget trace

PRINCIPAL = "uid:501"
ALL = TranscriptView.ALL


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Any]:
    home = tmp_path / "home"
    home.mkdir()
    scope = persistence_assembly.profile_scope(home=home)
    backend = SQLiteV2Backend({scope.hermes_home_key: home / "state.db"})
    handle = backend.open(scope)
    handle.ready()
    try:
        yield handle
    finally:
        backend.close()


def seed_session(store: Any, sid: str) -> SessionId:
    now = time.time()

    def write(conn: Any) -> None:
        conn.execute("INSERT OR IGNORE INTO principals(id, kind, created_at) VALUES (?, 'person', 0)", (PRINCIPAL,))
        conn.execute("INSERT INTO sessions(id, owner_principal_id, created_via, created_at) VALUES (?, ?, 'cli', ?)",
                     (sid, PRINCIPAL, now))
    store.holder().write(write)
    return SessionId(sid)


def reader(store: Any) -> sqlite3.Connection:
    """A plain read connection on the store's files, attached as the holder's readers attach them."""
    paths = store.holder().paths
    conn = sqlite3.connect(f"file:{quote(str(paths['state']))}?mode=ro", uri=True, isolation_level=None)
    for key, schema in (("projections", "pj"), ("payloads", "pl")):
        conn.execute(f"ATTACH DATABASE ? AS {schema}", (f"file:{quote(str(paths[key]))}?mode=ro",))
    return conn


def call(call_id: str) -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": "terminal", "arguments": "{\"cmd\": \"ls\"}"}}


# ------------------------------------------------------------------ C1: the limit counts the twins

def _pruned_session(store: Any, sid: str, turns: int = 6) -> tuple[SessionId, list[int]]:
    """``turns`` tool exchanges, then every tool result pruned (one prune_rewrite each, so each leaves an archived
    twin at the edit's later position), then two more exchanges: the shape of md3-long1 (CAUSES.md row 1)."""
    seed_session(store, sid)
    sid_ = SessionId(sid)
    tool_ids = []
    for i in range(turns):
        cid = f"c{i}"
        out = store.messages.append_batch(sid_, [
            NewMessage("user", f"q{i}"), NewMessage("assistant", "", tool_calls=(call(cid),)),
            NewMessage("tool", f"body {i} " * 30, tool_call_id=cid, tool_name="terminal"),
            NewMessage("assistant", f"a{i}")]).outcomes
        tool_ids.append(int(out[2].id))
    for i, rid in enumerate(tool_ids):
        body = f"body {i} " * 30
        before = NewMessage("tool", body, tool_call_id=f"c{i}", tool_name="terminal")
        after = NewMessage("tool", "[pruned]", tool_call_id=f"c{i}", tool_name="terminal")
        held = HeldMessage("tool", body, tool_call_id=f"c{i}", row_id=rid, persisted=True)
        store.messages.rewrite_pruned_rows(sid_, [PrunedRowChange(held, after, before)])
    for i in range(turns, turns + 2):
        store.messages.append_batch(sid_, [NewMessage("user", f"q{i}"), NewMessage("assistant", f"a{i}")])
    return sid_, tool_ids


def _key(row: Any) -> tuple:
    return (int(row.id), row.role, row.content, row.visibility)


@pytest.mark.parametrize("limit", [3, 5, 8, 20, 29])
def test_an_all_page_from_after_id_holds_exactly_limit_rows_in_legacy_order(store: Any, limit: int):
    sid, _tools = _pruned_session(store, "c1a")
    whole = store.messages.read_transcript(sid, TranscriptRead(view=ALL))
    assert len(whole) == 6 * 4 + 6 + 4                     # every entry, and one twin per prune
    first = whole[0].id
    page = store.messages.read_transcript_page(sid, TranscriptRead(view=ALL, after_id=first, limit=limit))
    assert [_key(r) for r in page.rows] == [_key(r) for r in whole[1:1 + limit]]
    assert page.has_more == (len(whole) - 1 > limit)


def test_oldest_pages_walked_by_after_id_cover_the_whole_all_view_once(store: Any):
    sid, _tools = _pruned_session(store, "c1b")
    whole = store.messages.read_transcript(sid, TranscriptRead(view=ALL))
    seen: list[tuple] = []
    after = None
    for _ in range(40):
        page = store.messages.read_transcript_page(sid, TranscriptRead(view=ALL, after_id=after, limit=7))
        seen += [_key(r) for r in page.rows]
        assert len(page.rows) <= 7
        if not page.has_more:
            break
        after = page.rows[-1].id
    assert seen == [_key(r) for r in whole]


def test_latest_pages_walked_by_cursor_cover_the_whole_all_view_once(store: Any):
    sid, _tools = _pruned_session(store, "c1c")
    whole = store.messages.read_transcript(sid, TranscriptRead(view=ALL))
    pages: list[list[tuple]] = []
    cursor = None
    for _ in range(40):
        page = store.messages.read_transcript_page(sid, TranscriptRead(view=ALL, latest=True, limit=6,
                                                                       before_cursor=cursor))
        assert len(page.rows) <= 6
        pages.insert(0, [_key(r) for r in page.rows])
        if not page.has_more:
            break
        cursor = page.next_cursor
    assert [k for p in pages for k in p] == [_key(r) for r in whole]


def test_offset_counts_twins_as_rows(store: Any):
    sid, _tools = _pruned_session(store, "c1d")
    whole = store.messages.read_transcript(sid, TranscriptRead(view=ALL))
    for offset in (0, 4, 11, 25):
        page = store.messages.read_transcript_page(sid, TranscriptRead(view=ALL, offset=offset, limit=5))
        assert [_key(r) for r in page.rows] == [_key(r) for r in whole[offset:offset + 5]]
        latest = store.messages.read_transcript_page(sid, TranscriptRead(view=ALL, latest=True, offset=offset,
                                                                         limit=5))
        end = len(whole) - offset
        assert [_key(r) for r in latest.rows] == [_key(r) for r in whole[max(0, end - 5):end]]


# ------------------------------------------------------------------ L50 V2C-F16: count only what a preview can cut

WIDE = "\u00e9\u4e2d"                                    # two characters, five UTF-8 bytes


def _counting_length(conn: sqlite3.Connection) -> list[int]:
    """Replace ``length()`` on ``conn`` with a counting copy of SQLite's own; returns the counter."""
    seen = [0]

    def length(value: Any) -> Any:
        seen[0] += 1
        if value is None:
            return None
        if isinstance(value, bytes):
            return len(value)
        return sqlite_length(value if isinstance(value, str) else str(value))
    conn.create_function("length", 1, length)
    return seen


def test_a_preview_read_counts_no_spilled_user_or_assistant_body(store: Any):
    sid = seed_session(store, "f16")
    tool_body = WIDE * 20_000 + "\x00after a NUL"
    store.messages.append_batch(sid, [
        NewMessage("user", "u" * 10 + WIDE * 20_000),
        NewMessage("assistant", "z" * 1000 + WIDE * 20_000, tool_calls=(call("c-big"),)),
        NewMessage("tool", tool_body, tool_call_id="c-big", tool_name="terminal"),
        NewMessage("assistant", "y" + WIDE * 20_000),
    ])
    conn = reader(store)
    try:
        counted = _counting_length(conn)
        rows = load_page(conn, sid, view="display", full=False)[0]
        assert counted[0] == 1                   # the tool result only: three spilled dialogue bodies uncounted
        tool = next(r for r in rows if r.role == "tool")
        assert tool.content_chars == sqlite_length(tool_body)
        assert all(r.content_chars is None for r in rows if r.role != "tool")
    finally:
        conn.close()
    page = store.messages.read_transcript_page(sid, TranscriptRead(view=TranscriptView.DISPLAY, limit=10,
                                                                   tool_preview_chars=100))
    tool = next(r for r in page.rows if r.role == "tool")
    assert tool.content_truncated and tool.content_chars == sqlite_length(tool_body)
    assert not any(r.content_truncated for r in page.rows if r.role != "tool")


# ------------------------------------------------------------------ L44 V2C-F01: no per-row edit or reaction probes

def _plain_session(store: Any, sid: str, exchanges: int) -> SessionId:
    seed_session(store, sid)
    for i in range(exchanges):
        store.messages.append_batch(SessionId(sid), [
            NewMessage("user", f"q{i}"), NewMessage("assistant", "", tool_calls=(call(f"c{i}"),)),
            NewMessage("tool", "x" * 50, tool_call_id=f"c{i}", tool_name="terminal"), NewMessage("assistant", f"a{i}")])
    return SessionId(sid)


def _steps(conn: sqlite3.Connection, sid: str) -> int:
    """SQLite VM steps of one whole-session page read (a warm statement)."""
    load_page(conn, sid, view="all")
    seen = [0]

    def tick() -> int:
        seen[0] += 1
        return 0
    conn.set_progress_handler(tick, 1)
    try:
        load_page(conn, sid, view="all")
    finally:
        conn.set_progress_handler(None, 1)
    return seen[0]


def _per_exchange(store: Any, tag: str, mark: Any) -> float:
    """The page read's VM steps per exchange held (between a 10- and a 30-exchange session), after ``mark``."""
    out = []
    for n in (10, 30):
        sid = _plain_session(store, f"{tag}{n}", n)
        mark(sid)
        conn = reader(store)
        try:
            out.append(_steps(conn, str(sid)))
        finally:
            conn.close()
    return (out[1] - out[0]) / 20


def test_a_session_without_reactions_pays_no_per_row_reaction_probe(store: Any):
    """Reactions held by another session make every per-row probe of the reactions index land in a populated tree;
    a session holding none must cost the same per row either way (its reaction branch is skipped whole)."""
    alone = _per_exchange(store, "f01a", lambda sid: None)
    other = _plain_session(store, "f01other", 1)
    store.messages.set_reaction(other, _first_id(store, other), "+1", author="user")
    beside = _per_exchange(store, "f01b", lambda sid: None)
    assert beside == alone


def test_the_edit_and_reaction_branches_carry_their_session_gates(store: Any):
    """Plan pin: the edit branch probes the session's edit entries (``eg``, one ``messages_edits`` seek since pp-b2)
    and the reaction branch probes the session's reactions (``xs``) before any per-row probe."""
    from persistence.sqlite_v2 import sql_registry
    sid = _plain_session(store, "f01p", 1)
    conn = reader(store)
    try:
        for name in ("messages.page.oldest", "messages.page.latest", "messages.rows.by_ids"):
            sql = sql_registry.get(name).sql
            params = {"sid": str(sid), "view": "all", "after": 0, "before": 2 ** 62, "limit": -1, "offset": 0,
                      "full": 1, "cursor_id": 0, "cursor_pos": 2 ** 62, "id_max": 2 ** 62, "role": None, "ids": "[]",
                      "twins": 0}
            plan = " | ".join(row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + sql, params))
            assert "SEARCH eg EXISTS USING COVERING INDEX messages_edits (session_id=? AND kind=?)" in plan, name
            assert "reactions_session (session_id=?)" in plan, name
    finally:
        conn.close()


def _first_id(store: Any, sid: SessionId) -> Any:
    return store.messages.read_transcript(sid, TranscriptRead(view=ALL, limit=1))[0].id


def test_a_part_with_no_spilled_body_does_no_payloads_work(store: Any):
    """The payloads-reading page statement against its writer form (which reads no payloads), on a session with no
    spilled body: per row the difference is the parts' spill checks only (it was a payloads join per part, about 25
    VM steps a row at 3f0a7265d0c3; about 10 after)."""
    sid = _plain_session(store, "f01c", 40)
    conn = reader(store)

    def steps(in_write: bool) -> int:
        load_page(conn, str(sid), view="all", in_write=in_write)
        seen = [0]

        def tick() -> int:
            seen[0] += 1
            return 0
        conn.set_progress_handler(tick, 1)
        try:
            load_page(conn, str(sid), view="all", in_write=in_write)
        finally:
            conn.set_progress_handler(None, 1)
        return seen[0]
    try:
        assert (steps(False) - steps(True)) / 160 < 16
    finally:
        conn.close()


# ------------------------------------------------------------------ L45 V2C-F02: one decode of the tool calls, a cheap Row

def _calls_session(store: Any, sid: str, n: int) -> SessionId:
    seed_session(store, sid)
    for i in range(n):
        store.messages.append_batch(SessionId(sid), [
            NewMessage("user", f"q{i}"), NewMessage("assistant", "", tool_calls=(call(f"c{i}"), call(f"d{i}"))),
            NewMessage("tool", "ok", tool_call_id=f"c{i}", tool_name="terminal"),
            NewMessage("tool", "ok", tool_call_id=f"d{i}", tool_name="terminal"), NewMessage("assistant", f"a{i}")])
    return SessionId(sid)


@pytest.mark.parametrize("view", ["display", "active"])
def test_a_conversation_read_decodes_each_rows_tool_calls_once(store: Any, monkeypatch: pytest.MonkeyPatch,
                                                                     view: str):
    import json as json_module

    from persistence.conversation.messages import ConversationRequest
    sid = _calls_session(store, f"f02{view}", 6)
    real = json_module.loads
    seen = [0]

    def loads(text: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(text, str) and text.startswith("[{") and '"function"' in text:
            seen[0] += 1
        return real(text, *args, **kwargs)
    request = ConversationRequest(view=TranscriptView.DISPLAY if view == "display" else TranscriptView.ACTIVE,
                                  repair_alternation=True)
    monkeypatch.setattr(json_module, "loads", loads)
    messages = store.messages.read_conversation(sid, request)
    monkeypatch.setattr(json_module, "loads", real)
    assert seen[0] == 6                           # one per tool-calling assistant row
    assert sum(1 for m in messages if m.role == "assistant" and m.tool_calls) == 6


def test_two_replays_of_one_row_never_share_a_tool_call_list(store: Any):
    sid = _calls_session(store, "f02r", 2)
    resumed = store.messages.read_resume_conversations(sid)
    model = [m for m in resumed.model if m.tool_calls]
    shown = [m for m in resumed.display if m.tool_calls]
    assert model and shown and all(a.tool_calls is not b.tool_calls for a in model for b in shown)


def test_the_fast_row_equals_the_dataclass_constructor():
    from persistence import RowVisibility
    from persistence.sqlite_v2.conversation._messages_rows import Row, _new_row
    args = (7, "s", 3, "message", {"role": "user"}, RowVisibility.ACTIVE, 3, [], {"kind": "message"})
    assert _new_row(*args) == Row(*args)


# ------------------------------------------------------------------ O06 messages.read_anchored_view: assembly

def test_an_anchored_view_assembles_its_bookends_a_few_rows_at_a_time(store: Any, monkeypatch: pytest.MonkeyPatch):
    from persistence.sqlite_v2.conversation import _messages_rows
    sid = _plain_session(store, "o06", 50)                  # 200 rows, a text row within every 4
    rows = store.messages.read_transcript(sid, TranscriptRead(view=ALL))
    anchor = rows[100].id
    expected = store.messages.read_anchored_view(sid, anchor)
    real = _messages_rows._new_row
    built = [0]

    def counting(*args: Any) -> Any:
        built[0] += 1
        return real(*args)
    monkeypatch.setattr(_messages_rows, "_new_row", counting)
    view = store.messages.read_anchored_view(sid, anchor)
    assert view == expected and len(view.bookend_start) == 3 and len(view.bookend_end) == 3
    assert built[0] <= 40                                   # 11 window rows and a few per end (it read 139)


# ------------------------------------------------------------------ C2 cause: the evidence the bounce carries

def _migrated_carry(store: Any, sid: SessionId) -> tuple[list[tuple], int]:
    """A native compaction carrying ``q2`` forward, then rewritten to the shape the migration leaves for d9k5's three
    pairs (CAUSES.md rows 6, 7): the archived original hidden from display (content audience ``model``, no live-carry
    edit) and the carried copy shown at its own seq. Returns the display page before the rewrite (``(role,
    content)``; the native layout, which is legacy's: the copy in its original's slot) and the copy's id."""
    from session_rules.turns import SUMMARY_PREFIX

    from persistence.conversation.messages import Watermark
    ids = [o.id for o in store.messages.append_batch(sid, [
        NewMessage("user", "q1", timestamp=1000.0), NewMessage("assistant", "a1", timestamp=1001.0),
        NewMessage("user", "q2", timestamp=1002.0), NewMessage("assistant", "a2", timestamp=1003.0)]).outcomes]
    store.messages.compact(sid, [NewMessage("user", f"{SUMMARY_PREFIX}\nearlier", timestamp=1010.0),
                                 NewMessage("user", "q2", timestamp=1002.0)],
                           watermark=Watermark(last_active=ids[-1]), carried_tail_count=1)
    store.messages.append_batch(sid, [NewMessage("assistant", f"later {i}", timestamp=1020.0 + i) for i in range(4)])
    before = [(r.role, r.content) for r in store.messages.read_transcript_page(
        sid, TranscriptRead(view=TranscriptView.DISPLAY, limit=50)).rows]

    def write(conn: Any) -> int:
        original = int(ids[2])
        seq = conn.execute("SELECT seq FROM messages WHERE id = ?", (original,)).fetchone()[0]
        # The copy is the one the native marker names: since main c643c534b46 a uid-less replay has its own uid.
        copy = int(conn.execute("SELECT p.body FROM messages e JOIN parts p ON p.message_id = e.id AND p.ordinal = 14 "
                                "WHERE e.session_id = ? AND e.kind = 'edit' AND e.to_seq = ? AND e.edit_op = 'display'",
                                (str(sid), seq)).fetchone()[0])
        for (eid,) in conn.execute("SELECT id FROM messages WHERE session_id = ? AND kind = 'edit' AND to_seq = ? "
                                   "AND edit_op = 'display'", (str(sid), seq)).fetchall():
            conn.execute("DELETE FROM parts WHERE message_id = ?", (eid,))
            conn.execute("DELETE FROM messages WHERE id = ?", (eid,))
        for mid, audience in ((original, "model"), (copy, "all")):
            part = conn.execute("SELECT ordinal, kind, format, body FROM parts WHERE message_id = ? AND ordinal = 4",
                                (mid,)).fetchone()
            conn.execute("DELETE FROM parts WHERE message_id = ? AND ordinal = 4", (mid,))
            conn.execute("INSERT INTO parts(message_id, ordinal, kind, format, audience, body) VALUES (?, ?, ?, ?, ?, ?)",
                         (mid, *part[:3], audience, part[3]))
        return copy
    return before, store.holder().write(write)


@pytest.mark.xfail(strict=True, reason="C2 bounced to the supervisor: no stored slot names the copy's place")
def test_a_carried_copy_shows_in_its_originals_slot(store: Any):
    sid = seed_session(store, "c2")
    legacy, _copy = _migrated_carry(store, sid)
    page = store.messages.read_transcript_page(sid, TranscriptRead(view=TranscriptView.DISPLAY, limit=50))
    assert [(r.role, r.content) for r in page.rows] == legacy


def test_the_migrated_shape_shows_the_copy_at_its_own_seq(store: Any):
    """What v2 serves today on that shape: the same rows, the copy moved to its own (later) place."""
    sid = seed_session(store, "c2b")
    legacy, copy = _migrated_carry(store, sid)
    page = store.messages.read_transcript_page(sid, TranscriptRead(view=TranscriptView.DISPLAY, limit=50))
    served = [(r.role, r.content) for r in page.rows]
    assert sorted(served, key=repr) == sorted(legacy, key=repr) and served != legacy
    assert [r.id for r in page.rows].index(copy) > legacy.index(("user", "q2"))


# ------------------------------------------------------------------ review R1 (F2, F3, F4, F5, F6)

def test_a_lineage_offset_counts_twins_as_rows(store: Any):
    sid, _tools = _pruned_session(store, "c1l")
    whole = store.messages.read_transcript(sid, TranscriptRead(view=ALL))
    for offset in (0, 5, 28, 31):
        page = store.messages.read_transcript_page(sid, TranscriptRead(view=ALL, include_lineage=True, offset=offset,
                                                                       limit=3))
        assert [_key(r) for r in page.rows] == [_key(r) for r in whole[offset:offset + 3]], offset
        latest = store.messages.read_transcript_page(sid, TranscriptRead(view=ALL, include_lineage=True, latest=True,
                                                                         offset=offset, limit=3))
        end = len(whole) - offset
        assert [_key(r) for r in latest.rows] == [_key(r) for r in whole[max(0, end - 3):end]], offset


def test_an_offset_page_never_assembles_the_skipped_prefix(store: Any, monkeypatch: pytest.MonkeyPatch):
    from persistence.sqlite_v2.conversation import _messages_rows
    sid, _tools = _pruned_session(store, "c1w", turns=1)
    store.messages.append_batch(sid, [NewMessage("user" if i % 2 == 0 else "assistant", f"m{i}") for i in range(250)])
    whole = store.messages.read_transcript(sid, TranscriptRead(view=ALL))
    real = _messages_rows._new_row
    built = [0]

    def counting(*args: Any) -> Any:
        built[0] += 1
        return real(*args)
    monkeypatch.setattr(_messages_rows, "_new_row", counting)
    for offset in (50, 200):
        built[0] = 0
        page = store.messages.read_transcript_page(sid, TranscriptRead(view=ALL, offset=offset, limit=1))
        assert [_key(r) for r in page.rows] == [_key(r) for r in whole[offset:offset + 1]]
        assert built[0] <= 8, offset


def test_a_negative_offset_reads_as_none(store: Any):
    sid, _tools = _pruned_session(store, "c1n", turns=1)
    for latest in (False, True):
        zero = store.messages.read_transcript_page(sid, TranscriptRead(view=ALL, limit=3, latest=latest))
        negative = store.messages.read_transcript_page(sid, TranscriptRead(view=ALL, limit=3, offset=-1,
                                                                           latest=latest))
        assert ([_key(r) for r in negative.rows], negative.has_more) == ([_key(r) for r in zero.rows], zero.has_more)


def test_a_whole_card_tool_result_is_never_counted(store: Any):
    sid = seed_session(store, "f16w")
    body = "e" * 100_000
    store.messages.append_batch(sid, [NewMessage("assistant", "", tool_calls=(call("w"),)),
                                      NewMessage("tool", body, tool_call_id="w", tool_name="edit_file")])
    conn = reader(store)
    try:
        counted = _counting_length(conn)
        load_page(conn, sid, view="display", full=False)
        assert counted[0] == 0
    finally:
        conn.close()
    page = store.messages.read_transcript_page(sid, TranscriptRead(view=TranscriptView.DISPLAY, limit=5,
                                                                   tool_preview_chars=20))
    tool = next(r for r in page.rows if r.role == "tool")
    assert tool.content == body and not tool.content_truncated


def test_a_conversation_read_runs_no_row_dataclass_init(store: Any, monkeypatch: pytest.MonkeyPatch):
    from persistence.conversation.messages import ConversationRequest
    from persistence.sqlite_v2.conversation._messages_rows import Row
    sid = _calls_session(store, "f02i", 4)
    real = Row.__init__
    inits = [0]

    def counting(self: Any, *args: Any, **kwargs: Any) -> None:
        inits[0] += 1
        real(self, *args, **kwargs)
    monkeypatch.setattr(Row, "__init__", counting)
    store.messages.read_conversation(sid, ConversationRequest(repair_alternation=True))
    assert inits[0] == 0
