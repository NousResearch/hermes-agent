"""Regressions of the sqlite-v2 messages repository.

Each case pins the redundant work gone: a page or count statement compiled once and reused (a bare bound LIMIT made
SQLite recompile it on every call), no ``BEGIN``/``ROLLBACK`` around single-statement reads, no ``length()`` of a
spilled body a read does not need (character counts unchanged, non-ASCII and NUL included), a re-spilled body whose
stamp is recent left unwritten while a stale one is still refreshed for the payload GC, and the faster part and cell
construction equal to the dataclass path.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import quote

import pytest

import persistence_assembly
from persistence import SessionId
from persistence.conversation.messages import (
    ConversationPeer, ConversationRequest, HeldMessage, NewMessage, TranscriptRead, TranscriptView,
)
from persistence.sqlite_v2._backend import SQLiteV2Backend
from persistence.sqlite_v2.conversation import _messages_reads as reads
from persistence.sqlite_v2.conversation import _payloads
from persistence.sqlite_v2.conversation._messages_rows import load_ids, load_page
from persistence.sqlite_v2.conversation._parts import Part, cells_from_parts, part_of, sqlite_length
from persistence.sqlite_v2.projections.runner import PAYLOAD_GC_AGE_S
from tests.contracts._waiting import wait_past
from tests.persistence_sqlite_v2 import test_stmt_budgets as budgets
from tests.persistence_sqlite_v2.test_stmt_budgets import measuring

_traced_connections = budgets._traced_connections      # autouse: every holder connection carries the budget trace

PRINCIPAL = "uid:501"
WIDE = "\u00e9\u4e2d"                                    # two characters, five UTF-8 bytes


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


def seed_session(store: Any, sid: str, *, parent: str | None = None) -> SessionId:
    now = time.time()

    def write(conn: Any) -> None:
        conn.execute("INSERT OR IGNORE INTO principals(id, kind, created_at) VALUES (?, 'person', 0)", (PRINCIPAL,))
        conn.execute("INSERT INTO sessions(id, owner_principal_id, created_via, created_at) VALUES (?, ?, 'cli', ?)",
                     (sid, PRINCIPAL, now))
        if parent is not None:
            conn.execute("INSERT INTO links(session_id, kind, from_session_id, created_at) "
                         "VALUES (?, 'continuation', ?, ?)", (sid, parent, now))
    store.holder().write(write)
    return SessionId(sid)


def call(call_id: str) -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": "terminal", "arguments": "{\"cmd\": \"ls\"}"}}


def exchange(tag: str) -> list[NewMessage]:
    cid = f"call-{tag}"
    return [NewMessage("user", f"question {tag}"),
            NewMessage("assistant", f"checking {tag}", tool_calls=(call(cid),)),
            NewMessage("tool", "total 0\n" * 4, tool_call_id=cid, tool_name="terminal"),
            NewMessage("assistant", f"answer {tag}")]


def reader(store: Any) -> sqlite3.Connection:
    """A plain read connection on the store's files, attached as the holder's readers attach them."""
    paths = store.holder().paths
    conn = sqlite3.connect(f"file:{quote(str(paths['state']))}?mode=ro", uri=True, isolation_level=None)
    for key, schema in (("projections", "pj"), ("payloads", "pl")):
        conn.execute(f"ATTACH DATABASE ? AS {schema}", (f"file:{quote(str(paths[key]))}?mode=ro",))
    return conn


def recompiles(conn: sqlite3.Connection, run: Callable[[int], Any]) -> int:
    """How many authorizer callbacks ``run`` causes once warm: SQLite calls the authorizer while it compiles a
    statement, so a reused prepared statement causes none and a recompile causes some. The authorizer is installed
    before the warm-up run (installing one expires every prepared statement of the connection)."""
    seen = [0]

    def authorize(*_args: Any) -> int:
        seen[0] += 1
        return sqlite3.SQLITE_OK
    conn.set_authorizer(authorize)
    try:
        run(3)                                                      # compiled and cached on this connection
        seen[0] = 0
        for n in (2, 5, 7):
            run(n)
    finally:
        conn.set_authorizer(None)
    return seen[0]


# ------------------------------------------------------------------ V2C-F01: page and count statements compile once

def test_page_and_count_statements_are_compiled_once_per_connection(store: Any):
    sid = seed_session(store, "s1")
    store.messages.append_batch(sid, [m for tag in "abc" for m in exchange(tag)])
    conn = reader(store)
    try:
        runs: dict[str, Callable[[int], Any]] = {
            "messages.page.oldest": lambda n: load_page(conn, sid, view="active", limit=n, offset=n % 2),
            "messages.page.oldest (whole read)": lambda n: load_page(conn, sid, view="active"),
            "messages.page.latest": lambda n: load_page(conn, sid, view="display", latest=True, limit=n, offset=1),
            "messages.count.view": lambda n: reads.count_view(conn, sid, view="display", cap=n),
            "messages.tool_calls_before": lambda n: reads.tool_calls_before(conn, [sid], 10 ** 9, n),
            "messages.sweep.tool_calls": lambda n: list(reads.terminal_tool_calls(conn, 0.0)),
            "messages.sweep.tool_results": lambda n: list(reads.blocked_tool_results(conn, 0.0)),
        }
        for name, run in runs.items():
            assert recompiles(conn, run) == 0, f"{name} was recompiled"
    finally:
        conn.close()


def test_a_short_session_whole_read_returns_every_active_row_in_order(store: Any):
    sid = seed_session(store, "s2")
    ids = [o.id for o in store.messages.append_batch(sid, exchange("a") + exchange("b")).outcomes]
    conn = reader(store)
    try:
        rows = load_page(conn, sid, view="active")[0]
        assert [r.id for r in rows] == ids
        assert [r.id for r in load_page(conn, sid, view="active", limit=3, offset=2)[0]] == ids[2:5]
    finally:
        conn.close()


# ------------------------------------------------------------------ V2C-F18: single-statement reads run no transaction

def _begins(store: Any, run: Callable[[], Any]) -> int:
    with measuring(store) as window:
        run()
    return sum(1 for sql in window.traced if sql.strip().upper().startswith("BEGIN"))


def test_single_statement_message_reads_run_no_transaction(store: Any):
    sid = seed_session(store, "s3")
    ids = [o.id for o in store.messages.append_batch(sid, exchange("a")).outcomes]
    m = store.messages
    single: dict[str, Callable[[], Any]] = {
        "read_conversation": lambda: m.read_conversation(sid, ConversationRequest(repair_alternation=True)),
        "read_conversation(display)": lambda: m.read_conversation(sid, ConversationRequest(view=TranscriptView.DISPLAY)),
        "display_count": lambda: m.display_count(sid),
        "read_compression_cooldown": lambda: m.read_compression_cooldown(sid, time.time()),
        "read_compression_cooldown_snapshot": lambda: m.read_compression_cooldown_snapshot(sid),
        "latest_conversation_boundary": lambda: m.latest_conversation_boundary(ConversationPeer("k", "telegram")),
        "has_platform_message_id": lambda: m.has_platform_message_id(sid, "p1"),
        "active_message_ids": lambda: m.active_message_ids(sid),
        "active_watermark": lambda: m.active_watermark(sid),
        "count_all": lambda: m.count_all(),
        "has_any_message": lambda: m.has_any_message(),
        "message_role": lambda: m.message_role(sid, ids[0]),
        "conversation_revision": lambda: m.conversation_revision(sid),
        "assert_resume_safe(tip_only)": lambda: m.assert_resume_safe(sid, max_messages=100, tip_only=True),
        "transcript_handoffs_shown_before": lambda: m.transcript_handoffs_shown_before(sid, 10, [("u", "x")]),
        "transcript_tool_calls_before": lambda: m.transcript_tool_calls_before([sid], ids[-1]),
        "rewritten_held_row_ids": lambda: m.rewritten_held_row_ids(sid, [HeldMessage("user", "question a")]),
    }
    for name, run in single.items():
        assert _begins(store, run) == 0, f"{name} opened a read transaction around one statement"


def test_multi_statement_message_reads_keep_their_snapshot(store: Any):
    seed_session(store, "root")
    child = seed_session(store, "child", parent="root")
    store.messages.append_batch(SessionId("root"), exchange("a"))
    store.messages.append_batch(child, exchange("b"))
    m = store.messages
    multi: dict[str, Callable[[], Any]] = {
        "read_conversation(lineage)": lambda: m.read_conversation(child, ConversationRequest(include_lineage=True)),
        "conversation_revision(lineage)": lambda: m.conversation_revision(child, include_lineage=True),
        "assert_resume_safe(lineage)": lambda: m.assert_resume_safe(child, max_messages=100),
        "read_resume_conversations": lambda: m.read_resume_conversations(child),
        "transcript_cursor_state": lambda: m.transcript_cursor_state(child, 10 ** 9, [SessionId("root"), child]),
        "display_generations": lambda: m.display_generations(child, [SessionId("root"), child]),
    }
    for name, run in multi.items():
        assert _begins(store, run) == 1, f"{name} lost the snapshot its statements share"


def test_a_repeated_id_reads_its_row_once(store: Any):
    sid = seed_session(store, "s2d")
    ids = [o.id for o in store.messages.append_batch(sid, exchange("a")).outcomes]
    calling = ids[1]                                                # the assistant row with one tool call
    conn = reader(store)
    try:
        (once,) = load_ids(conn, sid, [calling])[0]
        (twice,) = load_ids(conn, sid, [calling, calling])[0]
    finally:
        conn.close()
    assert twice.parts == once.parts and twice.cells == once.cells
    assert len(json.loads(twice.cells["tool_calls"])) == 1


# ------------------------------------------------------------------ V2C-F16: spilled bodies' character counts

def _counting_length(conn: sqlite3.Connection) -> list[int]:
    """Replace ``length()`` on ``conn`` with a counting copy of SQLite's own (a connection's function wins over the
    built-in); returns the counter."""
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


def _spilled_session(store: Any, sid: str) -> tuple[SessionId, dict[str, str]]:
    seed_session(store, sid)
    tool_body = WIDE * 20_000 + "\x00after a NUL" + WIDE * 10                 # 100 KB of UTF-8, a NUL inside
    say_body = "z" * 1000 + WIDE * 20_000
    calls = (call("c-big") | {"function": {"name": "terminal", "arguments": "a" * 70_000}},)
    store.messages.append_batch(SessionId(sid), [
        NewMessage("user", "q"),
        NewMessage("assistant", say_body, tool_calls=calls),
        NewMessage("tool", tool_body, tool_call_id="c-big", tool_name="terminal"),
    ])
    return SessionId(sid), {"tool": tool_body, "assistant": say_body}


def _sql_chars(text: str) -> int:
    """SQLite's own count, taken as the page statement takes it: the UTF-8 bytes cast to TEXT."""
    conn = sqlite3.connect(":memory:")
    try:
        return conn.execute("SELECT length(CAST(CAST(? AS BLOB) AS TEXT))", (text,)).fetchone()[0]
    finally:
        conn.close()


def test_whole_body_reads_never_decode_a_spilled_body_in_sql_to_count_it(store: Any):
    sid, bodies = _spilled_session(store, "s4")
    conn = reader(store)
    try:
        counted = _counting_length(conn)
        rows = load_page(conn, sid, view="all", full=True)[0]
        assert counted[0] == 0
        by_role = {r.role: r for r in rows}
        assert by_role["tool"].cells["content"] == bodies["tool"]
        for role, body in bodies.items():
            row = by_role[role]
            assert row.content_spilled
            assert row.content_bytes == len(body.encode("utf-8"))
            assert row.content_chars == _sql_chars(body) == sqlite_length(body)
    finally:
        conn.close()


def test_preview_reads_count_only_plain_content_bodies(store: Any):
    sid, bodies = _spilled_session(store, "s5")
    conn = reader(store)
    try:
        counted = _counting_length(conn)
        rows = load_page(conn, sid, view="all", full=False)[0]
        assert counted[0] == 1                    # the tool result only (036 pp-b V2C-F16): never a dialogue body
        tool = next(r for r in rows if r.role == "tool")
        assert tool.content_chars == _sql_chars(bodies["tool"])
        assert tool.content_bytes == len(bodies["tool"].encode("utf-8"))
    finally:
        conn.close()


def test_a_previewed_non_ascii_spilled_tool_result_reports_its_exact_lengths(store: Any):
    sid, bodies = _spilled_session(store, "s6")
    page = store.messages.read_transcript_page(sid, TranscriptRead(view=TranscriptView.DISPLAY, limit=5, latest=True,
                                                                   tool_preview_chars=100))
    tool = next(r for r in page.rows if r.role == "tool")
    body = bodies["tool"]
    assert tool.content_truncated and tool.content == body[:100]
    assert tool.content_bytes == len(body.encode("utf-8"))
    assert tool.content_chars == sqlite_length(body) == body.index("\x00")
    whole = next(r for r in store.messages.read_transcript(sid) if r.role == "tool")
    assert whole.content == body and not whole.content_truncated


def test_a_role_part_naming_tool_still_gets_its_previewed_lengths(store: Any):
    """A stored ``system`` entry whose role part says ``tool`` previews as a tool result (the effective role decides),
    so its spilled content's character count must still come back on a preview read."""
    sid = seed_session(store, "s6r")
    body = WIDE * 20_000
    mid = store.messages.append(sid, NewMessage("system", body, tool_name="terminal"))
    store.holder().write(lambda conn: conn.execute(
        "INSERT INTO parts(message_id, ordinal, kind, format, audience, body) "
        "VALUES (?, 9, 'annotation', 'hermes.role', 'display', 'tool')", (mid,)))
    page = store.messages.read_transcript_page(sid, TranscriptRead(view=TranscriptView.DISPLAY, limit=5, latest=True,
                                                                   tool_preview_chars=100))
    (row,) = page.rows
    assert row.role == "tool" and row.content_truncated and row.content == body[:100]
    assert row.content_chars == len(body) and row.content_bytes == len(body.encode("utf-8"))


def test_sqlite_length_matches_the_builtin():
    for text in ("", "plain", WIDE * 3, "a\x00b", "\x00", "\U0001f600x"):
        assert sqlite_length(text) == _sql_chars(text), repr(text)


# ------------------------------------------------------------------ V2C-F15: re-spilled payload stamps

def _stamp(store: Any) -> tuple[str, float]:
    with store.holder().read() as conn:
        (row,) = conn.execute("SELECT sha256, created_at FROM pl.payloads").fetchall()
    return row[0], float(row[1])


def test_a_recent_respilled_body_is_not_rewritten(store: Any):
    sid = seed_session(store, "s7")
    body = WIDE * 20_000
    store.messages.append(sid, NewMessage("tool", body, tool_call_id="c1", tool_name="terminal"))
    sha, first = _stamp(store)
    wait_past(first)                                     # a rewrite would now carry a later stamp
    store.messages.append(sid, NewMessage("tool", body, tool_call_id="c2", tool_name="terminal"))
    assert _stamp(store) == (sha, first)


def test_a_stale_respilled_body_is_refreshed_before_the_gc_can_take_it(store: Any):
    sid = seed_session(store, "s8")
    body = WIDE * 20_000
    store.messages.append(sid, NewMessage("tool", body, tool_call_id="c1", tool_name="terminal"))
    sha, _first = _stamp(store)
    stale = time.time() - _payloads.REFRESH_AFTER_S - 60.0
    store.holder().write(lambda conn: conn.execute("UPDATE payloads SET created_at = ?", (stale,)), file="payloads")
    before = time.time()
    store.messages.append(sid, NewMessage("tool", body, tool_call_id="c2", tool_name="terminal"))
    again, refreshed = _stamp(store)
    assert again == sha and refreshed >= before


def test_the_refresh_margin_stays_well_inside_the_gc_grace():
    assert 0 < _payloads.REFRESH_AFTER_S <= PAYLOAD_GC_AGE_S / 4


# ------------------------------------------------------------------ V2C-F02: part and cell construction

def test_part_of_equals_the_dataclass_constructor():
    values = (4, "tool_result", "plain", "all", "c1", "terminal", "committed", "body", "ab" * 32, "full text")
    built = part_of(values)
    assert built == Part(*values) and hash(built) == hash(Part(*values)) and repr(built) == repr(Part(*values))
    with pytest.raises(AttributeError):
        built.body = "x"  # type: ignore[misc]  # still frozen


def test_cells_from_parts_reads_every_slot_kind():
    entry = {"role": "assistant", "created_at": 1.0, "token_count": 3, "finish_reason": "stop", "legacy_uid": "u",
             "kind": "observation"}
    parts = [Part(0, "reasoning", "plain", body="why"), Part(4, "text", "json", body="[1]"),
             Part(9, "annotation", "hermes.role", body="critic"),
             Part(15, "annotation", "hermes.tool_fields", body="{\"tool_name\": \"t\"}"),
             Part(16, "annotation", "hermes.compressed_summary", body="1"),
             Part(100, "tool_call", "json", body="{\"id\": 1}"), Part(101, "tool_call", "json", body="{\"id\": 2}")]
    cells = cells_from_parts(entry, parts)
    assert cells["content"] == [1] and cells["_content_format"] == "json" and cells["role"] == "critic"
    assert cells["reasoning"] == "why" and cells["tool_name"] == "t" and cells["_compressed_summary"] == 1
    assert cells["observed"] == 1 and cells["tool_calls"] == "[{\"id\": 1}, {\"id\": 2}]"
    assert list(cells)[:24] == ["role", "content", "tool_call_id", "tool_calls", "tool_name", "effect_disposition",
                                "timestamp", "token_count", "finish_reason", "reasoning", "reasoning_content",
                                "reasoning_details", "codex_reasoning_items", "codex_message_items",
                                "platform_message_id", "observed", "_compressed_summary", "api_content",
                                "display_kind", "display_metadata", "message_uid", "absorbed_message_uids",
                                "tool_call_uids", "tool_call_uid"]
