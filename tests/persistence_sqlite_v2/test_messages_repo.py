"""The sqlite-v2 messages, usage and usage-analytics repositories: unit cases, statement budgets (G1) and plans (G2).

Sessions are seeded with raw rows (the sessions repository is another task's), every transcript row through the
messages verbs. Budgets count with the counter of ``test_stmt_budgets`` (top-level statements through the holder,
transaction control and PRAGMAs excluded, ``executemany`` once); plans are judged by ``test_query_plans``' gate.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterator

import pytest

import persistence_assembly
from persistence import (
    CompressionClosed, CooldownRestoreRefused, MessageId, RowVisibility, SessionId, SessionRowMissing, TurnLeaseLost,
)
from persistence.conversation.messages import (
    ConversationPeer, ConversationRequest, CooldownSnapshot, DelegationDelivery, NewMessage, ReplaceMode, RowDisposition,
    TranscriptCursor, TranscriptRead, TranscriptView, batch_progress,
)
from persistence.sqlite_v2._backend import SQLiteV2Backend
from tests.persistence_sqlite_v2 import test_stmt_budgets as budgets
from tests.persistence_sqlite_v2.test_stmt_budgets import assert_no_projection_writes, assert_within, measuring

_traced_connections = budgets._traced_connections      # autouse: every holder connection carries the budget trace

PRINCIPAL = "uid:501"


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


def seed_session(store: Any, sid: str, *, end_reason: str | None = None, created_at: float | None = None,
                 parent: str | None = None, link_kind: str = "continuation") -> SessionId:
    now = time.time() if created_at is None else created_at

    def write(conn: Any) -> None:
        conn.execute("INSERT OR IGNORE INTO principals(id, kind, created_at) VALUES (?, 'person', 0)", (PRINCIPAL,))
        conn.execute("INSERT INTO sessions(id, owner_principal_id, created_via, created_at, ended_at, end_reason) "
                     "VALUES (?, ?, 'cli', ?, ?, ?)", (sid, PRINCIPAL, now, now if end_reason else None, end_reason))
        if parent is not None:
            conn.execute("INSERT INTO links(session_id, kind, from_session_id, created_at) VALUES (?, ?, ?, ?)",
                         (sid, link_kind, parent, now))
    store.holder().write(write)
    return SessionId(sid)


def raw(store: Any, sql: str, params: tuple = ()) -> list:
    with store.holder().read() as conn:
        return conn.execute(sql, params).fetchall()


def take_lease(store: Any, sid: str, holder: str, *, expires_in: float = 300.0) -> None:
    now = time.time()
    store.holder().write(lambda conn: conn.execute(
        "INSERT INTO leases(session_id, resource, holder, acquired_at, expires_at) VALUES (?, 'turn', ?, ?, ?) "
        "ON CONFLICT(session_id, resource) DO UPDATE SET holder = excluded.holder, expires_at = excluded.expires_at",
        (sid, holder, now, now + expires_in)))


def call(call_id: str, name: str = "terminal") -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps({"cmd": "ls"})}}


def test_a_newer_compaction_checkpoint_removes_the_older_ones(store: Any):
    """Codex's native compaction writes a cumulative checkpoint of about 120 KB with every reply; only the newest is
    ever replayed. The rows keep their other reasoning items and their ownership version."""
    from persistence.sqlite_v2.conversation._messages_rows import load_page

    sid = seed_session(store, "codex")

    def reply(n: int, size: int) -> list[NewMessage]:
        items = [{"type": "reasoning", "id": f"r{n}"}] if n else []
        return [NewMessage("user", f"q{n}"), NewMessage("assistant", f"a{n}", codex_reasoning_items=[
            *items, {"type": "compaction", "encrypted_content": f"{n}" * size}])]

    outcomes = [o for n, size in enumerate((120_000, 50, 120_000)) for o in store.messages.append_batch(
        sid, reply(n, size)).outcomes]
    replies = [m.codex_reasoning_items for m in store.messages.read_conversation(sid) if m.role == "assistant"]
    assert replies == [None, [{"type": "reasoning", "id": "r1"}], reply(2, 120_000)[1].codex_reasoning_items]
    with store.holder().read() as conn:
        assert [r.snapshot for r in load_page(conn, sid)[0]] == [o.db_row_snapshot for o in outcomes]
    # An empty marker supersedes nothing.
    store.messages.append(sid, NewMessage("assistant", "a3", codex_reasoning_items=[{"type": "compaction"}]))
    assert store.messages.read_conversation(sid)[5].codex_reasoning_items == replies[2]


def exchange(tag: str, *, tool_body: str = "total 0\n" * 40, tool_name: str = "terminal") -> list[NewMessage]:
    cid = f"call-{tag}"
    return [NewMessage("user", f"question {tag}"),
            NewMessage("assistant", f"checking {tag}", tool_calls=(call(cid, tool_name),)),
            NewMessage("tool", tool_body, tool_call_id=cid, tool_name=tool_name),
            NewMessage("assistant", f"answer {tag}")]


# ------------------------------------------------------------------ append and read back

def test_append_batch_round_trips_every_cell(store: Any):
    sid = seed_session(store, "s1")
    rows = [
        NewMessage("user", "hello \ud800 world", timestamp=10.0, platform_message_id="p1",
                   display_metadata={"a": 1}, data_use=("memory",)),
        NewMessage("assistant", "thinking", timestamp=11.0, tool_calls=(call("c1"),), reasoning="why",
                   reasoning_content="", reasoning_details=[{"k": 1}], codex_reasoning_items=[1],
                   codex_message_items=[2], finish_reason="tool_calls", token_count=7),
        NewMessage("tool", {"structured": True}, timestamp=12.0, tool_call_id="c1", tool_name="terminal",
                   effect_disposition="committed"),
        NewMessage("user", "\x00json:not structured", timestamp=13.0, api_content="sent instead",
                   compressed_summary=True, display_kind="steer"),
    ]
    result = store.messages.append_batch(sid, rows)
    assert [o.disposition for o in result.outcomes] == [RowDisposition.APPENDED] * 4
    assert result.inserted == 4
    out = store.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.ALL))
    assert [r.id for r in out] == [o.id for o in result.outcomes]
    user, assistant, tool, steer = out
    assert user.content == "hello \ufffd world" and user.platform_message_id == "p1"
    assert user.display_metadata == {"a": 1, "data_use": ["memory"]}
    assert assistant.tool_calls == [call("c1")] and assistant.reasoning == "why" and assistant.reasoning_content == ""
    assert json.loads(assistant.reasoning_details) == [{"k": 1}] and assistant.token_count == 7
    assert assistant.finish_reason == "tool_calls" and assistant.tool_call_uids is not None
    assert tool.content == {"structured": True} and tool.tool_call_id == "c1" and tool.effect_disposition == "committed"
    uid_map = json.loads(assistant.tool_call_uids)
    assert tool.tool_call_uid == uid_map["c1"] == result.outcomes[2].tool_call_uid
    assert steer.content == "\x00json:not structured" and steer.api_content == "sent instead"
    assert steer.compressed_summary and steer.display_kind == "steer"
    assert all(r.visibility is RowVisibility.ACTIVE for r in out)
    assert all(o.message_uid for o in result.outcomes)


def test_append_guards(store: Any):
    with pytest.raises(SessionRowMissing):
        store.messages.append(SessionId("nope"), NewMessage("user", "x"))
    closed = seed_session(store, "closed", end_reason="compression")
    seed_session(store, "closed-tip", parent="closed")
    with pytest.raises(CompressionClosed) as caught:
        store.messages.append(closed, NewMessage("user", "x"))
    assert caught.value.tip == "closed-tip"
    sid = seed_session(store, "leased")
    take_lease(store, "leased", "h1")
    with pytest.raises(TurnLeaseLost):
        store.messages.append(sid, NewMessage("user", "x"), turn_lease_holder="h2")
    assert store.messages.append(sid, NewMessage("user", "x"), turn_lease_holder="h1")
    take_lease(store, "leased", "h1", expires_in=-5)
    store.messages.append(sid, NewMessage("user", "y"), turn_lease_holder="h1", turn_lease_ttl_seconds=60)
    (expires,) = raw(store, "SELECT expires_at FROM leases WHERE session_id = 'leased'")[0]
    assert expires > time.time() + 30                                   # an expired lease still naming us is renewed


def test_a_failed_batch_carries_its_progress(store: Any):
    sid = seed_session(store, "prog")
    take_lease(store, "prog", "other")
    with pytest.raises(TurnLeaseLost) as caught:
        store.messages.append_batch(sid, exchange("a"), turn_lease_holder="me", chunk_rows=2)
    progress = batch_progress(caught.value)
    assert progress is not None and progress.outcomes == () and len(progress.uids) == 4
    assert all(u.message_uid for u in progress.uids)


class _Injected(RuntimeError):
    """A failure injected into one chunk's write, after its rows went in."""


def _fail_chunk(monkeypatch: Any, chunk: int) -> None:
    """Make the part insert of the ``chunk``-th batch write (1-based) raise after its rows went in."""
    from persistence.sqlite_v2.conversation import _messages_append as module
    real, calls = module.insert_parts, []

    def insert(*args: Any, **kwargs: Any) -> Any:
        calls.append(None)
        out = real(*args, **kwargs)
        if len(calls) == chunk:
            raise _Injected("injected write failure")
        return out
    monkeypatch.setattr(module, "insert_parts", insert)


def _tool_live() -> list[dict[str, Any]]:
    return [{"role": "user", "content": "u1", "timestamp": 1790553600.0},
            {"role": "assistant", "content": "", "timestamp": 1790553601.0, "tool_calls": [call("call-1", "t")]},
            {"role": "tool", "content": "r1", "timestamp": 1790553602.0, "tool_call_id": "call-1", "tool_name": "t"},
            {"role": "user", "content": "u2", "timestamp": 1790553603.0}]


def test_a_failed_chunk_is_undone_and_its_progress_carries_the_committed_rows(store: Any, monkeypatch: Any):
    """The batch-progress contract's injected chunk failure, on the v2 write seam: the first chunk stays committed and
    comes back on the error, the failed chunk's rows are undone, its tool result keeps the uid its call (committed
    in the first chunk) was stored with, and a retry after stamping repairs the committed rows in place."""
    from persistence.conversation.messages import RowUids, stamp_live
    sid = seed_session(store, "bp-chunk")
    live = _tool_live()
    _fail_chunk(monkeypatch, 2)
    with pytest.raises(_Injected) as caught:
        store.messages.append_batch(sid, [NewMessage.from_live(m) for m in live], chunk_rows=2)
    monkeypatch.undo()
    progress = batch_progress(caught.value)
    assert progress is not None and len(progress.uids) == 4
    assert [o.disposition for o in progress.outcomes] == [RowDisposition.APPENDED] * 2
    assert [r.id for r in store.messages.read_transcript(sid)] == [o.id for o in progress.outcomes]
    for outcome, uids in zip(progress.outcomes, progress.uids):
        assert uids == RowUids(outcome.message_uid, outcome.tool_call_uids, outcome.tool_call_uid)
    call_uid = progress.outcomes[1].tool_call_uids["call-1"]
    assert call_uid and progress.uids[2].tool_call_uid == call_uid
    stamp_live(live, progress)
    result = store.messages.append_batch(sid, [NewMessage.from_live(m) for m in live], chunk_rows=2)
    assert [o.disposition for o in result.outcomes] == [RowDisposition.REPAIRED] * 2 + [RowDisposition.APPENDED] * 2
    rows = store.messages.read_transcript(sid)
    assert [r.content for r in rows] == ["u1", "", "r1", "u2"] and rows[2].tool_call_uid == call_uid


def test_a_failed_single_transaction_commits_nothing(store: Any, monkeypatch: Any):
    from persistence.conversation.messages import stamp_live
    sid = seed_session(store, "bp-one")
    live = _tool_live()
    _fail_chunk(monkeypatch, 1)
    with pytest.raises(_Injected) as caught:
        store.messages.append_batch(sid, [NewMessage.from_live(m) for m in live])
    progress = batch_progress(caught.value)
    assert progress is not None and progress.outcomes == () and len(progress.uids) == 4
    assert store.messages.read_transcript(sid) == ()
    stamp_live(live, progress)
    assert all("_row_id" not in m for m in live)


def test_repair_and_adopt(store: Any):
    sid = seed_session(store, "rep")
    first = store.messages.append_batch(sid, [NewMessage("user", "original")]).outcomes[0]
    same = store.messages.append_batch(sid, [NewMessage("user", "original", repair_target=first.id)]).outcomes[0]
    assert same.disposition is RowDisposition.REPAIRED and same.id == first.id
    changed = store.messages.append_batch(sid, [NewMessage("user", "rewritten", repair_target=first.id,
                                                           db_row_snapshot=first.db_row_snapshot)]).outcomes[0]
    assert changed.disposition is RowDisposition.REPAIRED and changed.db_row_snapshot != first.db_row_snapshot
    assert store.messages.read_transcript(sid)[0].content == "rewritten"
    stale = store.messages.append_batch(sid, [NewMessage("user", "late", repair_target=first.id,
                                                         db_row_snapshot=first.db_row_snapshot)]).outcomes[0]
    assert stale.disposition is RowDisposition.ADOPTED and stale.canonical_row["content"] == "rewritten"
    restored = store.messages.append_batch(sid, [NewMessage("user", "rewritten", message_uid=first.message_uid,
                                                            restored_from_store=True)]).outcomes[0]
    assert restored.disposition is RowDisposition.REPAIRED and restored.id == first.id
    assert len(store.messages.read_transcript(sid)) == 1


def test_spilled_bodies_read_back_whole(store: Any):
    sid = seed_session(store, "big")
    body = "x" * (70 * 1024) + "end"
    mid = store.messages.append(sid, NewMessage("tool", body, tool_call_id="c", tool_name="terminal"))
    (inline, sha) = raw(store, "SELECT body, blob_sha256 FROM parts WHERE message_id = ? AND ordinal = 4", (mid,))[0]
    assert len(inline) == 8192 and sha
    assert store.messages.read_transcript(sid)[0].content == body
    page = store.messages.read_transcript_page(sid, TranscriptRead(view=TranscriptView.DISPLAY, limit=5, latest=True,
                                                                   tool_preview_chars=100))
    (row,) = page.rows
    assert row.content_truncated and row.content == "x" * 100
    assert row.content_bytes == len(body.encode()) and row.content_chars == len(body)
    assert store.messages.read_display_message(sid, mid).content == body


# ------------------------------------------------------------------ visibility, paging and cursors

def cover(store: Any, sid: str, message_id: int, kind: str) -> None:
    def write(conn: Any) -> None:
        (seq,) = conn.execute("SELECT seq FROM messages WHERE id = ?", (message_id,)).fetchone()
        (nxt,) = conn.execute("SELECT MAX(seq) + 1 FROM messages WHERE session_id = ?", (sid,)).fetchone()
        if kind == "deactivate":
            conn.execute("INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq, edit_op) "
                         "VALUES (?, ?, 'edit', 0, ?, ?, 'deactivate')", (sid, nxt, seq, seq))
        else:
            conn.execute("INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq) "
                         "VALUES (?, ?, ?, 0, ?, ?)", (sid, nxt, kind, seq, seq))
    store.holder().write(write)


def test_views_follow_the_covers(store: Any):
    sid = seed_session(store, "vis")
    ids = [o.id for o in store.messages.append_batch(sid, exchange("a")).outcomes]
    cover(store, "vis", ids[0], "prune")
    cover(store, "vis", ids[1], "deactivate")
    all_rows = store.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.ALL))
    assert [r.visibility for r in all_rows] == [RowVisibility.COMPACTION_ARCHIVED, RowVisibility.REWOUND,
                                                RowVisibility.ACTIVE, RowVisibility.ACTIVE]
    assert [r.id for r in store.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.DISPLAY))] == [
        ids[0], ids[2], ids[3]]
    assert store.messages.active_message_ids(sid) == (ids[2], ids[3])
    assert store.messages.active_watermark(sid).last_active == ids[3]
    assert store.messages.display_count(sid) == 3
    assert store.messages.message_storage_state(ids[1]).visibility is RowVisibility.REWOUND
    assert store.messages.message_role(sid, ids[1]) is None and store.messages.message_role(sid, ids[2]) == "tool"


def test_the_visibility_index_answers_as_visibility_of():
    """The lookup ``assemble`` builds once per read gives every seq the visibility the cover loop gives it, for covers
    of every kind, ranged or not, overlapping, and reaching past their own seq."""
    import random

    from persistence.sqlite_v2.conversation._messages_rows import visibility_index, visibility_of

    rnd = random.Random(36)
    kinds = [("rewind", None), ("compaction", None), ("prune", None), ("edit", "deactivate"), ("edit", "content"),
             ("edit", "display"), ("edit", None)]
    for _ in range(500):
        covers = []
        for _ in range(rnd.randint(0, 10)):
            kind, op = rnd.choice(kinds)
            lo = rnd.randint(1, 40)
            ranged = rnd.random() > 0.15
            covers.append((rnd.randint(1, 50), kind, op, lo if ranged else None,
                           lo + rnd.randint(0, 15) if ranged else None))
        lookup = visibility_index(covers)
        assert all(lookup(seq) == visibility_of(seq, covers) for seq in range(1, 70)), covers


def test_counts_and_latest_reads_agree_with_the_rows_under_many_covers(store: Any):
    """A session whose hidden ranges outnumber its pages: the counts read by visible range, the latest-role walk and
    the cursor counts match what the row reads show."""
    sid = seed_session(store, "many")
    ids = [o.id for k in range(12) for o in store.messages.append_batch(sid, exchange(str(k))).outcomes]
    for n, mid in enumerate(ids[:-6]):
        if n % 3 == 0:
            cover(store, "many", mid, "deactivate")
        elif n % 7 == 0:
            cover(store, "many", mid, "rewind")
        elif n % 5 == 0:
            cover(store, "many", mid, "prune")
    for mid in ids[-5:]:                                   # the newest rows hidden: the latest walk pages back
        cover(store, "many", mid, "deactivate")
    shown = store.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.DISPLAY))
    active = [r for r in store.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.ALL))
              if r.visibility is RowVisibility.ACTIVE]
    assert store.messages.display_count(sid) == len(shown)
    assert store.messages.active_message_ids(sid) == tuple(r.id for r in active)
    assert store.messages.latest_conversation_role(sid) == active[-1].role
    assert store.messages.active_watermark(sid).last_active == active[-1].id


def _walked_role(store: Any, sid: str) -> Any:
    """The latest role as the assembled walk reads it (the fast path's oracle)."""
    from persistence.sqlite_v2.conversation import _messages_reads as reads

    with store.holder().read() as conn:
        return next((row.role for row in reads.walk_back(conn, sid, view="active", first=4)
                     if row.role not in ("session_meta", "system")), None)


def test_the_latest_role_read_off_the_log_answers_as_the_assembled_walk(store: Any):
    """``latest_conversation_role`` reads the newest active role off the log; across covers of every kind, trailing
    ``system``/``session_meta`` rows, roles outside the base four, edits and tool-fields parts (which hand
    the answer to the assembled walk) it answers as the walk does."""
    import random

    from persistence.sqlite_v2.conversation import _messages_reads as reads

    rnd = random.Random(57188)
    roles = ["user", "assistant", "tool", "system", "session_meta", "reviewer"]
    answered = 0
    for n in range(40):
        sid = f"role{n}"
        seed_session(store, sid)
        batch = [NewMessage(rnd.choice(roles), f"m{k}", tool_call_id="c1" if rnd.random() < 0.1 else None)
                 for k in range(rnd.randint(0, 9))]
        ids = [o.id for o in store.messages.append_batch(SessionId(sid), batch).outcomes] if batch else []
        for mid in ids:
            pick = rnd.random()
            if pick < 0.12:
                cover(store, sid, mid, "deactivate")
            elif pick < 0.2:
                cover(store, sid, mid, rnd.choice(["rewind", "prune"]))
        if ids and rnd.random() < 0.3:
            store.messages.set_message_api_content(SessionId(sid), ids[-1], f"m{len(ids) - 1}", "edited")
        assert store.messages.latest_conversation_role(SessionId(sid)) == _walked_role(store, sid), sid
        with store.holder().read() as conn:
            answered += reads.latest_role(conn, sid)[0]
    assert 20 <= answered < 40                              # most read off the log; edited tails take the walk
    seed_session(store, "aliased")
    store.messages.append_batch(SessionId("aliased"), [NewMessage("user", "q"), NewMessage("system", "s")])
    assert store.messages.latest_conversation_role(SessionId("aliased")) == "user" == _walked_role(store, "aliased")
    with store.holder().read() as conn:
        assert reads.latest_role(conn, "aliased") == (True, "user")
        assert reads.latest_role(conn, "nobody") == (True, None)


def test_the_latest_role_hands_spilled_redacted_and_distant_rows_to_the_walk(store: Any):
    """A role part spilled past its inline preview or redacted, and an answer older than the newest 64 seqs, are read
    by the assembled walk: the fast read never answers from a preview, a missing body or a long hidden tail."""
    from persistence.sqlite_v2.conversation import _messages_reads as reads

    long_role = "r" * 70_000
    seed_session(store, "spilled")
    store.messages.append_batch(SessionId("spilled"), [NewMessage("user", "q"), NewMessage(long_role, "x")])
    assert store.messages.latest_conversation_role(SessionId("spilled")) == long_role == _walked_role(store, "spilled")
    seed_session(store, "redacted")
    store.messages.append_batch(SessionId("redacted"), [NewMessage("user", "q"), NewMessage("reviewer", "x")])
    store.holder().write(lambda conn: conn.execute(
        "UPDATE parts SET format = 'redacted', body = NULL WHERE ordinal = 9 AND message_id IN "
        "(SELECT id FROM messages WHERE session_id = 'redacted')"))
    assert store.messages.latest_conversation_role(SessionId("redacted")) == _walked_role(store, "redacted")
    seed_session(store, "distant")
    ids = [o.id for o in store.messages.append_batch(SessionId("distant"), [
        NewMessage("user" if k % 2 == 0 else "assistant", f"m{k}") for k in range(100)]).outcomes]
    for mid in ids[20:]:                                   # the newest 80 rows hidden: 160 seqs past the answer
        cover(store, "distant", mid, "deactivate")
    with store.holder().read() as conn:
        assert reads.latest_role(conn, "distant") == (False, None)
        assert reads.latest_role(conn, "spilled")[0] is False and reads.latest_role(conn, "redacted")[0] is False
    assert store.messages.latest_conversation_role(SessionId("distant")) == "assistant" == _walked_role(store, "distant")


def test_latest_pages_walk_back_with_cursors(store: Any):
    sid = seed_session(store, "page")
    for k in range(10):
        store.messages.append_batch(sid, exchange(str(k)))
    request = TranscriptRead(view=TranscriptView.DISPLAY, limit=15, latest=True, tool_preview_chars=40)
    seen: list[int] = []
    page = store.messages.read_transcript_page(sid, request)
    while True:
        seen = [r.id for r in page.rows] + seen
        assert len(page.rows) == 15 or not page.has_more
        if not page.has_more:
            assert page.next_cursor is None
            break
        cursor = TranscriptCursor.decode(page.next_cursor.encode())
        page = store.messages.read_transcript_page(sid, TranscriptRead(
            view=TranscriptView.DISPLAY, limit=15, latest=True, before_cursor=cursor, tool_preview_chars=40))
    assert seen == [r.id for r in store.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.DISPLAY))]
    assert len(seen) == 40
    other = seed_session(store, "other")
    with pytest.raises(ValueError):
        store.messages.read_transcript_page(other, TranscriptRead(
            view=TranscriptView.DISPLAY, limit=5, latest=True, before_cursor=cursor))


def test_a_cursor_survives_a_rewind_inside_the_page(store: Any):
    sid = seed_session(store, "cur")
    ids = [o.id for k in range(3) for o in store.messages.append_batch(sid, exchange(str(k))).outcomes]
    first = store.messages.read_transcript_page(sid, TranscriptRead(view=TranscriptView.DISPLAY, limit=4, latest=True))
    cursor = first.next_cursor
    cover(store, "cur", ids[7], "rewind")                 # the cursor's own row and the page above it move
    cover(store, "cur", ids[5], "prune")
    rest = store.messages.read_transcript_page(sid, TranscriptRead(view=TranscriptView.DISPLAY, limit=20, latest=True,
                                                                   before_cursor=cursor))
    assert [r.id for r in rest.rows] == ids[:7] and not rest.has_more
    assert rest.rows[5].visibility is RowVisibility.COMPACTION_ARCHIVED


def test_offset_and_after_id_paging(store: Any):
    sid = seed_session(store, "off")
    ids = [o.id for o in store.messages.append_batch(sid, exchange("a") + exchange("b")).outcomes]
    page = store.messages.read_transcript_page(sid, TranscriptRead(limit=3, offset=2))
    assert [r.id for r in page.rows] == ids[2:5] and page.has_more
    after = store.messages.read_transcript(sid, TranscriptRead(after_id=ids[4]))
    assert [r.id for r in after] == ids[5:]
    latest = store.messages.read_transcript(sid, TranscriptRead(limit=2, offset=1, latest=True))
    assert [r.id for r in latest] == ids[5:7]


# ------------------------------------------------------------------ tool previews

def preview_page(store: Any, sid: SessionId, **extra: Any) -> Any:
    return store.messages.read_transcript_page(sid, TranscriptRead(view=TranscriptView.DISPLAY, limit=50, latest=True,
                                                                   tool_preview_chars=20, **extra))


def test_previews_slice_generic_tools_only(store: Any):
    sid = seed_session(store, "prev")
    long = "line of output\n" * 50
    store.messages.append_batch(sid, [
        NewMessage("user", long),
        NewMessage("tool", long, tool_call_id="a", tool_name="terminal"),
        NewMessage("tool", long, tool_call_id="b", tool_name="patch"),
        NewMessage("tool", long, tool_call_id="c", tool_name="custom_card"),
        NewMessage("tool", json.dumps({"output": long, "exit_code": 3, "error": None}), tool_call_id="d",
                   tool_name="terminal"),
        NewMessage("tool", long, tool_call_id="e", tool_name="read_file"),
    ])
    rows = preview_page(store, sid, extra_whole_tool_names=frozenset({"custom_card"})).rows
    user, terminal, patch, custom, envelope, read = rows
    assert not user.content_truncated and user.content == long
    assert terminal.content_truncated and terminal.content == long[:20]
    assert terminal.content_bytes == len(long.encode()) and terminal.content_chars == len(long)
    assert not patch.content_truncated and patch.content == long
    assert not custom.content_truncated
    assert envelope.content_truncated and json.loads(envelope.content) == {"output": long[:20], "exit_code": 3}
    assert read.content_truncated
    unpreviewed = store.messages.read_transcript_page(sid, TranscriptRead(view=TranscriptView.DISPLAY, limit=50,
                                                                          latest=True)).rows
    assert not any(r.content_truncated for r in unpreviewed) and unpreviewed[1].content == long


def test_a_media_reply_keeps_a_non_generic_result_whole(store: Any):
    sid = seed_session(store, "media")
    long = "rendered " * 20
    store.messages.append_batch(sid, [
        NewMessage("user", "draw"),
        NewMessage("tool", long, tool_call_id="a", tool_name="plugin_render"),
        NewMessage("assistant", "MEDIA:/tmp/x.png"),
        NewMessage("tool", long, tool_call_id="b", tool_name="terminal"),
    ])
    rows = preview_page(store, sid).rows
    assert not rows[1].content_truncated and rows[3].content_truncated


# ------------------------------------------------------------------ display reads

def test_read_display_message(store: Any):
    parent = seed_session(store, "par")
    child = seed_session(store, "chi", parent="par")
    a = store.messages.append(parent, NewMessage("user", "in the parent"))
    b = store.messages.append(child, NewMessage("user", "in the child"))
    model_only = store.messages.append(child, NewMessage("user", "model", api_content="other"))
    assert store.messages.read_display_message(child, a).content == "in the parent"
    assert store.messages.read_display_message(child, a, include_lineage=False) is None
    assert store.messages.read_display_message(parent, b) is None
    cover(store, "chi", b, "rewind")
    assert store.messages.read_display_message(child, b) is None
    assert store.messages.read_display_message(child, model_only) is not None


def test_gateway_input_owner_row(store: Any):
    sid = seed_session(store, "gw")
    owned = {"gateway_input_owner": "o1"}
    first = store.messages.append(sid, NewMessage("user", "one", display_metadata=owned))
    newer = store.messages.append(sid, NewMessage("user", "two", display_metadata=owned))
    store.messages.append(sid, NewMessage("user", "seen", display_metadata=owned, observed=True))
    store.messages.append(sid, NewMessage("assistant", "not a user row", display_metadata=owned))
    assert store.messages.gateway_input_owner_row(sid, "o1") == newer
    assert store.messages.has_gateway_input_owner(sid, "o1") and not store.messages.has_gateway_input_owner(sid, "o2")
    cover(store, "gw", newer, "prune")
    assert store.messages.gateway_input_owner_row(sid, "o1") == first
    assert store.messages.has_gateway_input_owner(sid, "o1")
    big = {"gateway_input_owner": "o3", "pad": "p" * (70 * 1024)}
    spilled = store.messages.append(sid, NewMessage("user", "big", display_metadata=big))
    (sha,) = raw(store, "SELECT blob_sha256 FROM parts WHERE message_id = ? AND ordinal = 7", (spilled,))[0]
    assert sha is not None
    assert store.messages.gateway_input_owner_row(sid, "o3") == spilled


def test_tool_payload_sweeps(store: Any):
    sid = seed_session(store, "sweep")
    store.messages.append_batch(sid, [
        NewMessage("user", "go", timestamp=100.0),
        NewMessage("assistant", "", timestamp=101.0, tool_calls=(call("t1", "Terminal"),)),
        NewMessage("tool", "Command BLOCKED by policy", timestamp=102.0, tool_call_id="t1", tool_name="terminal"),
        NewMessage("tool", "fine", timestamp=103.0, tool_call_id="t2", tool_name="terminal"),
        NewMessage("assistant", "", timestamp=50.0, tool_calls=(call("old"),)),
    ])
    calls = list(store.messages.terminal_tool_call_payloads(since_ts=100.0))
    assert [(s, json.loads(c)) for s, c in calls] == [("sweep", [call("t1", "Terminal")])]
    blocked = list(store.messages.blocked_tool_result_payloads(since_ts=0.0))
    assert blocked == [("sweep", "t1", "terminal", "Command BLOCKED by policy")]
    stream = store.messages.terminal_tool_call_payloads(since_ts=0.0)
    next(stream)
    stream.close()                                       # closing ends the read


# ------------------------------------------------------------------ edits, reactions, cooldowns

def test_edits_overlay_their_rows(store: Any):
    sid = seed_session(store, "ed")
    ids = [o.id for o in store.messages.append_batch(sid, [
        NewMessage("user", "draft", display_metadata={"keep": 1, "drop": 2}),
        NewMessage("assistant", "reply"),
        NewMessage("user", "draft"),
    ]).outcomes]
    revision = store.messages.conversation_revision(sid)
    assert store.messages.set_user_message_content(sid, ids[0], "final", {"drop": None, "new": 3})
    row = store.messages.read_transcript(sid)[0]
    assert row.content == "final" and row.display_metadata == {"keep": 1, "new": 3}
    assert store.messages.conversation_revision(sid).as_tuple() != revision.as_tuple()
    assert not store.messages.set_user_message_content(sid, ids[1], "x")
    assert store.messages.set_latest_user_api_content(sid, "draft", "sent")
    assert store.messages.read_transcript(sid)[2].api_content == "sent"
    assert store.messages.set_message_api_content(sid, ids[0], "final", "sent0")
    assert not store.messages.set_message_api_content(sid, ids[0], "wrong", "x")
    assert store.messages.set_latest_matching_message_display_kind(sid, role="assistant", content="reply",
                                                                   display_kind="k", display_metadata={"m": 1})
    assistant = store.messages.read_transcript(sid)[1]
    assert assistant.display_kind == "k" and assistant.display_metadata == {"m": 1}
    assert store.messages.deactivate_messages_by_display_kind(sid, "k") == 1
    assert store.messages.deactivate_message(sid, ids[2])
    assert not store.messages.deactivate_message(sid, MessageId(999999))
    assert store.messages.active_message_ids(sid) == (ids[0],)


def test_reactions(store: Any):
    sid = seed_session(store, "re")
    mid = store.messages.append(sid, NewMessage("assistant", "hi"))
    assert [r.emoji for r in store.messages.set_reaction(sid, mid, "👍", author="user")] == ["👍"]
    store.messages.set_reaction(sid, mid, "🎉", author="agent")
    assert sorted(r.emoji for r in store.messages.set_reaction(sid, mid, "❤", author="user")) == ["❤", "🎉"]
    meta = store.messages.read_transcript(sid)[0].display_metadata
    assert sorted(r["emoji"] for r in meta["reactions"]) == ["❤", "🎉"]
    unseen = store.messages.take_unseen_reactions(sid)
    assert [(u.row_id, u.emoji, u.text) for u in unseen] == [(mid, "❤", "hi")]
    assert store.messages.take_unseen_reactions(sid) == ()
    assert [r.emoji for r in store.messages.set_reaction(sid, mid, "❤", author="user")] == ["🎉"]
    assert store.messages.set_reaction(sid, MessageId(424242), "x", author="user") is None


@pytest.mark.parametrize("write", ["compact", "replace"])
def test_a_carried_copy_takes_its_rows_reactions_seen_or_not(store: Any, write: str):
    """The rows a compaction or a whole-transcript replace carries on are the same messages: a reaction not yet told to
    the agent is announced once, one it was told about is not, and a second click takes either off."""
    sid = seed_session(store, "carry")
    m = store.messages
    ids = [o.id for o in m.append_batch(sid, [
        NewMessage("user", "old", timestamp=1.0), NewMessage("assistant", "older", timestamp=2.0),
        NewMessage("user", "ask", timestamp=3.0), NewMessage("assistant", "answer", timestamp=4.0)]).outcomes]
    m.set_reaction(sid, ids[2], "👀", author="user")
    assert [u.emoji for u in m.take_unseen_reactions(sid)] == ["👀"]
    m.set_reaction(sid, ids[3], "👍", author="user")
    held = [NewMessage.from_live(x.as_openai_message()) for x in m.read_conversation(
        sid, ConversationRequest(include_row_ids=True))]
    if write == "compact":
        m.compact(sid, [NewMessage("assistant", "[summary]", compressed_summary=True), *held[2:]], carried_tail_count=2,
                  watermark=m.active_watermark(sid))
    else:
        m.replace_transcript(sid, held, ReplaceMode.DESTRUCTIVE)
    ask, answer = m.read_transcript(sid)[-2:]
    assert (ask.content, answer.content) == ("ask", "answer") and answer.id != ids[3]
    assert [(u.row_id, u.emoji) for u in m.take_unseen_reactions(sid)] == [(answer.id, "👍")]
    assert m.take_unseen_reactions(sid) == ()
    assert m.set_reaction(sid, answer.id, "👍", author="user") == ()
    assert m.set_reaction(sid, ask.id, "👀", author="user") == ()
    shown = m.read_transcript(sid, TranscriptRead(view=TranscriptView.DISPLAY))
    assert not any((row.display_metadata or {}).get("reactions") for row in shown)


def test_reaction_on_newest_message_after_compress_shows_on_display(store: Any):
    """After /compress keeps the newest messages as hidden model-only copies, a reaction addressed without a row id
    (latest_row_id -> set_reaction) lands on the displayed original and shows on the DISPLAY page."""
    sid = seed_session(store, "react-after-compress")
    m = store.messages
    ids = [o.id for o in m.append_batch(sid, [
        NewMessage("user", "old", timestamp=1.0), NewMessage("assistant", "older", timestamp=2.0),
        NewMessage("user", "ask", timestamp=3.0), NewMessage("assistant", "answer", timestamp=4.0)]).outcomes]
    held = [NewMessage.from_live(x.as_openai_message()) for x in m.read_conversation(
        sid, ConversationRequest(include_row_ids=True))]
    m.compact(sid, [NewMessage("user", "[CONTEXT COMPACTION] summary", compressed_summary=True), *held[2:]])
    row_id = m.latest_row_id(sid, role="assistant")
    assert row_id == ids[3]
    assert [r.emoji for r in m.set_reaction(sid, row_id, "👍", author="user")] == ["👍"]
    page = m.read_transcript_page(sid, TranscriptRead(view=TranscriptView.DISPLAY, limit=50, latest=True)).rows
    answer = [r for r in page if r.content == "answer"][-1]
    assert answer.id == ids[3]
    assert [r["emoji"] for r in (answer.display_metadata or {}).get("reactions", [])] == ["👍"]
    assert [(u.row_id, u.emoji) for u in m.take_unseen_reactions(sid)] == [(ids[3], "👍")]
    assert m.latest_row_id(sid, role="user") == ids[2]


def test_compression_cooldown(store: Any):
    sid = seed_session(store, "cool")
    assert store.messages.read_compression_cooldown(sid, 0.0) is None
    store.messages.record_compression_cooldown(sid, 100.0, "boom")
    store.messages.record_compression_cooldown(sid, 50.0, "later")
    assert store.messages.read_compression_cooldown(sid, 10.0) == type(store.messages.read_compression_cooldown(
        sid, 10.0))(until=100.0, error="later")
    assert store.messages.read_compression_cooldown(sid, 100.0) is None
    snap = store.messages.read_compression_cooldown_snapshot(sid)
    store.messages.clear_compression_cooldown(sid)
    assert store.messages.read_compression_cooldown_snapshot(sid) == CooldownSnapshot(present=True)
    store.messages.restore_compression_cooldown(sid, snap)
    assert store.messages.read_compression_cooldown_snapshot(sid) == snap
    with pytest.raises(CooldownRestoreRefused):
        store.messages.restore_compression_cooldown(sid, CooldownSnapshot(present=False))
    store.messages.restore_compression_cooldown(SessionId("gone"), snap)
    assert store.messages.read_compression_cooldown_snapshot(SessionId("gone")) == CooldownSnapshot(present=False)


def test_deliveries_are_recorded_once(store: Any):
    parent = seed_session(store, "dp")
    child = seed_session(store, "dc", parent="dp")
    delivery = DelegationDelivery("done", {"delegation_id": "d1"})
    first = store.messages.append_delegation_delivery(parent, delivery)
    # Only a compression ancestor is searched: the parent's row answers once compression ended it.
    store.holder().write(lambda conn: conn.execute(
        "UPDATE sessions SET ended_at = ?, end_reason = 'compression' WHERE id = 'dp'", (time.time(),)))
    assert store.messages.append_delegation_delivery(child, delivery) == first
    hidden = store.messages.append_delegation_delivery(child, DelegationDelivery(
        "quiet", {"delegation_id": "d2", "presentation_suppressed": True}))
    assert store.messages.read_display_message(child, hidden).display_kind == "hidden"
    note = store.messages.append_completion_note(child, "adm-1", "finished", "note", {"x": 1})
    assert store.messages.append_completion_note(child, "adm-1", "again", "note", {}) == note
    take_lease(store, "dc", "turn-holder")
    with pytest.raises(TurnLeaseLost):
        store.messages.append_completion_note(child, "adm-2", "blocked", "note", {})


def test_clear_transcript_keeps_the_prefix_and_queues_the_purge(store: Any):
    sid = seed_session(store, "clr")
    store.holder().write(lambda conn: (
        conn.execute("INSERT INTO prefixes(sha256, created_at) VALUES (?, 0)", ("a" * 64,)),
        conn.execute("INSERT INTO messages(session_id, seq, kind, created_at, prefix_sha256, prefix_cause) "
                     "VALUES ('clr', 1, 'prefix', 0, ?, 'prompt')", ("a" * 64,))))
    ids = [o.id for o in store.messages.append_batch(sid, exchange("a")).outcomes]
    store.messages.clear_transcript(sid)
    assert store.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.ALL)) == ()
    assert raw(store, "SELECT kind FROM messages WHERE session_id = 'clr'") == [("prefix",)]
    assert sorted(r[0] for r in raw(store, "SELECT docid FROM pj.search_purge")) == sorted(ids)
    store.messages.clear_transcript(SessionId("missing"))


# ------------------------------------------------------------------ probes and counts

def test_probes(store: Any):
    sid = seed_session(store, "pr")
    ids = [o.id for o in store.messages.append_batch(sid, [
        NewMessage("user", "  "), NewMessage("user", "real", platform_message_id="pm-1"),
        NewMessage("assistant", "said"), NewMessage("tool", "see https://x/pull/7", tool_call_id="t", tool_name="gh"),
    ]).outcomes]
    assert store.messages.has_platform_message_id(sid, "pm-1") and not store.messages.has_platform_message_id(sid, "x")
    assert store.messages.latest_row_id(sid) == ids[1]
    assert store.messages.latest_row_id(sid, require_text=False) == ids[1]
    assert store.messages.latest_row_id(sid, offset=1, require_text=False) == ids[0]
    assert store.messages.latest_row_id(sid, offset=1) is None
    assert store.messages.latest_row_id(sid, role="assistant") == ids[2]
    assert store.messages.latest_row_id(sid, role="system") is None
    assert store.messages.latest_conversation_role(sid) == "tool"
    assert store.messages.latest_dialogue_message(sid) == "said"
    assert [h.content for h in store.messages.find_pr_url_hits([sid])] == ["see https://x/pull/7"]
    assert store.messages.count_all() == 4 and store.messages.has_any_message()
    assert store.messages.assert_resume_safe(sid, max_messages=10) == 4
    with pytest.raises(ValueError):
        store.messages.assert_resume_safe(sid, max_messages=3)
    assert store.messages.latest_conversation_boundary(ConversationPeer("k", "")) is None
    window = store.messages.read_around(sid, ids[2], window=1)
    assert [r.id for r in window.window] == ids[1:4] and (window.before, window.after) == (1, 1)


def test_read_conversation_and_resume(store: Any):
    parent = seed_session(store, "rc-p")
    child = seed_session(store, "rc-c", parent="rc-p")
    store.messages.append_batch(parent, exchange("p"))
    store.messages.append_batch(child, exchange("c"))
    model = store.messages.read_conversation(child, ConversationRequest(repair_alternation=True))
    assert [m.role for m in model] == ["user", "assistant", "tool", "assistant"]
    assert model[2].tool_call_uid and all(m.db_persisted and m.db_row_snapshot for m in model)
    lineage = store.messages.read_conversation(child, ConversationRequest(include_lineage=True,
                                                                          include_row_ids=True))
    assert len(lineage) == 8 and all(m.row_id for m in lineage)
    resume = store.messages.read_resume_conversations(child)
    assert len(resume.model) == 4 and len(resume.display) == 8
    revision = store.messages.conversation_revision(child, include_lineage=True)
    assert revision.lineage_ids == ("rc-p", "rc-c") and revision.active_count == 8


def test_read_snapshot_pins_one_transaction(store: Any):
    sid = seed_session(store, "snap")
    store.messages.append(sid, NewMessage("user", "one"))
    with store.messages.read_snapshot() as check:
        before = store.messages.display_count(sid)
        other = store.messages._store.holder()
        other.write(lambda conn: None)
        store.messages.append(sid, NewMessage("user", "two"))
        assert store.messages.display_count(sid) == before
        assert check.pinned and check()
    assert store.messages.display_count(sid) == before + 1


# ------------------------------------------------------------------ statement budgets (G1)

def test_latest_display_page_with_previews_is_one_statement(store: Any):
    sid = seed_session(store, "g1-page")
    for k in range(10):
        store.messages.append_batch(sid, exchange(str(k)))
    request = TranscriptRead(view=TranscriptView.DISPLAY, limit=20, latest=True, tool_preview_chars=120)
    store.messages.read_transcript_page(sid, request)
    with measuring(store) as window:
        page = store.messages.read_transcript_page(sid, request)
    assert len(page.rows) == 20 and page.has_more
    assert_within(window, 1, "latest DISPLAY page with tool previews")
    assert not any(sql.lstrip().upper().startswith("BEGIN") for sql in window.traced)   # no explicit transaction
    with measuring(store) as window:
        store.messages.read_transcript_page(sid, TranscriptRead(view=TranscriptView.DISPLAY, limit=20, latest=True,
                                                                before_cursor=page.next_cursor,
                                                                tool_preview_chars=120))
    assert_within(window, 1, "the next page back")


def test_a_spilled_whole_card_costs_one_payload_read(store: Any):
    sid = seed_session(store, "g1-card")
    store.messages.append_batch(sid, [NewMessage("tool", "d" * (70 * 1024), tool_call_id="p", tool_name="patch")])
    request = TranscriptRead(view=TranscriptView.DISPLAY, limit=20, latest=True, tool_preview_chars=120)
    with measuring(store) as window:
        (row,) = store.messages.read_transcript_page(sid, request).rows
    assert len(row.content) == 70 * 1024
    assert_within(window, 2, "a page with a spilled whole-card body")


APPEND_BUDGETS = {"user": 6, "assistant": 6, "tool": 7, "final": 6, "large": 7}


@pytest.mark.parametrize("leased", [False, True])
def test_one_row_appends_stay_within_budget(store: Any, leased: bool):
    sid = seed_session(store, "g1-append")
    store.messages.append_batch(sid, exchange("warm"))
    holder = None
    if leased:
        take_lease(store, "g1-append", "h1")
        holder = "h1"
    user, assistant, tool, final = exchange("budget")
    for what, row in (("user", user), ("assistant", assistant), ("tool", tool), ("final", final),
                      ("large", NewMessage("user", "x" * (70 * 1024)))):
        with measuring(store) as window:
            assert store.messages.append_batch(sid, [row], turn_lease_holder=holder).inserted == 1
        assert_within(window, APPEND_BUDGETS[what], f"1-row {what} append")
        assert_no_projection_writes(window, f"1-row {what} append")
    rows = store.messages.read_transcript(sid)
    assert rows[-3].tool_call_uid == json.loads(rows[-4].tool_call_uids)["call-budget"]


def test_a_batch_is_constant_in_its_rows(store: Any):
    sid = seed_session(store, "g1-batch")
    windows = []
    for n in (1, 10):
        rows = [m for k in range(n) for m in exchange(f"{n}-{k}")]
        with measuring(store) as window:
            store.messages.append_batch(sid, rows)
        windows.append(window.count)
    assert windows[0] == windows[1]


# ------------------------------------------------------------------ usage

def delta(k: int, *, model: str = "m1", provider: str = "prov", task: str = "", clock: str | None = None) -> Any:
    from persistence.conversation.usage import BillingRoute, TokenCounts, UsageDelta
    return UsageDelta(tokens=TokenCounts(input_tokens=100 + k, output_tokens=10, cache_read_tokens=5),
                      api_call_count=1, estimated_cost_usd=0.5, route=BillingRoute(model, provider, "https://u"),
                      task=task, prompt_cache_clock=clock)


def test_a_queued_delta_rides_the_next_append(store: Any):
    sid = seed_session(store, "u-ride")
    store.messages.append_batch(sid, exchange("warm"))
    store.usage.queue_usage(sid, delta(0))
    store.usage.flush_usage()
    _user, assistant, _tool, _final = exchange("x")
    with measuring(store) as window:
        store.usage.queue_usage(sid, delta(1))
        store.messages.append_batch(sid, [assistant])
    assert_within(window, 6, "assistant append with a queued usage delta")
    assert_no_projection_writes(window, "assistant append with a queued usage delta")
    assert raw(store, "SELECT input_tokens FROM usage WHERE session_id = 'u-ride' ORDER BY id") == [(100,), (101,)]


def test_routes_flush_and_aux(store: Any):
    sid = seed_session(store, "u-route")
    assert store.usage.recent_route(sid) is None
    store.usage.queue_usage(sid, delta(1, model="m1"))
    store.usage.queue_usage(sid, delta(2, model="m2"))
    store.usage.queue_usage(sid, delta(3, model="m2", task="voice_chat"))
    route = store.usage.recent_route(sid)                       # drains first
    assert route.route.model == "m2" and route.route.billing_provider == "prov" and route.api_call_count == 1
    assert store.usage.flush_usage()
    store.usage.set_billing_route(sid, provider="other", base_url="https://o", billing_mode="m")
    assert raw(store, "SELECT billing_provider, billing_mode FROM usage WHERE entry = 'route'") == [("other", "m")]
    store.usage.record_auxiliary_usage(sid, "vision", model="v", api_call_count=2)
    store.usage.record_auxiliary_usage(SessionId("placeholder"), "title")
    assert raw(store, "SELECT created_via FROM sessions WHERE id = 'placeholder'") == [("unknown",)]
    store.holder().write(lambda conn: conn.execute(
        "INSERT INTO receipts(key, kind, created_at) VALUES ('retired_session:gone', 'retired_session', 0)"))
    store.usage.record_auxiliary_usage(SessionId("gone"), "title")
    assert raw(store, "SELECT 1 FROM sessions WHERE id = 'gone'") == []
    by_task = store.usage.auxiliary_usage_by_task(sid)
    assert set(by_task) == {"vision", "voice_chat"} and by_task["vision"].api_call_count == 2
    store.usage.record_auxiliary_usage(sid, "")                 # no-op


def test_aux_chain_stops_at_the_branch(store: Any):
    root = seed_session(store, "u-root")
    branch = seed_session(store, "u-branch", parent="u-root", link_kind="branch")
    child = seed_session(store, "u-child", parent="u-branch")
    for sid in (root, branch, child):
        store.usage.record_auxiliary_usage(sid, "t")
    assert store.usage.auxiliary_usage_by_task(child)["t"].api_call_count == 2


def test_usage_totals_filters(store: Any):
    root = seed_session(store, "t-root")
    child = seed_session(store, "t-child", parent="t-root", link_kind="delegation")
    empty = seed_session(store, "t-empty")
    store.messages.append(root, NewMessage("user", "x"))
    store.messages.append(child, NewMessage("user", "x"))
    for sid in (root, child, empty):
        store.usage.queue_usage(sid, delta(0))
    store.usage.flush_usage()
    totals = store.usage.usage_totals()
    assert totals.tokens == 110 and totals.cost_usd == 0.5
    from persistence.conversation.usage import UsageTotalsQuery
    assert store.usage.usage_totals(UsageTotalsQuery(min_message_count=0)).tokens == 220
    store.holder().write(lambda conn: conn.execute(
        "INSERT INTO session_views(principal_id, session_id, archived, updated_at) VALUES (?, 't-root', 'user', 0)",
        (PRINCIPAL,)))
    assert store.usage.usage_totals().tokens == 0
    assert store.usage.usage_totals(UsageTotalsQuery(include_archived=True)).tokens == 110


def test_prompt_cache_clock_and_generation(store: Any):
    assert store.usage.prompt_cache_clock(SessionId("none")) is None
    sid = seed_session(store, "clock")
    ids = [o.id for o in store.messages.append_batch(sid, exchange("a")).outcomes]
    record = store.usage.prompt_cache_clock(sid)
    assert record.clock is None and record.last_assistant_at is None and record.generation == 0
    store.usage.queue_usage(sid, delta(1, clock='{"t": 1}'))
    record = store.usage.prompt_cache_clock(sid)
    assert record.clock == '{"t": 1}' and record.last_assistant_at is not None
    cover(store, "clock", ids[0], "prune")
    cover(store, "clock", ids[1], "rewind")
    assert store.usage.prompt_cache_generation(sid) == 1


def test_usage_analytics(store: Any):
    a = seed_session(store, "an-a", created_at=1000.0)
    b = seed_session(store, "an-b", created_at=2000.0)
    seed_session(store, "an-old", created_at=10.0)
    store.holder().write(lambda conn: conn.executemany(
        "INSERT INTO session_origins(session_id, source, created_source, updated_at) VALUES (?, ?, ?, 0)",
        [("an-a", "telegram", None), ("an-b", "local", "telegram")]))
    store.messages.append_batch(a, exchange("a") + [NewMessage("assistant", "", tool_calls=(call("s", "skill_view"),))])
    store.messages.append_batch(b, exchange("b"))
    store.usage.queue_usage(a, delta(0, model="m1"))
    store.usage.queue_usage(b, delta(0, model="m2"))
    store.usage.flush_usage()
    store.usage.record_auxiliary_usage(a, "vision", model="v")
    analytics = store.usage_analytics
    assert sum(r["sessions"] for r in analytics.daily_usage(started_after=500.0)) == 2
    assert {r["model"] for r in analytics.session_usage_by_model(started_after=500.0)} == {"m1", "m2"}
    totals = analytics.session_usage_totals(started_after=500.0)
    assert totals["total_sessions"] == 2 and totals["total_input"] == 200
    routes = analytics.session_usage_by_route(started_after=500.0)
    assert {r["model"] for r in routes} == {"m1", "m2"} and all(r["tool_calls"] >= 1 for r in routes)
    assert analytics.session_tool_calls_by_route(started_after=500.0)
    calls = analytics.call_usage_by_route(started_after=500.0)
    assert {(r["model"], r["sessions"]) for r in calls} == {("m1", 1), ("m2", 1)}
    assert [r["task"] for r in analytics.auxiliary_usage_by_model_task(started_after=500.0)] == ["vision"]
    sessions = analytics.insight_sessions(started_since=1000.0)
    assert [s["id"] for s in sessions] == ["an-b", "an-a"] and sessions[1]["message_count"] == 5
    assert [s["id"] for s in analytics.insight_sessions(started_since=0.0, source="telegram")] == ["an-b", "an-a"]
    counts = analytics.insight_tool_result_counts(started_since=0.0)
    assert {(r["session_id"], r["tool_name"], r["count"]) for r in counts} == {("an-a", "terminal", 1),
                                                                               ("an-b", "terminal", 1)}
    assert len(analytics.insight_tool_call_payloads(started_since=0.0)) == 3
    assert len(analytics.insight_skill_call_payloads(started_since=0.0)) == 1
    stats = analytics.insight_message_stats(started_since=0.0)
    assert (stats["total_messages"], stats["user_messages"], stats["tool_messages"]) == (9, 2, 2)
    assert analytics.insight_message_stats(started_since=99999.0)["user_messages"] is None
    usage = analytics.insight_model_usage(started_since=0.0, source="telegram")
    assert {(r["session_id"], r["model"]) for r in usage} == {("an-a", "m1"), ("an-a", "v"), ("an-b", "m2")}


# ------------------------------------------------------------------ rewinds, replace, compact, prune

def test_rewind_user_turn(store: Any):
    from persistence import RewindRefused
    from persistence.conversation.messages import RewindTargetUnavailable
    sid = seed_session(store, "rw")
    store.messages.append_batch(sid, exchange("a") + exchange("b"))
    plan = store.messages.plan_user_turn_rewind(sid, -1)
    assert plan.user_ordinal == 1 and len(plan.durable_user) == 2
    with pytest.raises(RewindRefused) as refused:
        store.messages.plan_user_turn_rewind(sid, -1, warm_history=[{"role": "user", "content": "only one"}])
    assert refused.value.reason == "history_changed"
    with pytest.raises(RewindTargetUnavailable):
        store.messages.plan_user_turn_rewind(sid, 5)
    take_lease(store, "rw", "turn-holder")
    with pytest.raises(TurnLeaseLost):
        store.messages.rewind_user_turn(sid, -1)
    take_lease(store, "rw", "turn-holder", expires_in=-1)
    out = store.messages.rewind_user_turn(sid, -1)
    assert out.rewound_count == 4 and out.turns_undone == 1 and out.live_text == "question b"
    assert [m["content"] for m in out.prefix] == ["question a", "checking a", "total 0\n" * 40, "answer a"]
    assert len(store.messages.active_message_ids(sid)) == 4
    assert store.messages.display_count(sid) == 4


def test_retain_refused_turn_for_display(store: Any):
    sid = seed_session(store, "ref")
    ids = [o.id for o in store.messages.append_batch(sid, exchange("a") + [NewMessage("user", "bad ask"),
                                                                          NewMessage("assistant", "partial")]).outcomes]
    assert store.messages.retain_refused_turn_for_display(sid, notice="refused")
    assert store.messages.active_message_ids(sid) == tuple(ids[:4])
    shown = store.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.DISPLAY))
    refused = shown[-1]
    assert refused.id == ids[4] and refused.visibility is RowVisibility.COMPACTION_ARCHIVED
    assert refused.display_kind == "content_refused" and refused.display_metadata["content_refused"] == {
        "notice": "refused"}
    assert not store.messages.retain_refused_turn_for_display(seed_session(store, "ref-empty"), notice="x")


def test_replace_transcript_modes(store: Any):
    from persistence.conversation.messages import ReplaceMode
    sid = seed_session(store, "rep-modes")
    ids = [o.id for o in store.messages.append_batch(sid, exchange("a")).outcomes]
    result = store.messages.replace_transcript(sid, [NewMessage("user", "question a"), NewMessage("user", "new")],
                                               ReplaceMode.ARCHIVE_DROPPED)
    assert result.rows[0].id == ids[0] and result.rows[0].db_row_snapshot is None and result.rows[1].db_row_snapshot
    all_rows = store.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.ALL))
    assert [r.visibility for r in all_rows] == [RowVisibility.ACTIVE] + [RowVisibility.REWOUND] * 3 + [
        RowVisibility.ACTIVE]
    store.messages.replace_transcript(sid, [NewMessage("user", "kept")], ReplaceMode.PRESERVE_EXISTING_ARCHIVE)
    assert [r.content for r in store.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.ALL))][-1] == "kept"
    assert len(store.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.ALL))) == 4
    store.messages.replace_transcript(sid, [NewMessage("user", "fresh")], ReplaceMode.DESTRUCTIVE)
    assert [r.content for r in store.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.ALL))] == ["fresh"]


def test_compact_covers_up_to_the_watermark_and_clones_the_rest(store: Any):
    from persistence import CompressionInProgress, HeldRowRewritten
    from persistence.conversation.messages import HeldMessage
    sid = seed_session(store, "cmp")
    ids = [o.id for o in store.messages.append_batch(sid, exchange("a") + exchange("b")).outcomes]
    mark = store.messages.active_watermark(sid)
    late = store.messages.append(sid, NewMessage("user", "arrived during compaction"))
    with pytest.raises(HeldRowRewritten):
        store.messages.compact(sid, [NewMessage("user", "summary", compressed_summary=True)], watermark=mark,
                               held_for_cas=(HeldMessage("user", "not what it holds", row_id=ids[0], persisted=True),))
    with pytest.raises(CompressionInProgress):
        store.messages.compact(sid, [NewMessage("user", "summary")], watermark=mark, lock_holder="me")
    result = store.messages.compact(
        sid, [NewMessage("user", "summary", compressed_summary=True), NewMessage("assistant", "answer b",
                                                                                  repair_target=ids[7])],
        watermark=mark, carried_tail_count=1, model_config_patch={"compressed": True})
    active = store.messages.read_transcript(sid)
    assert [r.content for r in active] == ["summary", "answer b", "arrived during compaction"]
    assert active[0].id == result.rows[0].id and result.active_count == 3
    assert active[2].id != late and active[2].message_uid == store.messages.read_transcript(
        sid, TranscriptRead(view=TranscriptView.ALL))[8].message_uid
    display = store.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.DISPLAY))
    assert [r.id for r in display][:7] == ids[:7] and all(r.visibility is RowVisibility.COMPACTION_ARCHIVED
                                                          for r in display[:7])
    assert raw(store, "SELECT prefix_cause FROM messages WHERE session_id = 'cmp' AND kind = 'prefix'") == [
        ("compaction",)]


def test_rewrite_pruned_rows(store: Any):
    from persistence import PruneRowStale, PruneRowUnresolved
    from persistence.conversation.messages import HeldMessage, PrunedRowChange
    sid = seed_session(store, "prn")
    ids = [o.id for o in store.messages.append_batch(sid, exchange("a")).outcomes]
    body = "total 0\n" * 40
    before = NewMessage("tool", body, tool_call_id="call-a", tool_name="terminal")
    after = NewMessage("tool", "[pruned]", tool_call_id="call-a", tool_name="terminal")
    held = HeldMessage("tool", body, tool_call_id="call-a", row_id=ids[2], persisted=True)
    result = store.messages.rewrite_pruned_rows(sid, [PrunedRowChange(held, after, before)],
                                                model_config_patch={"pruned": 1})
    assert result.rewritten == 1 and result.snapshots[0]
    assert store.messages.read_transcript(sid)[2].content == "[pruned]"
    with pytest.raises(PruneRowStale):
        store.messages.rewrite_pruned_rows(sid, [PrunedRowChange(held, after, before)])
    with pytest.raises(PruneRowUnresolved):
        store.messages.rewrite_pruned_rows(sid, [PrunedRowChange(HeldMessage("tool", body, row_id=MessageId(999)),
                                                                 after, before)])
    assert store.messages.rewritten_held_row_ids(sid, [held]) == (ids[2],)
    unchanged = store.messages.rewrite_pruned_rows(sid, [PrunedRowChange(
        HeldMessage("tool", "[pruned]", tool_call_id="call-a", row_id=ids[2]), after, after)])
    assert unchanged.rewritten == 0 and unchanged.snapshots == (None,)


def test_purge_stale_tool_call_markers(store: Any):
    sid = seed_session(store, "mark")
    mid = store.messages.append(sid, NewMessage("assistant", " [memory] ", tool_calls=(call("m"),)))
    store.messages.append(sid, NewMessage("assistant", "[memory]"))
    report = store.messages.purge_stale_tool_call_markers(dry_run=True)
    assert report.row_ids == (mid,) and report.dry_run
    assert store.messages.read_transcript(sid)[0].content == " [memory] "
    report = store.messages.purge_stale_tool_call_markers(backup=False)
    assert report.rows_affected == 1 and store.messages.read_transcript(sid)[0].content == ""


def test_display_index_reads(store: Any):
    parent = seed_session(store, "di-p")
    child = seed_session(store, "di-c", parent="di-p")
    pids = [o.id for o in store.messages.append_batch(parent, exchange("p")).outcomes]
    cids = [o.id for o in store.messages.append_batch(child, exchange("c") + [
        NewMessage("user", "summary of earlier", compressed_summary=True)]).outcomes]
    generations = store.messages.display_generations(child, [parent, child])
    assert [p.durable_id for p in generations] == pids + cids
    page = store.messages.transcript_segment_page(child, latest=True, after=None, count=2)
    assert [p.durable_id for p in page.messages] == cids[3:5] and page.full
    rest = store.messages.transcript_segment_page(child, latest=True, after=page.edge, count=10)
    assert [p.durable_id for p in rest.messages] == cids[:3] and not rest.full
    handoffs = store.messages.transcript_handoff_rows([cids[4], cids[0]], [child])
    assert list(handoffs) == [cids[4]]
    calls = store.messages.transcript_tool_calls_before([parent, child], cids[4])
    assert [json.loads(c)[0]["id"] for c, _u in calls] == ["call-c", "call-p"]
    live, inactive, _revision = store.messages.transcript_cursor_state(child, cids[2], [parent, child])
    assert (live, inactive) == (4 + 3, 0)
    assert store.messages.display_index_complete(child) and store.messages.ensure_display_index(child)


def test_anchored_view_and_window_counts(store: Any):
    sid = seed_session(store, "anc")
    ids = [o.id for k in range(4) for o in store.messages.append_batch(sid, exchange(str(k))).outcomes]
    view = store.messages.read_anchored_view(sid, ids[8], window=2, bookend=2)
    assert [r.id for r in view.window] == [ids[7], ids[8], ids[9]]          # the tool row at ids[6] is dropped
    assert (view.before, view.after) == (2, 2)
    assert [r.id for r in view.bookend_start] == [ids[0], ids[1]]
    assert [r.id for r in view.bookend_end] == [ids[13], ids[15]]
    assert store.messages.read_around(sid, MessageId(10 ** 9)).window == ()


def test_latest_todo_result_walks_back_to_a_paired_valid_result(store: Any):
    parent = seed_session(store, "todo-p")
    child = seed_session(store, "todo-c", parent="todo-p")
    plan = json.dumps({"todos": [{"id": 1}], "revision": 2})

    def todo(tag: str, body: str) -> list[NewMessage]:
        return [NewMessage("assistant", "", tool_calls=(call(tag, "todo"),)),
                NewMessage("tool", body, tool_call_id=tag, tool_name="todo")]
    store.messages.append_batch(parent, [NewMessage("user", "plan")] + todo("t1", plan))
    ids = [o.id for o in store.messages.append_batch(child, todo("t2", "not json") + todo("t3", plan)).outcomes]
    assert store.messages.latest_todo_result(child, max_chars=1000) == plan
    cover(store, "todo-c", ids[3], "rewind")
    assert store.messages.latest_todo_result(child, max_chars=1000) == plan     # the parent's copy
    assert store.messages.latest_todo_result(child, max_chars=5) is None


def test_superseded_and_active_clone(store: Any):
    sid = seed_session(store, "sup")
    first = store.messages.append(sid, NewMessage("tool", "full", tool_call_id="c", tool_name="t", message_uid="u1"))
    clone = store.messages.append(sid, NewMessage("tool", "stub", tool_call_id="c", tool_name="t", message_uid="u1"))
    cover(store, "sup", first, "rewind")
    assert store.messages.message_storage_state(first).superseded
    assert not store.messages.message_storage_state(clone).superseded
    assert store.messages.resolve_active_row_id(sid, first) == clone
    assert store.messages.resolve_active_row_id(sid, clone) == clone
    assert store.messages.message_storage_state(MessageId(10 ** 9)) is None


# ------------------------------------------------------------------ review regressions: large bodies, edits, owners

BIG = 70 * 1024


def test_editing_a_user_row_keeps_spilled_metadata_and_spills_the_new_body(store: Any):
    sid = seed_session(store, "ed-big")
    meta = {"gateway_input_owner": "o", "blob": "m" * BIG}
    mid = store.messages.append(sid, NewMessage("user", "ask", display_metadata=meta))
    assert store.messages.set_user_message_content(sid, mid, "n" * BIG, display_metadata={"added": 1})
    (row,) = store.messages.read_transcript(sid)
    assert row.content == "n" * BIG and row.display_metadata == {**meta, "added": 1}
    (sha,) = raw(store, "SELECT p.blob_sha256 FROM parts p JOIN messages e ON e.id = p.message_id "
                        "WHERE e.session_id = 'ed-big' AND e.kind = 'edit' AND p.ordinal = 4")[0]
    assert sha is not None


def test_a_stale_repair_adopts_the_whole_stored_row(store: Any):
    sid = seed_session(store, "rep-big")
    (out,) = store.messages.append_batch(sid, [NewMessage("assistant", "a" * BIG)]).outcomes
    stale = NewMessage("assistant", "other", message_uid=out.message_uid, db_row_snapshot="0" * 32)
    (adopted,) = store.messages.append_batch(sid, [stale]).outcomes
    assert adopted.disposition is RowDisposition.ADOPTED and adopted.canonical_row["content"] == "a" * BIG


def test_rewinding_a_spilled_user_turn(store: Any):
    sid = seed_session(store, "rw-big")
    store.messages.append_batch(sid, [NewMessage("user", "u" * BIG), NewMessage("assistant", "ok")])
    out = store.messages.rewind_user_turn(sid, -1)
    assert out.rewound_count == 2 and store.messages.active_message_ids(sid) == ()


def test_previews_longer_than_the_inline_prefix_read_the_spilled_body(store: Any):
    sid = seed_session(store, "pv-big")
    store.messages.append_batch(sid, [NewMessage("tool", "t" * BIG, tool_call_id="c", tool_name="terminal")])
    (row,) = store.messages.read_transcript_page(
        sid, TranscriptRead(view=TranscriptView.DISPLAY, limit=5, latest=True, tool_preview_chars=12000)).rows
    assert row.content == "t" * 12000 and row.content_truncated and row.content_chars == BIG


def test_an_owner_an_edit_adds_is_found(store: Any):
    sid = seed_session(store, "own-edit")
    mid = store.messages.append(sid, NewMessage("user", "hi", display_metadata={"k": 1}))
    assert store.messages.gateway_input_owner_row(sid, "edited") is None
    assert store.messages.set_user_message_content(sid, mid, "hi", display_metadata={"gateway_input_owner": "edited"})
    assert store.messages.gateway_input_owner_row(sid, "edited") == mid
    assert store.messages.has_gateway_input_owner(sid, "edited")
    assert store.messages.set_user_message_content(sid, mid, "hi", display_metadata={"gateway_input_owner": None})
    assert store.messages.gateway_input_owner_row(sid, "edited") is None


def test_a_spilled_owner_metadata_is_found(store: Any):
    sid = seed_session(store, "own-big")
    mid = store.messages.append(sid, NewMessage("user", "hi", display_metadata={"gateway_input_owner": "o",
                                                                                "pad": "p" * BIG}))
    assert store.messages.gateway_input_owner_row(sid, "o") == mid


# ------------------------------------------------------------------ review regressions: transcript rewrites

def test_compacting_to_an_empty_replacement_archives_the_live_rows(store: Any):
    sid = seed_session(store, "cmp-empty")
    store.messages.append_batch(sid, [NewMessage("user", "a"), NewMessage("assistant", "b")])
    store.messages.compact(sid, [])
    assert store.messages.read_transcript(sid) == ()
    shown = store.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.DISPLAY))
    assert [r.visibility for r in shown] == [RowVisibility.COMPACTION_ARCHIVED] * 2


def test_a_prune_rewrite_keeps_the_old_body_as_an_archived_twin(store: Any):
    from persistence.conversation.messages import HeldMessage, PrunedRowChange
    sid = seed_session(store, "prn-twin")
    ids = [o.id for o in store.messages.append_batch(sid, exchange("a")).outcomes]
    body = "total 0\n" * 40
    before = NewMessage("tool", body, tool_call_id="call-a", tool_name="terminal")
    after = NewMessage("tool", "[pruned]", tool_call_id="call-a", tool_name="terminal")
    store.messages.rewrite_pruned_rows(sid, [PrunedRowChange(HeldMessage("tool", body, tool_call_id="call-a",
                                                                         row_id=ids[2]), after, before)])
    every = store.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.ALL))
    tools = sorted((r.visibility.value, r.content) for r in every if r.role == "tool")
    assert tools == sorted([(RowVisibility.ACTIVE.value, "[pruned]"), (RowVisibility.COMPACTION_ARCHIVED.value, body)])
    assert next(r for r in every if r.content == "[pruned]").id == ids[2]
    assert len({r.id for r in every}) == len(every)
    shown = store.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.DISPLAY))
    assert [r.content for r in shown if r.role == "tool"] == ["[pruned]"]
    assert [r.id for r in store.messages.read_transcript(sid)] == ids


def test_the_marker_purge_snapshots_the_store_first(store: Any):
    sid = seed_session(store, "mark-bk")
    store.messages.append(sid, NewMessage("assistant", "[terminal]", tool_calls=(call("m"),)))
    report = store.messages.purge_stale_tool_call_markers()
    assert report.rows_affected == 1 and report.backup_path is not None
    assert Path(report.backup_path).exists() and Path(report.backup_path).stat().st_size > 0
    assert store.messages.purge_stale_tool_call_markers().backup_path is None


# ------------------------------------------------------------------ review regressions: cursors and bounded pages

def test_a_cursor_crossing_an_in_place_compaction_keeps_its_boundary(store: Any):
    sid = seed_session(store, "cur-cmp")
    store.messages.append_batch(sid, [NewMessage("user" if i % 2 == 0 else "assistant", f"turn-{i}",
                                                 timestamp=1000.0 + i) for i in range(12)])
    for lineage in (True, False):
        p1 = store.messages.read_transcript_page(sid, TranscriptRead(view=TranscriptView.DISPLAY, limit=4,
                                                                     latest=True, include_lineage=lineage))
        assert [r.content for r in p1.rows] == ["turn-8", "turn-9", "turn-10", "turn-11"]
        if lineage:
            tail = store.messages.read_transcript(sid)[-4:]
            store.messages.compact(sid, [NewMessage("user", "summary", compressed_summary=True, timestamp=2000.0),
                                         *[NewMessage(r.role, r.content, timestamp=r.timestamp,
                                                      message_uid=r.message_uid) for r in tail]],
                                   carried_tail_count=4)
            cursor = p1.next_cursor
        p2 = store.messages.read_transcript_page(sid, TranscriptRead(view=TranscriptView.DISPLAY, limit=4,
                                                                     latest=True, include_lineage=lineage,
                                                                     before_cursor=cursor))
        assert [r.content for r in p2.rows] == ["turn-5", "turn-6", "turn-7", "summary"]


@pytest.fixture
def hydrated(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[int]]:
    """The number of rows each page read assembles while the test runs (whole-session hydration shows here)."""
    from persistence.sqlite_v2.conversation import _messages_rows
    seen: list[int] = []
    real = _messages_rows.assemble

    def spy(session_id: str, rows: Any, **kwargs: Any) -> Any:
        out = real(session_id, rows, **kwargs)
        seen.append(len(out[0]))
        return out
    monkeypatch.setattr(_messages_rows, "assemble", spy)
    yield seen


def _chain(store: Any, n: int, per: int) -> list[SessionId]:
    sids = []
    for k in range(n):
        sid = seed_session(store, f"ln-{k}", parent=f"ln-{k - 1}" if k else None)
        store.messages.append_batch(sid, [NewMessage("user" if i % 2 == 0 else "assistant", f"{k}-{i}")
                                          for i in range(per)])
        sids.append(sid)
    return sids


def test_lineage_and_prompt_pages_read_only_their_rows(store: Any, hydrated: list[int]):
    first, second = _chain(store, 2, 50)
    request = TranscriptRead(view=TranscriptView.DISPLAY, limit=1, latest=True, include_lineage=True)
    page = store.messages.read_transcript_page(second, request)
    assert [r.content for r in page.rows] == ["1-49"] and page.has_more
    assert sum(hydrated) <= 2
    with budgets.measuring(store) as window:
        store.messages.read_transcript_page(second, request)
    assert_within(window, 4, "a one-row lineage page")
    hydrated.clear()
    older = store.messages.read_transcript_page(second, TranscriptRead(
        view=TranscriptView.DISPLAY, limit=3, latest=True, include_lineage=True,
        before_cursor=store.messages.read_transcript_page(second, TranscriptRead(
            view=TranscriptView.DISPLAY, limit=50, latest=True, include_lineage=True)).next_cursor))
    assert [r.content for r in older.rows] == ["0-47", "0-48", "0-49"]
    hydrated.clear()
    oldest = store.messages.read_transcript_page(second, TranscriptRead(
        view=TranscriptView.DISPLAY, limit=2, offset=49, latest=False, include_lineage=True))
    assert [r.content for r in oldest.rows] == ["0-49", "1-0"] and oldest.has_more
    assert sum(hydrated) <= 4
    rows = store.messages.read_transcript(second, TranscriptRead(view=TranscriptView.DISPLAY, include_lineage=True))
    assert len(rows) == 100
    anchor = next(r.id for r in rows if r.content == "1-0")
    hydrated.clear()
    prompt = store.messages.read_prompt_page(second, anchor, limit=1)
    assert sum(hydrated) <= 3
    assert [m.content for m in prompt.messages] == ["1-0"]
    assert (prompt.offset, prompt.total, prompt.has_older, prompt.has_newer) == (50, 100, True, True)
    first = store.messages.read_prompt_page(second, rows[0].id, limit=2)
    assert (first.offset, first.total, first.has_older, first.has_newer) == (0, 100, False, True)
    with budgets.measuring(store) as window:
        store.messages.read_prompt_page(second, anchor, limit=1)
    assert_within(window, 4 + 2 * 2, "a one-row prompt page")       # the lineage, the anchor and page, a count per segment
    assert store.messages.read_display_message(second, MessageId(rows[0].id)).content == "0-0"
    assert store.messages.read_display_message(second, MessageId(rows[0].id), include_lineage=False) is None


def test_a_segment_page_reads_only_its_rows(store: Any, hydrated: list[int]):
    sid = seed_session(store, "seg-page")
    ids = [o.id for o in store.messages.append_batch(sid, [NewMessage("user", f"s{i}") for i in range(50)]).outcomes]
    hydrated.clear()
    page = store.messages.transcript_segment_page(sid, latest=True, after=None, count=1)
    assert sum(hydrated) <= 2
    assert [p.durable_id for p in page.messages] == [ids[-1]] and page.full
    with budgets.measuring(store) as window:
        nxt = store.messages.transcript_segment_page(sid, latest=True, after=page.edge, count=2)
    assert [p.durable_id for p in nxt.messages] == ids[-3:-1]
    assert_within(window, 3, "a two-row segment page")
    forward = store.messages.transcript_segment_page(sid, latest=False, after=None, count=2)
    assert [p.durable_id for p in forward.messages] == ids[:2]


# ------------------------------------------------------------------ review regressions: usage

def test_default_totals_and_counts_do_not_wait_for_the_next_fold(store: Any):
    """The fold runs about every five minutes, and only while a process has the store open for writing."""
    from persistence.sqlite_v2.projections import rollup

    m = store.messages
    for name in ("folded", "archived", "unfolded"):
        sid = seed_session(store, name)
        m.append_batch(sid, [NewMessage("user", "hello"), NewMessage("assistant", "hi")])
        store.usage.queue_usage(sid, delta(0))
        assert store.usage.flush_usage()
        if name == "archived":
            rollup.fold_now(store.holder())
        if name != "archived":
            m.append_batch(sid, [NewMessage("user", "where?"), NewMessage("assistant", "", tool_calls=(call("c"),)),
                                 NewMessage("tool", "/home", tool_call_id="c", tool_name="terminal")])
    m.append_batch(SessionId("folded"), [NewMessage("assistant", "home")])
    m.rewind_user_turn(SessionId("unfolded"), -1)
    store.sessions.set_archived(SessionId("archived"), True)
    assert store.sessions.count_sessions() == 2 and store.usage.usage_totals().tokens == 220
    counts = {r["id"]: (r["message_count"], r["tool_call_count"])
              for r in store.usage_analytics.insight_sessions(started_since=0.0)}
    assert counts == {"folded": (6, 1), "unfolded": (2, 0), "archived": (2, 0)}
    assert counts == {sid: (r.message_count, r.tool_call_count) for sid in counts
                      if (r := store.sessions.get(SessionId(sid)))}
    m.rewind_user_turn(SessionId("folded"), -1)                    # an undo past the fold's row
    rows = store.usage_analytics.insight_sessions(started_since=0.0)
    assert {r["id"]: r["message_count"] for r in rows}["folded"] == 2
    assert sum(r["tool_calls"] for r in store.usage_analytics.session_tool_calls_by_route(started_after=0.0)) == 0
    with budgets.measuring(store) as window:
        store.usage.usage_totals()
    assert_within(window, 1, "default usage totals")


def test_payload_streams_skip_the_folded_history(store: Any):
    sid = seed_session(store, "stream")
    old = time.time() - 3600
    store.messages.append_batch(sid, [
        NewMessage("assistant", "", tool_calls=(call("t1"),), timestamp=old),
        NewMessage("tool", "BLOCKED: needs approval", tool_call_id="t1", tool_name="terminal", timestamp=old)])
    top = raw(store, "SELECT MAX(id) FROM messages")[0][0]
    since = time.time() - 60
    assert list(store.messages.terminal_tool_call_payloads(since_ts=since)) == []
    assert len(list(store.messages.terminal_tool_call_payloads(since_ts=old - 1))) == 1
    assert len(list(store.messages.blocked_tool_result_payloads(since_ts=old - 1))) == 1
    store.holder().write(lambda conn: conn.execute(
        "INSERT INTO rollup_state(singleton, msg_through, folded_at) VALUES (1, ?, 5) "
        "ON CONFLICT(singleton) DO UPDATE SET msg_through = excluded.msg_through, folded_at = 5", (top,)),
        file="projections")
    store.holder().write(lambda conn: conn.execute(
        "INSERT INTO session_rollup(session_id, head_seq, live_count, tool_call_count, last_activity_at) "
        "VALUES ('stream', 2, 2, 1, ?)", (old,)), file="projections")
    assert list(store.messages.terminal_tool_call_payloads(since_ts=since)) == []
    assert len(list(store.messages.blocked_tool_result_payloads(since_ts=old - 1))) == 1
    fresh = store.messages.append_batch(sid, [NewMessage("assistant", "", tool_calls=(call("t2"),))])
    assert fresh.inserted == 1
    ((_sid, calls),) = store.messages.terminal_tool_call_payloads(since_ts=since)
    assert json.loads(calls)[0]["id"] == "t2"


def test_mid_turn_restatement_and_summary_carrier_show_once_in_display(store: Any):
    from persistence.conversation.messages import Watermark
    from session_rules.turns import INFLIGHT_TASK_RESTATEMENT, _INFLIGHT_TASK_REPLAY_HEADER

    sid = seed_session(store, "mid-restated")
    msgs = [
        NewMessage("user", "old q", timestamp=1.0),
        NewMessage("assistant", "old a", timestamp=2.0),
        NewMessage("user", "refactor the parser please", timestamp=10.0),
    ]
    for i in range(6):
        msgs += [
            NewMessage("assistant", f"step {i}", tool_calls=(call(f"c{i}"),), timestamp=11.0 + 2 * i),
            NewMessage("tool", f"out {i}", tool_call_id=f"c{i}", tool_name="terminal", timestamp=12.0 + 2 * i),
        ]
    store.messages.append_batch(sid, msgs)
    active = store.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.ACTIVE))
    ask = active[2]

    def carry(row: Any) -> NewMessage:
        calls = json.loads(row.tool_calls) if isinstance(row.tool_calls, str) else row.tool_calls
        return NewMessage(
            row.role, row.content, timestamp=row.timestamp, tool_calls=tuple(calls or ()), tool_name=row.tool_name,
            tool_call_id=row.tool_call_id, message_uid=row.message_uid, repair_target=MessageId(int(row.id)),
        )

    rep = [
        NewMessage("user", "[CONTEXT COMPACTION] summary of earlier work", compressed_summary=True),
        NewMessage("user", _INFLIGHT_TASK_REPLAY_HEADER + "\n" + ask.content, message_uid=ask.message_uid,
                   display_metadata={INFLIGHT_TASK_RESTATEMENT: True}),
        carry(active[-2]),
        carry(active[-1]),
    ]
    store.messages.compact(sid, rep, watermark=Watermark(MessageId(int(active[-1].id))), carried_tail_count=2)
    disp = store.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.DISPLAY))
    page = store.messages.read_transcript_page(sid, TranscriptRead(view=TranscriptView.DISPLAY, limit=50, latest=True))
    assert len(disp) == 16
    assert store.messages.display_count(sid) == 16
    assert len(page.rows) == 16
    # Merged-into-tail summary carrier reusing an existing uid also displays once.
    sid2 = seed_session(store, "carrier-uid")
    store.messages.append_batch(sid2, [NewMessage("user", "first", timestamp=1.0), NewMessage("assistant", "ok", timestamp=2.0)])
    orig = store.messages.read_transcript(sid2, TranscriptRead(view=TranscriptView.ACTIVE))[0]
    store.messages.compact(sid2, [
        NewMessage("user", "[CONTEXT COMPACTION] merged", compressed_summary=True, message_uid=orig.message_uid),
    ])
    assert store.messages.display_count(sid2) == 2
    assert len(store.messages.read_transcript(sid2, TranscriptRead(view=TranscriptView.DISPLAY))) == 2
