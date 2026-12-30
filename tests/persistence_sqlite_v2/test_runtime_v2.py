"""The sqlite-v2 runtime authority (``store.runtime``): the epoch, ``mutate``'s fences and receipts, every command
body, the picks, the viewer closes (``forget_finished_viewer_closes``), the ledger-gated ends, the retirement
reads and the delete walk, plus the G1 statement budgets of the runtime's batch verbs.

Ledger rows (turns, runs), leases, creation receipts and routes are seeded as raw rows so each case runs on this
provider alone; the cases that go through the shared delete engine or the import door end to end run once those
modules are implemented (``require_implemented``), and the delete's own wiring is proved against a recording engine.
"""

from __future__ import annotations

import json
import time
from itertools import pairwise
from typing import Any, Optional

import pytest

from persistence import (
    AuthorityRefusal, CompressionInProgress, FenceStale, ProofRejected, RowVisibility, SessionId, StaleFenceKind,
    TurnLeaseLost,
)
from persistence.authority import runtime as rt
from persistence.authority.admissions import GateRefusal
from persistence.authority.bindings import api_generation_id, local_session_id
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import (
    CANONICAL_BOT_CHAT_TITLE, END_REASON_COMPRESSION, NewSession, SessionLineageKind, TitleSource,
)
from persistence.core.canonical import canonical_json
from persistence.sqlite_v2.authority import runtime as runtime_module
from persistence.sqlite_v2.housekeeping import delete_engine
from persistence.sqlite_v2.workers._core import RETIRED_RECEIPT
from tests.persistence_sqlite_v2.conftest import require_implemented
from tests.persistence_sqlite_v2.test_stmt_budgets import (
    _traced_connections, assert_independent_of_n, assert_within, measuring, store,
)
from persistence.sqlite_v2.ddl.state import RECEIPT_TYPED, receipt_typed, receipt_typed_text
from persistence.workers.vocabulary import ANTHROPIC_REJECTED_THINKING_MODEL_CONFIG_KEY as REJECTED

# The typed receipt columns a raw-SQL seed fills from its body (P2 A2).
TYPED = ", ".join(RECEIPT_TYPED)
TYPED_SLOTS = ", ".join("?" * len(RECEIPT_TYPED))
TYPED_SET = ", ".join(f"{c} = ?" for c in RECEIPT_TYPED)

P = "principal-a"


# ── seeding ───────────────────────────────────────────────────────────────


def raw(store: Any, sql: str, params: tuple = ()) -> list[tuple]:
    """One test-side statement in its own write transaction (seeding; not repository SQL)."""
    return [tuple(r) for r in store.holder().write(lambda conn: conn.execute(sql, params).fetchall())]


def read(store: Any, sql: str, params: tuple = ()) -> list[tuple]:
    with store.holder().read() as conn:
        return [tuple(r) for r in conn.execute(sql, params).fetchall()]


def create(store: Any, sid: str, source: str = "cli", **fields: Any) -> str:
    return str(store.sessions.create(NewSession(SessionId(sid), source, **fields)))


def chain(store: Any, root: str, tip: str) -> None:
    create(store, root)
    store.sessions.end(SessionId(root), END_REASON_COMPRESSION)
    create(store, tip, parent_session_id=SessionId(root))


def begin(store: Any) -> int:
    return store.runtime.begin_epoch(instance_id="instance-test")


def turn(store: Any, sid: str, status: str, *, turn_id: Optional[str] = None, generation: Optional[int] = None,
         owner_epoch: Optional[int] = None) -> str:
    turn_id = turn_id or f"t-{sid}-{status}-{time.monotonic_ns()}"
    (ordinal,) = read(store, "SELECT COALESCE(MAX(ordinal), 0) + 1 FROM turns WHERE session_id = ?", (sid,))[0]
    started = status == "started"
    raw(store, "INSERT INTO turns(id, session_id, ordinal, principal_id, request_id, intent, status, payload_json, "
               "payload_digest, owner_epoch, generation, admitted_at, settled_at) "
               "VALUES (?, ?, ?, 'p', ?, 'queue', ?, '{}', 'd', ?, ?, ?, ?)",
        (turn_id, sid, ordinal, "req-" + turn_id, status, owner_epoch if owner_epoch is not None else (0 if started else None),
         generation if generation is not None else (0 if started else None), time.time(),
         time.time() if status == "terminal" else None))
    return turn_id


def run(store: Any, sid: str, status: str, run_id: str = "") -> str:
    run_id = run_id or f"run-{sid}-{status}"
    epoch = read(store, "SELECT MAX(epoch) FROM epochs")[0][0] or begin(store)
    raw(store, "INSERT INTO runs(id, kind, session_id, status, owner_epoch, generation, adoption_digest, created_at, "
               "updated_at, ended_at) VALUES (?, 'compute', ?, ?, ?, 0, 'd', 0, 0, ?)",
        (run_id, sid, status, epoch, 1.0 if status == "terminal" else None))
    return run_id


def lease(store: Any, sid: str, resource: str = "turn", *, holder: str = "", expires: float = 0.0) -> None:
    import os
    raw(store, "INSERT OR REPLACE INTO leases(session_id, resource, holder, acquired_at, expires_at) VALUES (?, ?, ?, ?, ?)",
        (sid, resource, holder or f"pid:{os.getpid()}", time.time(), expires or time.time() + 300))


def counters(store: Any, sid: str) -> tuple[int, int]:
    record = store.sessions.get(SessionId(sid))
    return record.runtime_revision, record.runtime_generation


def local(store: Any, request_id: str = "create-1", *, routed: bool = True, title: Optional[str] = None,
          **policy: Any) -> str:
    """A local conversation: its row (routed like a reservation when ``routed``), its creation receipt and route."""
    sid = str(local_session_id("default", P, request_id))
    route = "agent:main:local:dm:" + sid
    fields = dict(session_key=route, chat_id=sid, user_id=P, chat_type="dm") if routed else {}
    create(store, sid, "tui", **fields)
    if title:
        store.sessions.set_title(SessionId(sid), title)
    entry = {"session_key": route, "session_id": sid, "created_at": "2026-10-27T09:00:00",
             "updated_at": "2026-10-27T09:00:00", "origin": {"platform": "local", "chat_id": sid, "user_id": P}}
    receipt = {"session_id": sid, "profile_id": "default", "principal_id": P, "request_id": request_id, "route": route,
               "entry": entry, "lineage": [sid],
               "policy": {"source": "tui", "model": "m1", "config_json": '{"model": {"provider": "p1"}}', "cwd": "/w",
                          **policy}}
    raw(store, f"INSERT INTO receipts(key, kind, session_id, result_json, created_at, {TYPED}) "
               f"VALUES (?, 'create', ?, ?, 0, {TYPED_SLOTS})",
        ("create:" + sid, sid, canonical_json(receipt), *receipt_typed(receipt)))
    raw(store, "INSERT INTO routes(route_scope, session_key, entry_text, session_ref, updated_at) VALUES ('', ?, ?, ?, 0)",
        (route, canonical_json(entry), sid))
    return sid


def receipt(store: Any, sid: str) -> dict[str, Any]:
    return json.loads(read(store, "SELECT result_json FROM receipts WHERE key = ?", ("create:" + sid,))[0][0])


def mutate(store: Any, epoch: int, sid: str, command: Any, *, request_id: str = "req-1", **kwargs: Any) -> rt.MutationOutcome:
    revision, generation = counters(store, sid) if store.sessions.get(SessionId(sid)) is not None else (0, 0)
    kwargs.setdefault("expected_revision", revision)
    if command.operation in rt._GENERATION_REQUIRED:
        kwargs.setdefault("expected_generation", generation)
    kwargs.setdefault("owner", None)
    return store.runtime.mutate(epoch, principal_id=P, session_id=sid, request_id=request_id, command=command, **kwargs)


def commit(store: Any, epoch: int, sid: str, command: Any, values: dict[str, Any], *, request_id: str = "req") -> Any:
    revision, generation = counters(store, sid)
    expected = generation if command.operation in rt._GENERATION_REQUIRED else None
    snapshot = store.runtime.prepare_mutation(epoch, principal_id=P, session_id=sid, request_id=request_id,
                                              expected_revision=revision, command=command, expected_generation=expected)
    return store.runtime.mutate(epoch, principal_id=P, session_id=sid, request_id=request_id, expected_revision=revision,
                                command=command, expected_generation=expected,
                                prepared=rt.PreparedMutation(snapshot, values), owner=None)


def message_ids(store: Any, sid: str) -> list[int]:
    return [r[0] for r in read(store, "SELECT id FROM messages WHERE session_id = ? AND kind = 'message' ORDER BY seq",
                               (sid,))]


# ── epoch ─────────────────────────────────────────────────────────────────


def test_begin_epoch_appends_the_next_epoch_and_refuses_while_another_process_owns_the_profile(store):
    assert store.runtime.current_epoch() is None
    assert [begin(store), begin(store)] == [1, 2] and store.runtime.current_epoch() == 2
    for bad in ("", "x" * 1025, 7):
        with pytest.raises(AuthorityRefusal, match="^invalid_params$"):
            store.runtime.begin_epoch(instance_id=bad)
    seen = []

    def owned_elsewhere(home):
        seen.append(home)
        raise AuthorityRefusal("ownership_conflict", field="runtime_epoch")
    runtime_module.set_ownership_check(owned_elsewhere)
    try:
        with pytest.raises(AuthorityRefusal) as refused:
            begin(store)
    finally:
        runtime_module.set_ownership_check(None)
    assert (refused.value.reason, refused.value.field) == ("ownership_conflict", "runtime_epoch")
    assert seen == [store.store_path.parent] and store.runtime.current_epoch() == 2


# ── mutate: fences and receipts ───────────────────────────────────────────


def test_fence_order_replay_conflict_existence_revision_generation_and_live_guard(store):
    epoch = begin(store)
    create(store, "s")
    first = mutate(store, epoch, "s", rt.Sidebar(pinned=True))
    assert first.result == {"session_id": "s", "revision": 1, "execution_generation": 0, "operation": "sidebar",
                            "pinned": True}
    assert mutate(store, epoch, "s", rt.Sidebar(pinned=True), expected_revision=0).result == first.result
    with pytest.raises(FenceStale) as stale:
        mutate(store, epoch + 1, "s", rt.Sidebar(pinned=True), expected_revision=0)
    assert stale.value.kind is StaleFenceKind.STALE_EPOCH
    with pytest.raises(AuthorityRefusal, match="^admission_conflict$"):
        mutate(store, epoch, "s", rt.Sidebar(pinned=False), expected_revision=0)
    with pytest.raises(AuthorityRefusal, match="^not_found$"):
        store.runtime.mutate(epoch, principal_id=P, session_id="absent", request_id="r", expected_revision=0,
                             command=rt.Sidebar(pinned=True), owner=None)
    with pytest.raises(FenceStale) as revision:
        mutate(store, epoch, "s", rt.Sidebar(hidden=True), request_id="r", expected_revision=0)
    assert revision.value.kind is StaleFenceKind.REVISION_CONFLICT
    with pytest.raises(FenceStale) as generation:
        mutate(store, epoch, "s", rt.Sidebar(hidden=True), request_id="r", expected_generation=4)
    assert generation.value.kind is StaleFenceKind.STALE_GENERATION
    guard = GateRefusal("runtime_coordination_required", field="live")
    with pytest.raises(AuthorityRefusal) as refused:
        mutate(store, epoch, "s", rt.Sidebar(hidden=True), request_id="r", live_guard=guard)
    assert (refused.value.reason, refused.value.field) == ("runtime_coordination_required", "live")
    assert mutate(store, epoch, "s", rt.Sidebar(pinned=True), expected_revision=0, live_guard=guard).replayed
    # The receipt is a mutation receipt row keyed by the request identity alone.
    key, digest = rt.mutation_receipt_key(P, "s", "req-1", operation="sidebar", payload={"pinned": True},
                                          expected_revision=0)
    assert read(store, "SELECT kind, principal_id, session_id, request_id, digest FROM receipts WHERE key = ?",
                (key,)) == [("mutation", P, "s", "req-1", digest)]
    assert store.runtime.has_mutation_receipt(P, "s", "req-1") and not store.runtime.has_mutation_receipt(P, "s", "r")


def test_input_shapes_refuse_before_the_store_and_a_failed_command_stores_nothing(store):
    epoch = begin(store)
    create(store, "s")
    for kwargs in ({"principal_id": ""}, {"request_id": "x" * 1025}, {"expected_revision": -1},
                   {"expected_revision": True}, {"expected_generation": -1}):
        call = {"principal_id": P, "session_id": "s", "request_id": "r", "expected_revision": 0,
                "command": rt.Sidebar(pinned=True), "owner": None, **kwargs}
        with pytest.raises(AuthorityRefusal, match="^invalid_params$"):
            store.runtime.mutate(epoch, **call)
    with pytest.raises(AuthorityRefusal, match="^invalid_params$"):
        store.runtime.mutate(epoch, principal_id=P, session_id="s", request_id="r", expected_revision=0,
                             command=rt.Delete(), owner=None)
    store.sessions.set_title(SessionId("s"), CANONICAL_BOT_CHAT_TITLE)
    store.sessions.set_hidden(SessionId("s"), True)
    with pytest.raises(ValueError, match="canonical Bot Chat"):
        mutate(store, epoch, "s", rt.Rename("other"), request_id="r")
    assert not store.runtime.has_mutation_receipt(P, "s", "r") and counters(store, "s") == (0, 0)


# ── metadata commands ─────────────────────────────────────────────────────


def test_sidebar_flags_and_project_membership_cover_the_compression_lineage(store):
    epoch = begin(store)
    chain(store, "root", "tip")
    out = mutate(store, epoch, "tip", rt.Sidebar(archived=True, pinned=True))
    assert out.gone is not None and out.gone.reason == "archive" and set(out.gone.session_ids) == {"root", "tip"}
    for sid in ("root", "tip"):
        record = store.sessions.get(SessionId(sid))
        assert (record.archived, record.pinned, record.runtime_revision) == (True, True, 1), sid
    # A raw lineage column write: pinning does not clear hidden; unread clears the read mark.
    mutate(store, epoch, "tip", rt.Sidebar(hidden=True), request_id="r2")
    mutate(store, epoch, "tip", rt.Sidebar(pinned=True, unread=True), request_id="r3")
    assert store.sessions.get(SessionId("tip")).hidden is True
    assert read(store, "SELECT last_read_at FROM session_views WHERE session_id = 'root'") == [(0.0,)]
    assigned = mutate(store, epoch, "root", rt.Sidebar(project_membership=rt.ProjectMembership("assigned", "proj-1")),
                      request_id="r4")
    assert (assigned.result["project_id"], assigned.result["project_membership"]) == (
        "proj-1", {"state": "assigned", "project_id": "proj-1"})
    assert read(store, "SELECT session_id, project_id FROM session_views ORDER BY session_id") == [
        ("root", "proj-1"), ("tip", "proj-1")]
    mutate(store, epoch, "root", rt.Sidebar(project_membership=rt.ProjectMembership("detached")), request_id="r5")
    assert {r[0] for r in read(store, "SELECT project_id FROM session_views")} == {""}
    auto = mutate(store, epoch, "root", rt.Sidebar(project_membership=rt.ProjectMembership("auto")), request_id="r6")
    assert auto.result["project_id"] is None and {r[0] for r in read(store, "SELECT project_id FROM session_views")} == {None}
    # An archive of an archived conversation owes no event.
    assert mutate(store, epoch, "tip", rt.Archive(True), request_id="r7").gone is None


def test_rename_lands_on_the_live_tip_frees_a_ghost_and_a_clear_clears_the_lineage(store):
    epoch = begin(store)
    create(store, "ghost", "desktop")
    store.sessions.set_title(SessionId("ghost"), "Shared")
    store.sessions.end(SessionId("ghost"), "user_exit")
    create(store, "chat", "desktop")
    store.sessions.set_title(SessionId("chat"), "Old")
    store.sessions.end(SessionId("chat"), END_REASON_COMPRESSION)
    create(store, "chat-2", "desktop", parent_session_id=SessionId("chat"))
    store.sessions.set_auto_title(SessionId("chat-2"), "Auto", source=TitleSource.LLM)
    ghost_revision = counters(store, "ghost")[0]
    out = mutate(store, epoch, "chat", rt.Rename("Shared"))
    assert out.result["title"] == store.sessions.get(SessionId("chat-2")).title == "Shared"
    assert store.sessions.get(SessionId("ghost")).title is None and counters(store, "ghost")[0] == ghost_revision + 1
    assert counters(store, "chat")[0] == counters(store, "chat-2")[0] == 1
    cleared = mutate(store, epoch, "chat-2", rt.Rename(""), request_id="r2")
    assert cleared.result["title"] is None
    assert [store.sessions.get(SessionId(s)).title for s in ("chat", "chat-2")] == [None, None]


def test_archive_retires_the_canonical_bot_chat(store):
    epoch = begin(store)
    create(store, "bot")
    store.sessions.set_title(SessionId("bot"), CANONICAL_BOT_CHAT_TITLE)
    store.sessions.set_hidden(SessionId("bot"), True)
    store.sessions.end(SessionId("bot"), "ws_orphan_reap")
    out = mutate(store, epoch, "bot", rt.Archive(True))
    record = store.sessions.get(SessionId("bot"))
    assert (record.archived, record.title, record.hidden, record.end_reason) == (True, None, False, None)
    assert out.gone == rt.SessionGone(("bot",), "archive")


def test_a_history_claim_binds_unrouted_history_and_refuses_routed_or_foreign_rows(store):
    epoch = begin(store)
    claim = rt.ClaimHistory(rt.HistoryActor("default", "user-1", None, True))
    create(store, "routed", session_key="agent:main:cli:dm:c", chat_id="c")
    create(store, "gateway", "telegram")
    create(store, "bob", "desktop", user_id="bob")
    create(store, "cold")
    for sid in ("routed", "gateway", "bob"):
        with pytest.raises(ProofRejected):
            mutate(store, epoch, sid, rt.Rename("t"), request_id="claim", history=claim)
        assert store.sessions.get(SessionId(sid)).title is None
    mutate(store, epoch, "cold", rt.Rename("t"), request_id="claim", history=claim)
    assert read(store, "SELECT value FROM state_meta WHERE key = 'gateway.history_control.v1.cold'") == [
        ('["default","user-1"]',)]
    other = rt.ClaimHistory(rt.HistoryActor("default", "user-2", None, True))
    with pytest.raises(ProofRejected):
        mutate(store, epoch, "cold", rt.Rename("u"), request_id="claim-2", history=other)


# ── rewind ────────────────────────────────────────────────────────────────


def test_rewind_takes_back_from_the_user_row_and_names_why_a_row_is_gone(store):
    epoch = begin(store)
    create(store, "rw")
    first = store.messages.append(SessionId("rw"), NewMessage("user", "one"))
    store.messages.append(SessionId("rw"), NewMessage("assistant", "reply"))
    target = store.messages.append(SessionId("rw"), NewMessage("user", "[Message withheld: a pre_llm_call policy hook blocked it.]",
                                                              display_metadata={"withheld_prompt": "typed"}))
    store.messages.append(SessionId("rw"), NewMessage("assistant", "reply two"))
    out = mutate(store, epoch, "rw", rt.Rewind(int(target)))
    assert (out.result["rewound_count"], out.result["new_head_id"], out.result["replacement_message_id"]) == (
        2, int(first) + 1, None)
    assert out.result["target_message"]["content"] == "typed" and out.result["execution_generation"] == 1
    assert [r.content for r in store.messages.read_transcript(SessionId("rw"))] == ["one", "reply"]
    with pytest.raises(AuthorityRefusal) as gone:
        mutate(store, epoch, "rw", rt.Rewind(int(target)), request_id="r2")
    assert (gone.value.field, gone.value.detail) == ("target_message_id",
                                                     "target user message is no longer in session history")
    # A user row compaction archived refuses with the compacted detail.
    (seq,) = read(store, "SELECT seq FROM messages WHERE id = ?", (int(first),))[0]
    raw(store, "INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq) "
               "SELECT 'rw', MAX(seq) + 1, 'prune', 0, ?, ? FROM messages WHERE session_id = 'rw'", (seq, seq))
    with pytest.raises(AuthorityRefusal) as compacted:
        mutate(store, epoch, "rw", rt.Rewind(int(first)), request_id="r3")
    assert compacted.value.detail == rt.COMPACTED_TARGET_DETAIL


def test_rewind_through_a_rotated_conversation_names_a_summarized_row_and_not_an_undone_one(store):
    epoch = begin(store)
    sid = local(store)
    asked = store.messages.append(SessionId(sid), NewMessage("user", "one"))
    store.messages.append(SessionId(sid), NewMessage("assistant", "reply"))
    undone = store.messages.append(SessionId(sid), NewMessage("user", "two"))
    store.messages.append(SessionId(sid), NewMessage("assistant", "reply two"))
    mutate(store, epoch, sid, rt.Rewind(int(undone)), request_id="undo")
    commit(store, epoch, sid, rt.Compress(), {"in_place": False, "messages": [{"role": "user", "content": "summary"}]},
           request_id="rotate")
    with pytest.raises(AuthorityRefusal) as taken_back:
        mutate(store, epoch, sid, rt.Rewind(int(undone)), request_id="again")
    assert taken_back.value.detail == "target user message is no longer in session history"
    with pytest.raises(AuthorityRefusal) as summarized:
        mutate(store, epoch, sid, rt.Rewind(int(asked)), request_id="older")
    assert summarized.value.detail == rt.COMPACTED_TARGET_DETAIL


def test_rewind_reads_the_log_from_its_target_on_never_the_whole_transcript(store, monkeypatch):
    from persistence.sqlite_v2.authority import _runtime_commands
    from persistence.sqlite_v2.conversation import _messages_rewrites

    epoch = begin(store)
    create(store, "long")
    for n in range(20):
        store.messages.append(SessionId("long"), NewMessage("user", f"q{n}"))
        store.messages.append(SessionId("long"), NewMessage("assistant", f"a{n}"))
    last = message_ids(store, "long")[-2]
    (target_seq,) = read(store, "SELECT seq FROM messages WHERE id = ?", (last,))[0]
    reads = []
    real = _runtime_commands.load_page

    def recorded(conn, session_id, **kwargs):
        reads.append(kwargs)
        return real(conn, session_id, **kwargs)
    monkeypatch.setattr(_runtime_commands, "load_page", recorded)
    monkeypatch.setattr(_messages_rewrites, "_rows", lambda *a, **k: pytest.fail("rewind loaded the whole log"))
    out = mutate(store, epoch, "long", rt.Rewind(last))
    assert out.result["rewound_count"] == 2 and reads == [{"view": "all", "after": target_seq - 1, "in_write": True}]
    assert [r.content for r in store.messages.read_transcript(SessionId("long"))][-2:] == ["q18", "a18"]


def test_rewind_refuses_while_the_session_is_busy(store):
    epoch = begin(store)
    create(store, "busy")
    target = store.messages.append(SessionId("busy"), NewMessage("user", "one"))
    turn(store, "busy", "queued")
    with pytest.raises(AuthorityRefusal, match="^session_busy$"):
        mutate(store, epoch, "busy", rt.Rewind(int(target)))
    assert [r.content for r in store.messages.read_transcript(SessionId("busy"))] == ["one"]


# ── the delete walk and delete ────────────────────────────────────────────


def test_delete_footprint_walks_chains_local_segments_and_delegate_subtrees(store):
    footprint = store.runtime.delete_footprint
    create(store, "lone")
    assert footprint(SessionId("lone"), None) == rt.DeleteFootprint((SessionId("lone"),), ())
    assert footprint(SessionId("missing"), None) == rt.DeleteFootprint((SessionId("missing"),), ())
    chain(store, "root", "tip")
    assert (footprint(SessionId("tip"), None).targets, set(footprint(SessionId("tip"), None).children)) == (
        ("tip", "root"), {"tip"})
    create(store, "parent")
    create(store, "branch", parent_session_id=SessionId("parent"), lineage_kind=SessionLineageKind.BRANCH)
    create(store, "del", parent_session_id=SessionId("parent"), model_config={"_delegate_from": "parent"})
    create(store, "del-kid", parent_session_id=SessionId("del"), lineage_kind=SessionLineageKind.DELEGATE)
    out = footprint(SessionId("parent"), None)
    assert out.targets == ("parent", "del", "del-kid") and set(out.children) == {"branch", "del", "del-kid"}
    # A local conversation: the owner and a reset segment reach each other.
    owner = local(store, "req-L")
    store.sessions.end(SessionId(owner), "session_reset")
    create(store, "seg", parent_session_id=SessionId(owner), lineage_kind=SessionLineageKind.RESET)
    saved = receipt(store, owner)
    saved.update(lineage=[owner, "seg"], entry={**saved["entry"], "session_id": "seg"})
    raw(store, f"UPDATE receipts SET result_json = ?, {TYPED_SET} WHERE key = ?",
        (canonical_json(saved), *receipt_typed(saved), "create:" + owner))
    raw(store, "UPDATE session_origins SET chat_id = ? WHERE session_id = 'seg'", (owner,))
    assert footprint(SessionId("seg"), None).targets == ("seg", owner)
    assert footprint(SessionId(owner), None).targets == (owner, "seg")
    # A receipt whose identity does not derive its id refuses rather than guessing the conversation.
    create(store, "bad")
    bad = {"session_id": "bad", "profile_id": "default", "principal_id": P, "request_id": "x", "route": "r",
           "entry": {"session_id": "bad"}}
    raw(store, f"INSERT INTO receipts(key, kind, session_id, result_json, created_at, {TYPED}) VALUES ('create:bad', "
               f"'create', 'bad', ?, 0, {TYPED_SLOTS})", (canonical_json(bad), *receipt_typed(bad)))
    with pytest.raises(AuthorityRefusal, match="^storage_unavailable$"):
        footprint(SessionId("bad"), None)


def test_a_keep_pinned_delete_refuses_on_any_pinned_row_of_its_walk_and_a_busy_one_refuses_before_the_engine(store):
    epoch = begin(store)
    create(store, "lead")
    create(store, "kid", parent_session_id=SessionId("lead"), model_config={"_delegate_from": "lead"})
    store.sessions.set_pinned(SessionId("kid"), True)
    with pytest.raises(AuthorityRefusal) as pinned:
        mutate(store, epoch, "lead", rt.Delete(keep_pinned=True))
    assert (pinned.value.reason, pinned.value.field) == ("session_pinned", "session_id")
    create(store, "busy")
    turn(store, "busy", "queued")
    with pytest.raises(AuthorityRefusal, match="^session_busy$"):
        mutate(store, epoch, "busy", rt.Delete())
    lease(store, "lease-held")
    create(store, "lease-held")
    with pytest.raises(TurnLeaseLost):
        mutate(store, epoch, "lease-held", rt.Delete())
    assert not store.runtime.has_mutation_receipt(P, "lead", "req-1")


@pytest.fixture
def engine(monkeypatch):
    """A recording delete engine: answers each call with the result the test queued (deleting nothing itself)."""
    calls: list[tuple[list[str], dict[str, Any]]] = []
    purged: list[Any] = []
    answers: list[Any] = []

    def execute(conn, root_ids, **options):
        calls.append((list(root_ids), options))
        return answers.pop(0)
    monkeypatch.setattr(delete_engine, "execute_delete_in_txn", execute)
    monkeypatch.setattr(delete_engine, "post_commit_purge", lambda holder, result: purged.append(result))
    return calls, purged, answers


def test_delete_hands_its_walk_to_the_engine_in_its_transaction_and_purges_after_the_commit(store, engine):
    calls, purged, answers = engine
    epoch = begin(store)
    chain(store, "root", "tip")
    create(store, "kid", parent_session_id=SessionId("tip"), lineage_kind=SessionLineageKind.BRANCH)
    raw(store, "UPDATE session_origins SET session_key = 'agent:main:telegram:dm:1' WHERE session_id = 'tip'")
    result = delete_engine.DeleteTxnResult(mode="closure", deleted=("tip", "root"), docids=(7,))
    answers.append(result)
    out = mutate(store, epoch, "tip", rt.Delete(), media_root="/media")
    assert calls == [(["tip", "root"], {"mode": "closure", "refuse_guarded": True, "keep_pinned": False,
                                        "media_root": "/media", "now": calls[0][1]["now"]})]
    assert out.result["deleted_ids"] == ["tip", "root"] and out.gone == rt.SessionGone(("tip", "root"), "delete")
    assert purged == [result]
    # The surviving child's revision advanced; the routed target's peer conversation moved to its next generation.
    assert counters(store, "kid")[0] == 1
    assert read(store, "SELECT source, session_key, generation FROM peer_boundaries") == [
        ("cli", "agent:main:telegram:dm:1", 1)]
    # A keep_pinned delete hands the engine its own pin refusal too.
    create(store, "plain")
    answers.append(delete_engine.DeleteTxnResult(mode="closure", deleted=("plain",)))
    mutate(store, epoch, "plain", rt.Delete(keep_pinned=True))
    assert calls[-1][1]["keep_pinned"] is True


def test_a_delete_closure_reaching_past_the_walk_or_an_engine_refusal_commits_nothing(store, engine):
    _calls, purged, answers = engine
    epoch = begin(store)
    create(store, "one", session_key="agent:main:telegram:dm:1")
    answers.append(delete_engine.DeleteTxnResult(mode="closure", deleted=("one", "stranger")))
    with pytest.raises(AuthorityRefusal, match="^storage_unavailable$"):
        mutate(store, epoch, "one", rt.Delete())
    answers.append(delete_engine.DeleteTxnResult(mode="closure", refusal="folded_session"))
    with pytest.raises(AuthorityRefusal, match="^storage_unavailable$"):
        mutate(store, epoch, "one", rt.Delete())
    answers.append(delete_engine.DeleteTxnResult(mode="closure", refusal="unknown_execution"))
    with pytest.raises(AuthorityRefusal, match="^unknown_execution$"):
        mutate(store, epoch, "one", rt.Delete())
    assert purged == [] and read(store, "SELECT COUNT(*) FROM peer_boundaries") == [(0,)]
    assert not store.runtime.has_mutation_receipt(P, "one", "req-1")


def test_delete_end_to_end_retires_the_walk_and_replays_after_the_rows_are_gone(store):
    require_implemented("housekeeping.delete_engine")
    epoch = begin(store)
    chain(store, "root", "tip")
    create(store, "kid", parent_session_id=SessionId("tip"), lineage_kind=SessionLineageKind.BRANCH)
    revision, generation = counters(store, "tip")
    out = mutate(store, epoch, "tip", rt.Delete())
    assert out.result == {"session_id": "tip", "revision": revision + 1, "execution_generation": generation,
                          "operation": "delete", "deleted_ids": ["tip", "root"]}
    assert store.sessions.get(SessionId("tip")) is None and store.runtime.retired_session("tip")
    assert store.sessions.get(SessionId("kid")).parent_session_id is None
    assert mutate(store, epoch, "tip", rt.Delete(), expected_revision=revision, expected_generation=generation).replayed


def test_a_delete_takes_every_part_of_a_chat_split_more_than_64_times(store):
    require_implemented("housekeeping.delete_engine")
    epoch = begin(store)
    parts = [f"part-{n}" for n in range(67)]
    create(store, parts[0])
    for parent, sid in pairwise(parts):
        store.sessions.end(SessionId(parent), END_REASON_COMPRESSION)
        create(store, sid, parent_session_id=SessionId(parent))
    assert set(store.runtime.delete_footprint(SessionId(parts[-1]), None).targets) == set(parts)
    mutate(store, epoch, parts[-1], rt.Delete())
    assert read(store, "SELECT id FROM sessions") == []


def test_a_delete_takes_the_legacy_binding_no_receipt_is_left_for(store):
    """A deleted chat's legacy binding goes with its creation receipt; another chat's stays (main baefe6be87d)."""
    require_implemented("housekeeping.delete_engine")
    epoch = begin(store)
    gone, kept = local(store), local(store, "create-2")
    for sid in (gone, kept):
        raw(store, "INSERT INTO state_meta(key, value) VALUES ('gateway.local_legacy.v1:' || ?, '{}')", (sid,))
    mutate(store, epoch, gone, rt.Delete())
    assert read(store, "SELECT key FROM state_meta WHERE key LIKE 'gateway.local_legacy.v1:%'") == [
        ("gateway.local_legacy.v1:" + kept,)]


# ── policy commands and the local snapshot ────────────────────────────────


def test_prepare_mutation_answers_the_snapshot_the_replay_or_the_fence(store):
    epoch = begin(store)
    sid = local(store)
    snapshot = store.runtime.prepare_mutation(epoch, principal_id=P, session_id=sid, request_id="r",
                                              expected_revision=0, command=rt.ReasoningPick("high"))
    assert (snapshot.target, snapshot.target_revision, snapshot.receipt["policy"]["model"]) == (sid, 0, "m1")
    create(store, "plain")
    with pytest.raises(AuthorityRefusal, match="^runtime_coordination_required$"):
        store.runtime.prepare_mutation(epoch, principal_id=P, session_id="plain", request_id="r", expected_revision=0,
                                       command=rt.ReasoningPick("high"))
    mutate(store, epoch, "plain", rt.Sidebar(pinned=True), request_id="flags")
    assert store.runtime.prepare_mutation(epoch, principal_id=P, session_id="plain", request_id="flags",
                                          expected_revision=0, command=rt.Sidebar(pinned=True)).replayed
    turn(store, sid, "queued")
    assert isinstance(store.runtime.prepare_mutation(epoch, principal_id=P, session_id=sid, request_id="r",
                                                     expected_revision=0, command=rt.ReasoningPick("high")),
                      rt.LocalSnapshot)
    # Queued input does not hold a branch: the child copies a prefix that ends before it (main aadeec779fd).
    assert isinstance(store.runtime.prepare_mutation(epoch, principal_id=P, session_id=sid, request_id="b",
                                                     expected_revision=0, command=rt.Branch(),
                                                     expected_generation=0), rt.LocalSnapshot)
    turn(store, sid, "started")
    with pytest.raises(AuthorityRefusal, match="^session_busy$"):
        store.runtime.prepare_mutation(epoch, principal_id=P, session_id=sid, request_id="r", expected_revision=0,
                                       command=rt.ReasoningPick("high"))


def test_a_live_compaction_lease_refuses_the_snapshot(store):
    epoch = begin(store)
    sid = local(store)
    lease(store, sid, "compaction")
    with pytest.raises(CompressionInProgress):
        store.runtime.prepare_mutation(epoch, principal_id=P, session_id=sid, request_id="r", expected_revision=0,
                                       command=rt.EditPolicy("ask"))


def test_model_and_reasoning_commit_the_prepared_policy_and_settle_the_deferred_slot(store):
    epoch = begin(store)
    sid = local(store)
    key, digest = rt.mutation_receipt_key(P, sid, "d", operation="reasoning", payload={"effort": "low"},
                                          expected_revision=0)
    store.runtime.defer_model_pick(epoch, key=key, digest=digest, session_id=sid,
                                   pick=rt.DeferredPick("reasoning", P, "d", {"effort": "low"}))
    key, digest = rt.mutation_receipt_key(P, sid, "m", operation="model", payload={"model": "old"}, expected_revision=0)
    store.runtime.defer_model_pick(epoch, key=key, digest=digest, session_id=sid,
                                   pick=rt.DeferredPick("model", P, "m", {"model": "old"}))
    policy = {"source": "tui", "model": "m2", "config_json": '{"model": {"provider": "p2"}}', "cwd": "/w"}
    out = commit(store, epoch, sid, rt.ModelPick("m2"), {"policy": policy})
    assert {k: out.result[k] for k in ("model", "provider", "execution_generation")} == {
        "model": "m2", "provider": "p2", "execution_generation": 1}
    record = store.sessions.get(SessionId(sid))
    assert (record.model, record.model_config.get("provider")) == ("m2", "p2")
    assert receipt(store, sid)["policy"] == policy
    # The model pick is superseded; the level deferred beside it stays.
    assert store.runtime.deferred_pick(sid).pick == {"reasoning": {
        "principal_id": P, "request_id": "d", "payload": {"effort": "low"}, "application_id": "deferred-pick:d"}}
    level = commit(store, epoch, sid, rt.ReasoningPick("high"), {"policy": {**policy, "reasoning": "high"}},
                   request_id="lvl")
    assert (level.result["effort"], level.result["execution_generation"]) == ("high", 2)
    assert store.runtime.deferred_pick(sid) is None
    assert store.runtime.policy_picks(sid) == {"model", "reasoning"}


def test_workspace_moves_every_row_of_the_conversation_and_editor_and_edit_policy_project(store):
    epoch = begin(store)
    sid = local(store)
    base = store.runtime.prepare_mutation(epoch, principal_id=P, session_id=sid, request_id="w", expected_revision=0,
                                          command=rt.Workspace("/v")).receipt["policy"]
    moved = commit(store, epoch, sid, rt.Workspace("/v"), {"policy": {**base, "cwd": "/v"},
                                                         "git": {"branch": "main", "root": ""}}, request_id="w")
    assert {k: moved.result[k] for k in ("cwd", "branch", "git_repo_root")} == {
        "cwd": "/v", "branch": "main", "git_repo_root": None}
    record = store.sessions.get(SessionId(sid))
    assert (record.cwd, record.git_branch, record.git_repo_root) == ("/v", "main", None)
    editor = commit(store, epoch, sid, rt.EditorMcp("f"), {"policy": base, "tools_changed": True, "mcp_servers": ["fs"]},
                    request_id="e")
    assert (editor.result["tools_changed"], editor.result["mcp_servers"]) == (True, ["fs"])
    approval = commit(store, epoch, sid, rt.EditPolicy("session"), {"policy": {**base, "edit_approval_policy": "session"}},
                      request_id="a")
    assert (approval.result["edit_approval_policy"], approval.result["execution_generation"]) == ("session", 3)


def test_a_prepared_commit_refuses_without_a_snapshot_or_after_it_moved(store):
    epoch = begin(store)
    sid = local(store)
    with pytest.raises(AuthorityRefusal, match="^runtime_coordination_required$"):
        mutate(store, epoch, sid, rt.EditPolicy("ask"), request_id="r")
    snapshot = store.runtime.prepare_mutation(epoch, principal_id=P, session_id=sid, request_id="r", expected_revision=0,
                                              command=rt.EditPolicy("ask"))
    old = snapshot.receipt["policy"]
    with pytest.raises(FenceStale):
        store.runtime.commit_refreshed_policy(epoch, session_id=sid, old={**old, "model": "x"}, new=old, generation=0)
    with pytest.raises(FenceStale):
        store.runtime.commit_refreshed_policy(epoch, session_id=sid, old=old, new=old, generation=3)
    assert store.runtime.commit_refreshed_policy(epoch, session_id=sid, old=old, new={**old, "cwd": "/v"},
                                                 generation=0) == 1
    with pytest.raises(FenceStale) as moved:
        store.runtime.mutate(epoch, principal_id=P, session_id=sid, request_id="r", expected_revision=0,
                             command=rt.EditPolicy("ask"), prepared=rt.PreparedMutation(snapshot, {"policy": old}),
                             owner=None)
    assert moved.value.kind is StaleFenceKind.REVISION_CONFLICT and not store.runtime.has_mutation_receipt(P, sid, "r")
    turn(store, sid, "queued")
    with pytest.raises(AuthorityRefusal, match="^session_busy$"):
        store.runtime.commit_refreshed_policy(epoch, session_id=sid, old={**old, "cwd": "/v"}, new=old, generation=1)


# ── branch, reset, compress ───────────────────────────────────────────────


def test_branch_copies_through_the_boundary_with_its_tool_results_and_records_the_fork_row(store):
    epoch = begin(store)
    sid = local(store, title="Plan")
    call = {"id": "c1", "type": "function", "function": {"name": "t", "arguments": "{}"}}
    store.messages.append(SessionId(sid), NewMessage("user", "q1"))
    asked = store.messages.append(SessionId(sid), NewMessage("assistant", "", tool_calls=(call,)))
    store.messages.append(SessionId(sid), NewMessage("tool", "out", tool_call_id="c1", tool_name="t"))
    store.messages.append(SessionId(sid), NewMessage("user", "q2"))
    out = mutate(store, epoch, sid, rt.Branch(through_message_id=int(asked)))
    child = out.result["branched_session_id"]
    assert out.result["copied_messages"] == 3 and out.result["revision"] == 1
    assert [r.content for r in store.messages.read_transcript(SessionId(child))] == ["q1", "", "out"]
    record = store.sessions.get(SessionId(child))
    assert record.model_config["_fork_after_row_id"] == max(message_ids(store, child))
    assert record.model_config["_branched_from"] == sid and record.title == "Plan #2"
    assert read(store, "SELECT kind, from_session_id FROM links WHERE session_id = ?", (child,)) == [("branch", sid)]
    saved = receipt(store, child)
    assert (saved["session_id"], saved["picks"], saved["policy"]["model"]) == (child, [], "m1")
    assert read(store, "SELECT session_ref FROM routes WHERE session_key = ?", (saved["route"],)) == [(child,)]
    assert record.session_key == saved["route"] and record.chat_id == child
    # A branch of an empty conversation records fork row 0.
    empty = local(store, "create-2")
    fresh = mutate(store, epoch, empty, rt.Branch(title="Mine"), request_id="b2").result["branched_session_id"]
    assert store.sessions.get(SessionId(fresh)).model_config["_fork_after_row_id"] == 0
    assert store.sessions.get(SessionId(fresh)).title == "Mine"


def test_a_branch_starts_with_the_parents_rejected_thinking_and_a_reset_with_none(store):
    """The branch receipt keeps the parent's retired signed thinking beside its own markers (main 1b8559415c)."""
    epoch = begin(store)
    sid = local(store)
    store.messages.append(SessionId(sid), NewMessage("user", "q"))
    store.messages.append(SessionId(sid), NewMessage("assistant", "a"))
    store.sessions.patch_model_config(SessionId(sid), {REJECTED: ["fp-a", "fp-b"], "other": 1})
    child = mutate(store, epoch, sid, rt.Branch(), request_id="b").result["branched_session_id"]
    assert store.sessions.get(SessionId(child)).model_config == {
        REJECTED: ["fp-a", "fp-b"], "_branched_from": sid, "_fork_after_row_id": max(message_ids(store, child))}
    store.sessions.patch_model_config(SessionId(child), {REJECTED: ["fp-a", "fp-b", "fp-c"]})
    assert store.sessions.get_model_config_value(SessionId(sid), REJECTED) == ["fp-a", "fp-b"]
    fresh = mutate(store, epoch, sid, rt.Reset(), request_id="r").result["target_session_id"]
    assert store.sessions.get(SessionId(fresh)).model_config == {"_reset_from": sid}


def test_a_branch_after_an_in_place_compress_copies_the_summary_it_counts(store):
    epoch = begin(store)
    sid = local(store)
    store.messages.append(SessionId(sid), NewMessage("user", "a"))
    store.messages.append(SessionId(sid), NewMessage("assistant", "b"))
    commit(store, epoch, sid, rt.Compress(), {"in_place": True, "messages": [
        {"role": "assistant", "content": "summary"}, {"role": "user", "content": "kept"}]}, request_id="c")
    out = mutate(store, epoch, sid, rt.Branch(), request_id="b")
    child = out.result["branched_session_id"]
    assert [r.content for r in store.messages.read_transcript(SessionId(child))] == ["summary", "kept"]
    assert out.result["copied_messages"] == 2
    assert store.sessions.get(SessionId(child)).model_config["_fork_after_row_id"] == max(message_ids(store, child))


def test_branch_fences_editor_servers_the_prepared_child_and_a_bad_boundary(store):
    epoch = begin(store)
    sid = local(store, editor_mcp_json='{"servers": 1}')
    with pytest.raises(AuthorityRefusal, match="^runtime_coordination_required$"):
        mutate(store, epoch, sid, rt.Branch())
    values = {"request_id": "b", "child": "wrong", "parent_editor_mcp_json": '{"servers": 1}', "editor_mcp_json": "{}",
              "toolsets": [], "config_secret_ref": None}
    with pytest.raises(FenceStale):
        commit(store, epoch, sid, rt.Branch(), values, request_id="b")
    child = str(local_session_id("default", P, "b"))
    out = commit(store, epoch, sid, rt.Branch(), {**values, "child": child}, request_id="b")
    assert out.result["branched_session_id"] == child and receipt(store, child)["policy"]["editor_mcp_json"] == "{}"
    plain = local(store, "create-2")
    with pytest.raises(AuthorityRefusal, match="^invalid_params$"):
        mutate(store, epoch, plain, rt.Branch(through_message_id=999), request_id="x")


def test_reset_publishes_a_fresh_target_advances_the_receipt_and_discards_unknown_workers(store):
    epoch = begin(store)
    sid = local(store)
    turn(store, sid, "queued")
    run(store, sid, "unknown", "orphan")
    raw(store, "INSERT INTO run_receipts(run_id, sequence, payload_digest, result_text) VALUES ('orphan', 1, 'd', ?)",
        (json.dumps({"messages": [{"role": "user", "content": "a copy of the chat"}]}),))
    out = mutate(store, epoch, sid, rt.Reset())
    child = out.result["target_session_id"]
    assert (out.result["previous_target_session_id"], out.result["execution_generation"]) == (sid, 1)
    assert store.sessions.get(SessionId(sid)).end_reason == "session_reset"
    assert store.sessions.get(SessionId(child)).parent_session_id == sid
    assert read(store, "SELECT kind FROM links WHERE session_id = ?", (child,)) == [("reset",)]
    saved = receipt(store, sid)
    assert (saved["lineage"], saved["entry"]["session_id"], saved["entry"]["is_fresh_reset"]) == (
        [sid, child], child, True)
    assert read(store, "SELECT session_ref FROM routes WHERE session_key = ?", (saved["route"],)) == [(child,)]
    assert read(store, "SELECT status FROM runs WHERE id = 'orphan'") == [("terminal",)]
    assert read(store, "SELECT result_text FROM run_receipts") == [(json.dumps(RETIRED_RECEIPT),)]
    # The advanced receipt's revision is the owner's.
    assert counters(store, sid)[0] == out.result["revision"] == 1


def test_compress_compacts_in_place(store):
    """Rotation is retired (main d460d3f2249): a compress without ``in_place``, or with ``in_place: False``, archives
    in place, so the conversation keeps its id, its name and its lineage."""
    epoch = begin(store)
    sid = local(store, title="Named")
    store.messages.append(SessionId(sid), NewMessage("user", "hi"))
    out = commit(store, epoch, sid, rt.Compress(), {"in_place": False, "summary": "s",
                                                    "messages": [{"role": "user", "content": "summary"}]})
    assert (out.result["target_session_id"], out.result["previous_target_session_id"]) == (sid, sid)
    assert (out.result["message_count"], out.result["summary"]) == (1, "s")
    assert store.sessions.get(SessionId(sid)).end_reason is None
    assert [r.content for r in store.messages.read_transcript(SessionId(sid))] == ["summary"]
    assert store.sessions.get(SessionId(sid)).title == "Named"
    assert receipt(store, sid)["lineage"] == [sid]
    other = local(store, "create-2")
    store.messages.append(SessionId(other), NewMessage("user", "a"))
    store.messages.append(SessionId(other), NewMessage("assistant", "b"))
    kept = commit(store, epoch, other, rt.Compress(), {
        "in_place": True, "messages": [{"role": "assistant", "content": "summary"}, {"role": "user", "content": "kept"}]},
        request_id="c2")
    assert kept.result["target_session_id"] == other and kept.result["execution_generation"] == 1
    assert [r.content for r in store.messages.read_transcript(SessionId(other))] == ["summary", "kept"]


def test_compress_adds_the_retired_thinking_to_the_stored_set_once(store):
    """The kept rows' signed thinking joins the target's rejected set in the receipt's transaction: entries stored
    before are kept, a refused commit writes nothing and an exact retry replays the receipt (main e50b563404)."""
    epoch = begin(store)
    sid = local(store)
    target = SessionId(sid)
    store.messages.append(target, NewMessage("user", "hi"))
    summary = [{"role": "user", "content": "summary"}]
    commit(store, epoch, sid, rt.Compress(), {"messages": summary, "retired_thinking": []}, request_id="none")
    assert REJECTED not in store.sessions.get(target).model_config
    store.sessions.patch_model_config(target, {REJECTED: ["fp-m", "fp-z"], "other": 1})
    revision, generation = counters(store, sid)
    fences = dict(expected_revision=revision, expected_generation=generation)
    snapshot = store.runtime.prepare_mutation(epoch, principal_id=P, session_id=sid, request_id="c",
                                              command=rt.Compress(), **fences)
    prepared = rt.PreparedMutation(snapshot, {"messages": summary, "retired_thinking": ["fp-a", "fp-m"]})
    running = run(store, sid, "running")
    with pytest.raises(AuthorityRefusal, match="^session_busy$"):
        mutate(store, epoch, sid, rt.Compress(), request_id="c", prepared=prepared, **fences)
    assert store.sessions.get_model_config_value(target, REJECTED) == ["fp-m", "fp-z"]
    raw(store, "UPDATE runs SET status = 'terminal', ended_at = 1.0 WHERE id = ?", (running,))
    done = mutate(store, epoch, sid, rt.Compress(), request_id="c", prepared=prepared, **fences)
    assert store.sessions.get(target).model_config == {REJECTED: ["fp-a", "fp-m", "fp-z"], "other": 1}
    store.sessions.patch_model_config(target, {REJECTED: ["fp-later"]})
    again = mutate(store, epoch, sid, rt.Compress(), request_id="c", prepared=prepared, **fences)
    assert again.replayed and again.result == done.result
    assert store.sessions.get_model_config_value(target, REJECTED) == ["fp-later"]


def test_a_compress_shows_each_kept_message_once_and_a_branch_of_it_shows_them_all(store):
    from persistence.conversation.messages import TranscriptRead, TranscriptView

    epoch = begin(store)
    sid = local(store)
    store.messages.append_batch(SessionId(sid), [
        NewMessage("user" if n % 2 == 0 else "assistant", f"m{n}", 1000.0 + n) for n in range(8)])
    history = [m.as_openai_message() for m in store.messages.read_conversation(SessionId(sid))]
    summary = {"role": "assistant", "content": "SUMMARY", "_compressed_summary": True, "timestamp": 1005.0}
    commit(store, epoch, sid, rt.Compress(), {"messages": [history[0], summary, *history[-2:]], "summary": "s"})

    def shown(of: str) -> list[str]:
        rows = store.messages.read_transcript(SessionId(of), TranscriptRead(view=TranscriptView.DISPLAY))
        return [r.content for r in rows if str(r.content).startswith("m")]
    assert shown(sid) == [f"m{n}" for n in range(8)]
    out = mutate(store, epoch, sid, rt.Branch(), request_id="b1")
    assert shown(out.result["branched_session_id"]) == ["m0", "m6", "m7"]


def _joined_chat(store, sid: str) -> None:
    """A chat whose two adjacent replies a compaction carried as one message for the model."""
    from persistence.conversation.messages import ConversationRequest, HeldCoverage

    for role, text, at in (("user", "ping", 100.0), ("assistant", "alpha", 101.0), ("assistant", "bravo", 3701.0)):
        store.messages.append(SessionId(sid), NewMessage(role, text, timestamp=at))
    tail = [NewMessage.from_live(m.as_openai_message()) for m in store.messages.read_conversation(
        SessionId(sid), ConversationRequest(repair_alternation=True, include_row_ids=True))]
    assert [m.content for m in tail] == ["ping", "alpha\nbravo"]
    ids = tuple(i for m in tail for i in (m.repair_target, *m.absorbed_row_ids))
    store.messages.compact(SessionId(sid), tail, carried_tail_count=len(ids), coverage=HeldCoverage(covered_ids=ids))


def _shown_rows(store, sid: str) -> list[Any]:
    from persistence.conversation.messages import TranscriptRead, TranscriptView

    return list(store.messages.read_transcript(SessionId(sid), TranscriptRead(view=TranscriptView.DISPLAY)))


@pytest.mark.parametrize("pick, copied", [(None, ["ping", "alpha", "bravo"]), ("alpha", ["ping", "alpha"]),
                                          ("bravo", ["ping", "alpha", "bravo"])])
def test_branch_after_a_compaction_keeps_the_separate_replies(store, pick, copied):
    """A branch copies what the chat shows, and either reply can be its last message (main 30352cf0934)."""
    from persistence.conversation.messages import ConversationRequest

    epoch = begin(store)
    sid = local(store)
    _joined_chat(store, sid)
    shown = _shown_rows(store, sid)
    assert [(r.content, r.visibility) for r in shown] == [
        (text, RowVisibility.ACTIVE) for text in ("ping", "alpha", "bravo")]
    through = next((int(r.id) for r in shown if r.content == pick), None)
    out = mutate(store, epoch, sid, rt.Branch(through_message_id=through))
    child = out.result["branched_session_id"]
    assert out.result["copied_messages"] == len(copied)
    assert [(r.content, r.visibility) for r in _shown_rows(store, child)] == [
        (text, RowVisibility.ACTIVE) for text in copied]
    model = store.messages.read_conversation(SessionId(child), ConversationRequest(repair_alternation=True))
    assert [m.content for m in model] == ["ping", "\n".join(copied[1:])]


def test_a_rewind_takes_the_separate_replies_of_the_turn_with_it(store):
    epoch = begin(store)
    sid = local(store)
    _joined_chat(store, sid)
    ping = next(int(r.id) for r in _shown_rows(store, sid) if r.content == "ping")
    assert mutate(store, epoch, sid, rt.Rewind(ping)).result["rewound_count"] == 2
    assert _shown_rows(store, sid) == []


# ── import ────────────────────────────────────────────────────────────────


def test_import_creates_absent_rows_and_refuses_a_deleted_id(store):
    require_implemented("housekeeping.maintenance", "housekeeping.delete_engine")
    epoch = begin(store)
    create(store, "exists")
    payload = ({"id": "new", "source": "import", "messages": [{"role": "user", "content": "hi"}]},
               {"id": "exists", "source": "import", "messages": []})
    out = mutate(store, epoch, "new", rt.Import(payload))
    assert (out.result["imported_ids"], out.result["skipped_ids"], out.result["detached"]) == (["new"], ["exists"], 0)
    assert [r.content for r in store.messages.read_transcript(SessionId("new"))] == ["hi"]
    with pytest.raises(AuthorityRefusal, match="^invalid_params$"):
        mutate(store, epoch, "other", rt.Import(payload), request_id="i2")
    mutate(store, epoch, "new", rt.Delete(), request_id="del")
    with pytest.raises(AuthorityRefusal) as deleted:
        mutate(store, epoch, "new", rt.Import(payload), request_id="i3")
    assert (deleted.value.reason, deleted.value.field) == ("admission_conflict", "sessions")


# ── picks ─────────────────────────────────────────────────────────────────


def test_deferred_picks_merge_levels_replay_and_compare_and_set(store):
    epoch = begin(store)
    create(store, "s")

    def defer(request_id, operation, payload, session_id="s", at=epoch, shown=None):
        key, digest = rt.mutation_receipt_key(P, session_id, request_id, operation=operation, payload=payload,
                                              expected_revision=0)
        return store.runtime.defer_model_pick(at, key=key, digest=digest, session_id=session_id,
                                              pick=rt.DeferredPick(operation, P, request_id, payload, shown=shown))
    first = defer("m1", "model", {"model": "gpt"}, shown="default")
    assert first == {"session_id": "s", "operation": "model", "status": "deferred", "model": "default", "revision": 0,
                     "execution_generation": 0}
    assert defer("m1", "model", {"model": "gpt"}) == first
    defer("r1", "reasoning", {"effort": "high"})
    defer("m2", "model", {"model": "claude"})
    assert store.runtime.deferred_pick("s").pick["reasoning"]["request_id"] == "r1"
    defer("m3", "model", {"model": "claude", "reasoning": "low"})
    slot = store.runtime.deferred_pick("s")
    assert "reasoning" not in slot.pick
    with pytest.raises(AuthorityRefusal, match="^not_found$"):
        defer("m4", "model", {"model": "x"}, session_id="absent")
    with pytest.raises(AuthorityRefusal, match="^invalid_params$"):
        defer("m5", "model", {"model": ""})
    with pytest.raises(FenceStale):
        defer("m6", "model", {"model": "x"}, at=epoch + 1)
    store.runtime.mark_deferred_pick_asked("s", stored='{"stale":1}', confirm="tok")
    with pytest.raises(AuthorityRefusal, match="^invalid_params$"):
        store.runtime.mark_deferred_pick_asked("s", stored="not json", confirm="tok")
    store.runtime.mark_deferred_pick_asked("s", stored=slot.stored, confirm="tok")
    asked = store.runtime.deferred_pick("s")
    assert asked.pick == {**slot.pick, "awaiting_confirm": "tok"}
    text = store.runtime.replace_deferred_pick("s", stored=asked.stored, pick={"b": 1, "a": 2})
    assert text == '{"a":2,"b":1}' and store.runtime.deferred_pick("s").stored == text
    assert store.runtime.replace_deferred_pick("s", stored="other", pick={"c": 1}) == '{"c":1}'
    store.runtime.forget_deferred_pick("s", stored=asked.stored)
    assert store.runtime.deferred_pick("s").stored == text
    store.runtime.forget_deferred_pick("s", stored=text)
    assert store.runtime.deferred_pick("s") is None
    assert store.runtime.policy_picks("s") == set()


def test_chat_picks_share_one_receipt_and_fence_the_mount(store):
    epoch = begin(store)
    create(store, "s")
    params = rt.ChatPickParams(request_id="p1", operation="model", payload={"model": "gpt"}, expected_revision=0,
                               expected_generation=0)
    key, digest = rt.chat_pick_key(P, "s", params)
    assert store.runtime.prepare_chat_pick(epoch, key=key, digest=digest, session_id="s", params=params) == \
        rt.SessionRuntimeState(revision=0, generation=0)
    committed = store.runtime.commit_chat_pick(epoch, key=key, digest=digest, session_id="s", params=params,
                                               result={"model": "gpt"})
    assert committed == {"model": "gpt", "revision": 1} and counters(store, "s") == (1, 0)
    assert store.runtime.prepare_chat_pick(epoch, key=key, digest=digest, session_id="s", params=params) == committed
    assert store.runtime.commit_chat_pick(epoch, key=key, digest=digest, session_id="s", params=params,
                                          result={"model": "x"}) == committed
    late = rt.ChatPickParams(request_id="p2", operation="model", payload={"model": "x"}, expected_revision=0,
                             expected_generation=0)
    with pytest.raises(FenceStale):
        store.runtime.commit_chat_pick(epoch, key=rt.chat_pick_key(P, "s", late)[0],
                                       digest=rt.chat_pick_key(P, "s", late)[1], session_id="s", params=late,
                                       result={})
    with pytest.raises(AuthorityRefusal, match="^not_found$"):
        store.runtime.prepare_chat_pick(epoch, key="k", digest="d", session_id="absent", params=params)


def test_policy_picks_read_committed_receipts_the_receipt_picks_and_a_branch_parent(store):
    create(store, "parent")
    create(store, "child", parent_session_id=SessionId("parent"), lineage_kind=SessionLineageKind.BRANCH)

    def stored(key, sid, result):
        raw(store, f"INSERT INTO receipts(key, kind, session_id, digest, result_json, created_at, {TYPED}) "
                   f"VALUES (?, 'mutation', ?, 'd', ?, 0, {TYPED_SLOTS})",
            (key, sid, canonical_json(result), *receipt_typed(result)))
    stored("k1", "parent", {"operation": "model", "session_id": "parent", "revision": 1})
    stored("k2", "parent", {"operation": "reasoning", "session_id": "parent", "revision": 2, "status": "deferred"})
    stored("k3", "parent", {"operation": "branch", "session_id": "parent", "branched_session_id": "child",
                            "revision": 3})
    stored("k4", "parent", {"operation": "workspace", "session_id": "parent", "revision": 4})
    stored("k5", "child", {"operation": "reasoning", "session_id": "child", "revision": 1})
    assert store.runtime.policy_picks("parent") == {"model", "workspace"}
    assert store.runtime.policy_picks("child") == {"reasoning"}
    child_receipt = {"session_id": "child", "policy": {}}
    raw(store, f"INSERT INTO receipts(key, kind, session_id, result_json, created_at, {TYPED}) VALUES ('create:child', "
               f"'create', 'child', ?, 0, {TYPED_SLOTS})", (canonical_json(child_receipt), *receipt_typed(child_receipt)))
    assert store.runtime.policy_picks("child") == {"reasoning", "model"}
    raw(store, f"UPDATE receipts SET result_json = ?, {TYPED_SET} WHERE key = 'create:child'",
        (canonical_json({**child_receipt, "picks": ["workspace"]}), *receipt_typed(child_receipt)))
    assert store.runtime.policy_picks("child") == {"reasoning", "workspace"}


# ── viewer closes ─────────────────────────────────────────────────────────


def test_viewer_closes_are_epoch_fenced_compare_and_delete(store):
    epoch = begin(store)
    assert store.runtime.viewer_close("s") is None and store.runtime.viewer_closes() == []
    store.runtime.store_viewer_close(epoch, session_id="s", record="a")
    store.runtime.store_viewer_close(epoch, session_id="b-first", record="b")
    assert store.runtime.viewer_closes() == [("b-first", "b"), ("s", "a")]
    assert store.runtime.forget_viewer_close(epoch, session_id="s", record="not-it") is False
    with pytest.raises(FenceStale):
        store.runtime.forget_viewer_close(epoch + 1, session_id="s", record="a")
    with pytest.raises(FenceStale):
        store.runtime.store_viewer_close(epoch + 1, session_id="s", record="c")
    assert store.runtime.forget_viewer_close(epoch, session_id="s", record="a") is True
    assert store.runtime.viewer_close("s") is None
    assert read(store, "SELECT viewer_closed_at FROM session_runtime WHERE session_id = 's'") == [(None,)]


def test_forget_finished_viewer_closes_clears_only_closes_with_nothing_left(store):
    epoch = begin(store)
    ids = {name: local(store, name, routed=False) for name in ("done", "compressed", "queued", "working", "open")}
    create(store, "no-receipt")
    for name in ("done", "queued", "working"):
        store.sessions.end(SessionId(ids[name]), "startup_orphan_reap")
    store.sessions.end(SessionId("no-receipt"), "startup_orphan_reap")
    store.sessions.end(SessionId(ids["compressed"]), END_REASON_COMPRESSION)
    turn(store, ids["queued"], "queued")
    run(store, ids["working"], "running")
    for sid in [*ids.values(), "no-receipt"]:
        store.runtime.store_viewer_close(epoch, session_id=sid, record="r")
    with pytest.raises(FenceStale):
        store.runtime.forget_finished_viewer_closes(epoch + 1)
    assert store.runtime.forget_finished_viewer_closes(epoch) == 1
    assert sorted(sid for sid, _ in store.runtime.viewer_closes()) == sorted(
        sid for name, sid in [*ids.items(), ("x", "no-receipt")] if name != "done")
    assert read(store, "SELECT viewer_close_record, viewer_closed_at FROM session_runtime WHERE session_id = ?",
                (ids["done"],)) == [(None, None)]


# ── the ledger-gated ends and the ledger read ─────────────────────────────


def test_end_unless_ledger_busy_reads_the_id_the_key_the_local_chat_and_the_owner(store):
    create(store, "view")
    queued = turn(store, "view", "queued")
    assert store.runtime.end_unless_ledger_busy("view", session_key=None, end_reason="tui_close") is False
    assert store.runtime.pending_ledger_status("view") == "queued"
    raw(store, "UPDATE turns SET status = 'terminal', settled_at = 1 WHERE id = ?", (queued,))
    create(store, "by-key")
    run(store, "by-key", "running", "by-key-run")
    assert store.runtime.pending_ledger_status("by-key") == "running"
    create(store, "keyed")
    assert store.runtime.end_unless_ledger_busy("keyed", session_key="by-key", end_reason="tui_close") is False
    assert store.runtime.end_unless_ledger_busy("view", session_key=None, end_reason="tui_close") is True
    assert store.sessions.get(SessionId("view")).end_reason == "tui_close"
    assert store.runtime.end_unless_ledger_busy("view", session_key=None, end_reason="other") is True
    assert store.sessions.get(SessionId("view")).end_reason == "tui_close"
    assert store.runtime.end_unless_ledger_busy("none", session_key=None, end_reason="tui_close") is True
    create(store, "seg", chat_id="local-owner")
    create(store, "local-owner")
    turn(store, "local-owner", "queued")
    assert store.runtime.end_unless_ledger_busy("seg", session_key=None, end_reason="tui_close") is False
    assert store.runtime.pending_ledger_status("nothing") is None


def test_end_after_settlement_ends_only_a_settled_quiet_session_at_its_generation(store):
    epoch = begin(store)
    create(store, "hook")
    raw(store, "INSERT INTO leases(session_id, resource, generation) VALUES ('hook', 'turn', 1)")
    settled = turn(store, "hook", "terminal", turn_id="adm-1", generation=1, owner_epoch=epoch)

    def end(at=epoch, **overrides):
        kwargs = dict(session_id="hook", admission_id=settled, generation=1, admission_epoch=epoch, reason="done")
        kwargs.update(overrides)
        return store.runtime.end_after_settlement(at, **kwargs)
    for miss in ({"admission_id": "adm-x"}, {"admission_epoch": epoch + 5}, {"generation": 2}, {"session_id": "none"}):
        assert end(**miss) is False
    pending = turn(store, "hook", "queued")
    assert end() is False
    raw(store, "UPDATE turns SET status = 'terminal', settled_at = 1 WHERE id = ?", (pending,))
    newer = begin(store)
    assert end() is False
    assert end(at=newer) is True and store.sessions.get(SessionId("hook")).end_reason == "done"
    assert end(at=newer) is False


# ── retirement reads ──────────────────────────────────────────────────────


def test_retirement_reads_markers_the_pinned_tombstone_and_the_generation_row(store):
    def retire(sid, expiring=0):
        raw(store, "INSERT INTO receipts(key, kind, session_id, expiring, created_at) VALUES (?, 'retired_session', ?, ?, 0)",
            ("retired_session:" + sid, sid, expiring))
    chain_ = rt.ApiGenerations("api-conv")
    assert store.runtime.first_generation(chain_) == rt.GenerationPick(0, "api-conv", None)
    retire("api-conv")
    moved = store.runtime.first_generation(chain_)
    assert (moved.generation, moved.session_id) == (1, str(api_generation_id("api-conv", 1)))
    raw(store, "INSERT INTO receipts(key, kind, principal_id, session_id, request_id, created_at) "
               "VALUES ('turn_tombstone:t1', 'turn_tombstone', 'api', 'api-conv', 'turn-1', 0)")
    assert store.runtime.first_generation(chain_, pinned=rt.PinnedIdentity("api", "turn-1")).generation == 0
    assert store.runtime.first_generation(chain_, pinned=rt.PinnedIdentity("api", "other")).generation == 1
    create(store, moved.session_id, "api_server")
    store.sessions.set_title(SessionId(moved.session_id), "Named")
    store.sessions.set_archived(SessionId(moved.session_id), True)
    assert store.runtime.first_generation(chain_).row == rt.GenerationRow(title="Named", source="api_server",
                                                                          archived=True)
    assert store.runtime.first_generation(chain_, start=2).session_id == str(api_generation_id("api-conv", 2))
    retire("swept", 1)
    assert store.runtime.retired_session("swept") and not store.runtime.retired_session("live")
    assert store.runtime.expiring_retirements(["api-conv", "swept", "live"]) == {"swept"}


# ── G1: statement budgets ─────────────────────────────────────────────────


@pytest.mark.parametrize("closes", [2, 20])
def test_the_finished_close_sweep_and_the_close_listing_are_constant_in_the_closes(store, closes):
    epoch = begin(store)
    for n in range(closes):
        store.runtime.store_viewer_close(epoch, session_id=f"s{n}", record="r")
    with measuring(store) as sweep:
        store.runtime.forget_finished_viewer_closes(epoch)
    with measuring(store) as listing:
        store.runtime.viewer_closes()
    assert_within(sweep, 2, "forget_finished_viewer_closes")
    assert_within(listing, 1, "viewer_closes")


def test_policy_picks_and_the_metadata_mutate_do_not_loop_over_receipts(store):
    epoch = begin(store)
    create(store, "s")
    for n in range(12):
        mutate(store, epoch, "s", rt.Sidebar(pinned=bool(n % 2)), request_id=f"r{n}")
    with measuring(store) as picks:
        store.runtime.policy_picks("s")
    assert_within(picks, 2, "policy_picks")
    revision = counters(store, "s")[0]
    with measuring(store) as sidebar:
        store.runtime.mutate(epoch, principal_id=P, session_id="s", request_id="last", expected_revision=revision,
                             command=rt.Sidebar(hidden=True), owner=None)
    assert_within(sidebar, 13, "mutate(Sidebar) on one session")      # 12 + the session-list revision bump


def test_the_end_verbs_and_the_epoch_are_single_writes(store):
    with measuring(store) as epoch_window:
        epoch = begin(store)
    # The takeover reads the saved-state markers and stamps the writer in its own write (main 6b94e1f2f70).
    assert_within(epoch_window, 4, "begin_epoch")
    create(store, "s")
    with measuring(store) as end_window:
        store.runtime.end_after_settlement(epoch, session_id="s", admission_id="a", generation=0, admission_epoch=epoch,
                                           reason="done")
    assert_within(end_window, 1, "end_after_settlement miss")


def test_the_delete_walk_reads_a_step_at_once_however_many_delegates(store):
    windows = []
    for lead, delegates in (("small", 5), ("large", 50)):
        create(store, lead)
        for n in range(delegates):
            create(store, f"{lead}-{n}", parent_session_id=SessionId(lead), lineage_kind=SessionLineageKind.DELEGATE)
        with measuring(store) as walk:
            footprint = store.runtime.delete_footprint(SessionId(lead), None)
        assert len(footprint.targets) == delegates + 1 and len(footprint.children) == delegates
        windows.append(walk)
    assert_independent_of_n(*windows, "delete_footprint over a delegate tree")
