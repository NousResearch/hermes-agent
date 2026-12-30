"""The sqlite-v2 delete engine and the maintenance repository: behaviour on the canonical schema, statement budgets
(G1: a delete's statement count does not grow with the sessions it deletes) and statement registration (G2's runtime
half runs on every case through the conftest audit).

Sessions are created through the store handle; the facts a case needs that no verb of this task writes (a live lease,
a ledger row, a pin, a search doc, a settled result) are seeded as canonical rows on the store's own writer.
"""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path
from typing import Any, Optional

import pytest

from persistence import AuthorityRefusal, ExportTooLarge, SessionId, SessionWriteGuarded, UnknownExecution
from persistence.authority.vocabulary import RETRY_HORIZON_S, STEERING
from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import CANONICAL_BOT_CHAT_TITLE, NewSession, SessionLineageKind
from persistence.housekeeping.maintenance import (
    ORPHAN_REAP_END_REASON, STALE_OPEN_EMPTY_MIN_AGE, ForeignOrigin, ForeignTurn, PruneCriteria,
)
from persistence.sqlite_v2.conversation._session_graph import Graph
from persistence.sqlite_v2.housekeeping import _portability, delete_engine, maintenance
from persistence.sqlite_v2.projections import rollup
from tests.persistence_sqlite_v2.test_stmt_budgets import (
    _traced_connections, assert_independent_of_n, measuring, seed_conversation, store,
)

DAY = 86400.0


def sid(value: str) -> SessionId:
    return SessionId(value)


def create(store: Any, session_id: str, source: str = "cli", **fields: Any) -> SessionId:
    return store.sessions.create(NewSession(sid(session_id), source, **fields))


def write(store: Any, sql: str, params: tuple = ()) -> None:
    store.holder().write(lambda conn: conn.execute(sql, params))


def raw(store: Any, sql: str, params: tuple = ()) -> list[tuple]:
    with store.holder().read() as conn:
        return [tuple(r) for r in conn.execute(sql, params).fetchall()]


def end(store: Any, session_id: str, *, at: Optional[float] = None, reason: str = "cli_close",
        started: Optional[float] = None) -> None:
    write(store, "UPDATE sessions SET ended_at = ?2, end_reason = ?3, created_at = COALESCE(?4, created_at) WHERE id = ?1",
          (session_id, time.time() if at is None else at, reason, started))


def age(store: Any, session_id: str, started: float) -> None:
    write(store, "UPDATE sessions SET created_at = ?2 WHERE id = ?1", (session_id, started))


def lease(store: Any, session_id: str, *, expires: float, resource: str = "turn") -> None:
    write(store, "INSERT OR REPLACE INTO leases(session_id, resource, holder, acquired_at, expires_at) "
                 "VALUES (?1, ?2, 'proc-1', ?3, ?4)", (session_id, resource, time.time(), expires))


def turn(store: Any, session_id: str, status: str, *, turn_id: Optional[str] = None, payload: Any = None,
         result: Optional[str] = None, outcome: Optional[str] = None, settled: Optional[float] = None) -> str:
    turn_id = turn_id or f"t-{session_id}-{status}-{time.monotonic_ns()}"

    def go(conn: Any) -> None:
        (ordinal,) = conn.execute("SELECT COALESCE(MAX(ordinal), 0) + 1 FROM turns WHERE session_id = ?",
                                  (session_id,)).fetchone()
        terminal = status == "terminal"
        conn.execute(
            "INSERT INTO turns(id, session_id, ordinal, principal_id, request_id, intent, status, outcome, "
            "payload_json, payload_digest, owner_epoch, generation, result_text, admitted_at, settled_at) "
            "VALUES (?, ?, ?, 'p', ?, 'queue', ?, ?, ?, 'digest', ?, ?, ?, ?, ?)",
            (turn_id, session_id, ordinal, f"req-{turn_id}", status, outcome, json.dumps(payload or {}),
             0 if status == "started" else None, 0 if status == "started" else None, result, time.time(),
             (settled or time.time()) if terminal else None))
    store.holder().write(go)
    return turn_id


def pin(store: Any, session_id: str, *, archived: Optional[str] = None) -> None:
    write(store, "INSERT INTO session_views(principal_id, session_id, pinned, archived, updated_at) "
                 "SELECT owner_principal_id, id, ?2, ?3, 0 FROM sessions WHERE id = ?1 "
                 "ON CONFLICT(session_id, principal_id) DO UPDATE SET pinned = excluded.pinned, "
                 "archived = excluded.archived", (session_id, 0 if archived else 1, archived))


def exists(store: Any, session_id: str) -> bool:
    return bool(raw(store, "SELECT 1 FROM sessions WHERE id = ?", (session_id,)))


def retired(store: Any, session_id: str) -> Optional[int]:
    found = raw(store, "SELECT expiring FROM receipts WHERE key = 'retired_session:' || ?", (session_id,))
    return found[0][0] if found else None


def child(store: Any, parent: str, name: str, kind: SessionLineageKind) -> SessionId:
    return store.sessions.create(NewSession(sid(name), "cli", parent_session_id=sid(parent), lineage_kind=kind))


def run_engine(store: Any, ids: list[str], **options: Any) -> delete_engine.DeleteTxnResult:
    holder = store.holder()

    def go(conn: Any) -> delete_engine.DeleteTxnResult:
        result = delete_engine.execute_delete_in_txn(conn, ids, now=time.time(), **options)
        if result.deleted:
            conn.after_commit(lambda: delete_engine.post_commit_purge(holder, result))
        return result
    return holder.write(go)


# ------------------------------------------------------------------ the engine: closure, guards, refusals


def test_delete_takes_the_session_its_delegates_and_detaches_other_children(store: Any, tmp_path: Path):
    seed_conversation(store, "root", exchanges=1)
    child(store, "root", "deleg", SessionLineageKind.DELEGATE)
    child(store, "deleg", "deleg-2", SessionLineageKind.DELEGATE)
    child(store, "root", "branch", SessionLineageKind.BRANCH)
    removed = store.sessions.delete(sid("root"), media_root=str(tmp_path))
    assert removed == ("root", "deleg", "deleg-2")
    assert not any(exists(store, s) for s in removed) and exists(store, "branch")
    assert raw(store, "SELECT kind, from_session_id FROM links WHERE session_id = 'branch'") == [("branch", None)]
    assert store.sessions.get(sid("branch")).parent_session_id is None
    assert all(retired(store, s) == 0 for s in removed)                       # a user delete's fence never expires
    assert raw(store, "SELECT COUNT(*) FROM messages WHERE session_id = 'root'") == [(0,)]


def test_a_live_lease_refuses_a_guarded_delete_and_an_expired_one_does_not(store: Any, tmp_path: Path):
    create(store, "a")
    lease(store, "a", expires=time.time() + 60)
    with pytest.raises(SessionWriteGuarded):
        store.sessions.delete(sid("a"), refuse_guarded=True, media_root=str(tmp_path))
    assert exists(store, "a")
    lease(store, "a", expires=time.time() - 1)
    assert store.sessions.delete(sid("a"), refuse_guarded=True, media_root=str(tmp_path)) == ("a",)


def test_live_ledger_work_refuses_the_whole_batch_unknown_first(store: Any, tmp_path: Path):
    for name in ("a", "b", "c"):
        create(store, name)
    turn(store, "b", "queued")
    with pytest.raises(AuthorityRefusal) as busy:
        store.sessions.delete_many([sid("a"), sid("b")], media_root=str(tmp_path))
    assert "session_busy" in str(busy.value)
    turn(store, "c", "unknown")
    with pytest.raises(UnknownExecution):
        store.sessions.delete_many([sid("a"), sid("b"), sid("c")], media_root=str(tmp_path))
    assert all(exists(store, s) for s in ("a", "b", "c"))


def test_skip_guarded_keeps_roots_whose_closure_holds_a_lease_or_live_turn(store: Any, tmp_path: Path):
    for name in ("a", "b", "c"):
        create(store, name)
    child(store, "b", "b-deleg", SessionLineageKind.DELEGATE)
    lease(store, "b-deleg", expires=time.time() + 60)                   # guarded through the delegate cascade
    turn(store, "c", "started")                                           # live ledger work counts as guarded
    outcome = store.sessions.delete_many([sid("a"), sid("b"), sid("c")], skip_guarded=True, media_root=str(tmp_path))
    assert (outcome.deleted, outcome.skipped_guarded, outcome.removed_ids) == (1, ("b", "c"), ("a",))
    assert exists(store, "b") and exists(store, "b-deleg") and exists(store, "c")


def test_keep_pinned_refuses_a_pinned_root(store: Any):
    create(store, "p")
    pin(store, "p")
    result = run_engine(store, ["p"], keep_pinned=True)
    assert result.refusal == "session_pinned" and result.pinned == ("p",) and not result.deleted
    assert exists(store, "p")


def test_expected_ids_and_display_delete_nothing_when_they_no_longer_hold(store: Any, tmp_path: Path):
    seed_conversation(store, "a", exchanges=1)
    assert store.sessions.delete(sid("a"), expected_ids=[sid("a"), sid("x")], media_root=str(tmp_path)) == ()
    rows = [r.as_wire_row() for r in store.messages.read_transcript(sid("a"), TranscriptRead(view=TranscriptView.DISPLAY))]
    assert store.sessions.delete(sid("a"), expected_display={sid("a"): rows[:-1]}, media_root=str(tmp_path)) == ()
    assert exists(store, "a")
    assert store.sessions.delete(sid("a"), expected_ids=[sid("a")], expected_display={sid("a"): rows},
                                 media_root=str(tmp_path)) == ("a",)


def test_the_chain_variant_takes_the_compression_chain_both_ways(store: Any, tmp_path: Path):
    create(store, "c1")
    end(store, "c1", reason="compression")
    child(store, "c1", "c2", SessionLineageKind.NONE)
    end(store, "c2", reason="compression")
    child(store, "c2", "c3", SessionLineageKind.NONE)
    outcome = store.sessions.delete_many([sid("c2")], include_compression_chain=True, media_root=str(tmp_path))
    assert outcome.deleted == 1 and set(outcome.removed_ids) == {"c1", "c2", "c3"}
    assert not any(exists(store, s) for s in ("c1", "c2", "c3"))


def test_retirement_tombstones_turns_and_records_media_and_archives(store: Any, tmp_path: Path):
    seed_conversation(store, "a", exchanges=1)
    store.messages.append_batch(sid("a"), [NewMessage("tool", "see ~/.hermes/cache/spillover/big_1.txt",
                                                      tool_call_id="c1", tool_name="terminal")])
    payload = {"attachments_v1": {"media": [{"path": "/m/one.png"}]}, "api_turn_v1": {"media": [{"path": "/m/two.png"}]}}
    tid = turn(store, "a", "terminal", payload=payload, outcome="completed",
               result=json.dumps({"result": {"final_response": "hi", "messages": [{"role": "user"}], "tools": [1]}}))
    store.sessions.delete(sid("a"), media_root=str(tmp_path))
    (tomb,) = raw(store, "SELECT session_id, request_id, digest, result_json FROM receipts WHERE key = ?",
                  (f"turn_tombstone:{tid}",))
    assert tomb[:3] == ("a", f"req-{tid}", "digest")
    stored = json.loads(json.loads(tomb[3])["result_text"])
    assert stored["result"] == {"final_response": "hi", "messages": []}
    media = sorted(json.loads(r[0])["path"] for r in raw(store, "SELECT result_json FROM receipts WHERE kind = 'retired_media'"))
    assert media == ["/m/one.png", "/m/two.png"]
    assert raw(store, "SELECT key FROM receipts WHERE kind = 'retired_spillover'") == [("retired_spillover:big_1.txt",)]
    assert raw(store, "SELECT COUNT(*) FROM turns") == [(0,)]


def test_post_commit_purge_queues_docids_and_keeps_search_doc(store: Any, tmp_path: Path):
    seed_conversation(store, "a", exchanges=1)
    ids = [r[0] for r in raw(store, "SELECT id FROM messages WHERE session_id = 'a' AND kind = 'message'")]
    fed = ids[0]

    def seed(conn: Any) -> None:
        conn.execute("INSERT INTO search_doc(docid, message_id, session_id, seq, ts, flags) VALUES (?, ?, 'a', 1, 0, 0)",
                     (fed, fed))
        conn.execute("INSERT INTO session_rollup(session_id, head_seq, live_count, tool_call_count, last_activity_at) "
                     "VALUES ('a', 1, 1, 0, 0)")
    store.holder().write(seed, file="projections")
    store.sessions.delete(sid("a"), media_root=str(tmp_path))
    with store.holder().read() as conn:
        queued = sorted(r[0] for r in conn.execute("SELECT docid FROM pj.search_purge"))
        assert conn.execute("SELECT COUNT(*) FROM pj.search_doc").fetchone()[0] == 1          # never deleted here
        assert conn.execute("SELECT COUNT(*) FROM pj.session_rollup").fetchone()[0] == 0
    assert set(ids) <= set(queued)


# ------------------------------------------------------------------ if_empty, empty, stale_open

def test_delete_if_empty_only_takes_an_untitled_messageless_childless_unleased_row(store: Any, tmp_path: Path):
    create(store, "e")
    create(store, "full")
    store.messages.append_batch(sid("full"), [NewMessage("user", "hi")])
    create(store, "parent")
    child(store, "parent", "kid", SessionLineageKind.BRANCH)
    create(store, "leased")
    lease(store, "leased", expires=time.time() + 60)
    root = str(tmp_path)
    assert [store.sessions.delete_if_empty(sid(s), media_root=root) for s in ("full", "parent", "leased")] == [(), (), ()]
    assert store.sessions.delete_if_empty(sid("e"), media_root=root) == ("e",)
    assert retired(store, "e") == 1                                       # an expiring retirement


def test_delete_empty_orphans_children_spares_pinned_tails_and_busy_rows(store: Any, tmp_path: Path):
    create(store, "empty-parent")
    end(store, "empty-parent")
    child(store, "empty-parent", "deleg", SessionLineageKind.DELEGATE)
    create(store, "pinned-root")
    pin(store, "pinned-root")
    end(store, "pinned-root", reason="compression")
    child(store, "pinned-root", "tail", SessionLineageKind.NONE)
    end(store, "tail")
    create(store, "busy")
    end(store, "busy")
    turn(store, "busy", "queued")
    create(store, "archived")
    end(store, "archived")
    pin(store, "archived", archived="user")
    removed = store.sessions.delete_empty(media_root=str(tmp_path))
    assert removed == ("empty-parent",)
    assert exists(store, "deleg") and store.sessions.get(sid("deleg")).parent_session_id is None
    assert all(exists(store, s) for s in ("pinned-root", "tail", "busy", "archived"))
    assert retired(store, "empty-parent") == 1


def test_prune_stale_open_empty_sweeps_old_fire_rows_only(store: Any, tmp_path: Path):
    old = time.time() - STALE_OPEN_EMPTY_MIN_AGE.total_seconds() - 60
    for name, source in (("cron-old", "cron"), ("cli-old", "cli"), ("cron-new", "cron"), ("cron-leased", "cron"),
                         ("cron-pinned", "cron"), ("cron-full", "cron")):
        create(store, name, source)
        if name != "cron-new":
            age(store, name, old)
    lease(store, "cron-leased", expires=time.time() + 60)
    pin(store, "cron-pinned")
    store.messages.append_batch(sid("cron-full"), [NewMessage("user", "hi")])
    removed = store.maintenance.prune_stale_open_empty_sessions(media_root=str(tmp_path))
    assert removed == ("cron-old",)
    assert retired(store, "cron-old") == 1


# ------------------------------------------------------------------ maintenance: prune, ghosts, orphans, archive


def test_prune_sessions_selects_ended_old_rows_keeps_ancestors_and_detaches(store: Any, tmp_path: Path):
    long_ago = time.time() - 200 * DAY
    for name in ("old", "recent", "open-old"):
        create(store, name)
    end(store, "old", at=long_ago, started=long_ago)
    end(store, "recent")
    age(store, "open-old", long_ago)
    create(store, "anc")
    end(store, "anc", at=long_ago, reason="compression", started=long_ago)
    child(store, "anc", "cont", SessionLineageKind.NONE)                  # an open continuation keeps its ancestor
    child(store, "old", "kid", SessionLineageKind.DELEGATE)               # a prune never cascades
    with pytest.raises(ValueError):
        store.maintenance.prune_sessions(90, criteria=PruneCriteria(include_open=True), media_root=str(tmp_path))
    with pytest.raises(ValueError):
        store.maintenance.prune_sessions(-1, media_root=str(tmp_path))
    assert {c.session_id for c in store.maintenance.list_prune_candidates(90)} == {"anc", "old"}
    assert [c.session_id for c in store.maintenance.list_prune_candidates(90, whole_lineages=True)] == ["old"]
    assert store.maintenance.count_prune_matches(90) == 2
    assert store.maintenance.count_open_prune_matches(90) == 1
    result = store.maintenance.prune_sessions(90, media_root=str(tmp_path))
    assert (result.count, result.deleted_ids) == (1, ("old",))
    assert exists(store, "kid") and exists(store, "anc") and retired(store, "old") == 1


def test_prune_rechecks_counts_in_its_write(store: Any, tmp_path: Path):
    """A row that gained a message after it was ended is not pruned under ``max_messages=0``: the destructive call
    rechecks the count in its own write (the plain-session half of the folded-session case the SC9 close deleted)."""
    long_ago = time.time() - 200 * DAY
    create(store, "was-empty")
    end(store, "was-empty", at=long_ago, started=long_ago)
    store.messages.append_batch(sid("was-empty"), [NewMessage("user", "late", timestamp=long_ago)])
    assert store.maintenance.prune_sessions(90, criteria=PruneCriteria(max_messages=0),
                                           media_root=str(tmp_path)).deleted_ids == ()
    assert exists(store, "was-empty")


def test_prune_filters_on_counts_and_pins(store: Any, tmp_path: Path):
    long_ago = time.time() - 200 * DAY
    create(store, "talky")
    store.messages.append_batch(sid("talky"), [NewMessage("user", "hi", timestamp=long_ago),
                                               NewMessage("assistant", "yo", timestamp=long_ago)])
    for name in ("talky", "quiet", "kept"):
        if name != "talky":
            create(store, name)
        end(store, name, at=long_ago, started=long_ago)
    pin(store, "kept")
    assert {c.session_id for c in store.maintenance.list_prune_candidates(
        90, criteria=PruneCriteria(min_messages=1))} == {"talky"}
    assert store.maintenance.count_prune_matches(90, pinned_only=True) == 1
    assert {c.session_id for c in store.maintenance.list_prune_candidates(
        90, criteria=PruneCriteria(include_pinned=True))} == {"talky", "quiet", "kept"}
    estimate = store.maintenance.prune_reclaim_estimate(90, criteria=PruneCriteria(min_messages=1))
    assert estimate.prunable == 1 and estimate.total == 3 and 0 < estimate.prunable_bytes <= estimate.total_bytes
    store.messages.append_batch(sid("talky"), [NewMessage("assistant", "x" * 70_000, timestamp=long_ago)])
    spilled = store.maintenance.prune_reclaim_estimate(90, criteria=PruneCriteria(min_messages=1))
    assert spilled.prunable_bytes >= estimate.prunable_bytes + 70_000          # the spilled body counts whole


def test_prune_skips_live_ledger_rows_and_guarded_rows_on_request(store: Any, tmp_path: Path):
    long_ago = time.time() - 200 * DAY
    for name in ("busy", "leased", "free"):
        create(store, name)
        end(store, name, at=long_ago, started=long_ago)
    turn(store, "busy", "queued")
    lease(store, "leased", expires=time.time() + 60)
    result = store.maintenance.prune_sessions(90, exclude_active_write_guards=True, media_root=str(tmp_path))
    assert result.deleted_ids == ("free",)
    assert exists(store, "busy") and exists(store, "leased")


def test_ghost_prune_takes_old_empty_untitled_tui_rows(store: Any, tmp_path: Path):
    old = time.time() - 2 * DAY
    for name, source in (("ghost", "tui"), ("cli-ghost", "cli"), ("young", "tui"), ("said", "tui")):
        create(store, name, source)
        end(store, name, started=None if name == "young" else old)
    store.messages.append_batch(sid("said"), [NewMessage("user", "hi")])
    assert store.maintenance.prune_empty_ghost_sessions(media_root=str(tmp_path)) == ("ghost",)


def test_orphan_sweep_ends_idle_open_rows_and_respects_guards_and_heartbeats(store: Any):
    old = time.time() - 3600
    for name in ("idle", "leased", "excluded", "owned", "cli-row"):
        create(store, name, "cli" if name == "cli-row" else "tui")
        age(store, name, old)
    lease(store, "leased", expires=time.time() + 60)
    swept = store.maintenance.sweep_orphaned_sessions(max_idle_seconds=60, exclude_ids=("excluded",),
                                                      respect_gateway_heartbeats=False)
    assert set(swept) == {"idle", "owned"}
    assert raw(store, "SELECT end_reason FROM sessions WHERE id = 'idle'") == [(ORPHAN_REAP_END_REASON,)]
    create(store, "fresh-owned", "tui")
    age(store, "fresh-owned", old)
    store.maintenance.register_backend_heartbeat(backend_id="b1", pid=1, started_at=old - 10)
    assert store.maintenance.sweep_orphaned_sessions(max_idle_seconds=60, exclude_ids=("excluded",)) == ()
    assert store.maintenance.clear_backend_heartbeat("b1") and not store.maintenance.clear_backend_heartbeat("b1")
    assert store.maintenance.sweep_orphaned_sessions(max_idle_seconds=60, exclude_ids=("excluded",)) == ("fresh-owned",)
    assert store.maintenance.sweep_orphaned_sessions(max_idle_seconds=0) == ()


def test_idle_archive_candidates_and_auto_archive_keep_user_provenance(store: Any):
    long_ago = time.time() - 40 * DAY
    for name in ("idle", "pinned", "fresh"):
        create(store, name)
        if name != "fresh":
            age(store, name, long_ago)
    pin(store, "pinned")
    assert store.maintenance.list_idle_archive_candidates(30) == ("idle",)
    assert store.maintenance.list_idle_archive_candidates(-1) == ()
    assert store.maintenance.auto_archive_lineage(sid("idle"))
    assert not store.maintenance.auto_archive_lineage(sid("nope"))
    record = store.sessions.get(sid("idle"))
    assert record.archived and record.auto_archived
    store.sessions.set_archived(sid("fresh"), True)
    store.maintenance.auto_archive_lineage(sid("fresh"))
    assert not store.sessions.get(sid("fresh")).auto_archived              # a deliberate archive keeps its provenance


def _activity(store: Any, session_id: str, at: float) -> None:
    write(store, "INSERT INTO session_runtime(session_id, activity_at, updated_at) VALUES (?1, ?2, 0) "
                 "ON CONFLICT(session_id) DO UPDATE SET activity_at = excluded.activity_at", (session_id, at))


def _seed_selection_store(store: Any) -> float:
    """A store whose rows exercise every recency source the count and archive selection reads: no runtime row, an
    activity stamp on either side of the cutoffs or outside the trust window, a rollup row with a newer tail past its
    head, pinned compression chains (one pinned root itself recent), archived, hidden bot-chat and
    orphan-reaped rows, open rows. Returns now."""
    now = time.time()
    old, older, recent = now - 60 * DAY, now - 200 * DAY, now - 2 * DAY
    for name, source in (("bare", "cli"), ("tail-new", "telegram"), ("tail-old", "telegram"), ("act-new", "cli"),
                         ("act-old", "cli"), ("act-corrupt", "cli"), ("seg", "cli"), ("pin-root", "cli"),
                         ("pin-recent", "cli"), ("archived", "cli"), ("bot", "telegram"), ("reaped", "tui"),
                         ("open-old", "tui"), ("open-new", "tui")):
        create(store, name, source, user_id="u1" if source == "telegram" else None,
               chat_id="c1" if name == "tail-new" else None)
    for name in ("tail-new", "tail-old", "act-new", "act-old", "act-corrupt", "seg"):
        store.messages.append_batch(sid(name), [NewMessage("user", "hi", timestamp=older),
                                                NewMessage("assistant", "yo", timestamp=older)])
    store.messages.append_batch(sid("seg"), [NewMessage("user", "after the fold", timestamp=old)])
    rollup.fold_now(store.holder())                                         # rollup rows, heads at the current tails
    store.messages.append_batch(sid("tail-new"), [NewMessage("user", "back again", timestamp=recent)])
    store.messages.append_batch(sid("tail-old"), [NewMessage("user", "still old", timestamp=old)])
    _activity(store, "act-new", recent)
    _activity(store, "act-old", older)
    _activity(store, "act-corrupt", 5_000_000_000.0)                        # outside the trust window: ignored
    for name in ("bare", "tail-new", "tail-old", "act-new", "act-old", "act-corrupt", "seg", "archived", "bot"):
        end(store, name, at=older, started=older)
    end(store, "pin-root", at=older, reason="compression", started=older)
    child(store, "pin-root", "pin-cont", SessionLineageKind.NONE)
    end(store, "pin-cont", at=older, started=older)
    end(store, "pin-recent", at=recent, reason="compression", started=older)
    child(store, "pin-recent", "pin-recent-cont", SessionLineageKind.NONE)
    end(store, "pin-recent-cont", at=older, started=older)
    for name in ("pin-root", "pin-recent"):
        pin(store, name)
    _activity(store, "pin-recent", recent)
    pin(store, "archived", archived="user")
    write(store, "UPDATE sessions SET title = ?1 WHERE id = 'bot'", (CANONICAL_BOT_CHAT_TITLE,))
    pin(store, "bot")
    write(store, "UPDATE session_views SET hidden = 1, pinned = 0 WHERE session_id = 'bot'")
    end(store, "reaped", at=recent, reason=ORPHAN_REAP_END_REASON, started=older)
    age(store, "open-old", older)
    return now


def test_the_narrow_selection_matches_the_full_graph_selection(store: Any):
    """``count_prune_matches``, ``count_open_prune_matches`` and ``list_idle_archive_candidates`` read the narrow
    selection; each must name exactly the rows the full session graph's selection names."""
    now = _seed_selection_store(store)
    cutoffs = (now - 1 * DAY, now - 30 * DAY, now - 90 * DAY, now - 400 * DAY, now + DAY)
    criteria = [PruneCriteria(), PruneCriteria(include_pinned=True), PruneCriteria(min_messages=1),
                PruneCriteria(max_messages=0), PruneCriteria(user_id="u1"), PruneCriteria(chat_id="c1"),
                PruneCriteria(lineage_tips_only=True), PruneCriteria(archived=False), PruneCriteria(archived=True),
                PruneCriteria(end_reason=ORPHAN_REAP_END_REASON), PruneCriteria(title_like="bot")]
    cases = [(c, before) for c in criteria for before in cutoffs]
    cases += [(PruneCriteria(), None), (PruneCriteria(started_before=now - 30 * DAY), None),
              (PruneCriteria(last_active_after=now - 90 * DAY), now - 1 * DAY),
              (PruneCriteria(last_active_after=now - 400 * DAY, include_pinned=True), now - 30 * DAY)]
    hows: list[dict[str, Any]] = [{}, {"pinned_only": True}, {"ended": False}, {"ended": None}]
    matched = 0
    for base, before in cases:
        crit = dataclasses.replace(base, last_active_before=before)
        for source in (None, "telegram"):
            found = {}
            for k, how in enumerate(hows):
                with store.holder().read(snapshot=True) as conn:
                    want = {n.id for n in maintenance.select(Graph(conn), maintenance._Facts(conn), None, source,
                                                             crit, **how)}
                    resolved, narrow, cutoff = maintenance._narrow(None, crit)
                    assert narrow and cutoff == before
                    got = {n.id for n in maintenance.select(maintenance._Selection(conn, cutoff),
                                                            maintenance._Facts(conn), None, source, resolved, **how)}
                assert got == want, (crit, source, how)
                found[k] = len(want)
                matched += len(want)
            assert store.maintenance.count_prune_matches(None, source, criteria=crit) == found[0]
            assert store.maintenance.count_prune_matches(None, source, criteria=crit, pinned_only=True) == found[1]
            assert store.maintenance.count_open_prune_matches(None, source, criteria=crit) == found[2]
    assert matched > 100                                                    # the matrix matches rows, not only none
    for days in (1, 30, 90, 400):
        cutoff = now - days * DAY
        with store.holder().read(snapshot=True) as conn:
            graph = Graph(conn)
            kept = maintenance.pinned_kept(graph)
            want = sorted((n for n in graph.values()
                           if not n.archived and n.end_reason != "compression" and n.id not in kept
                           and not (n["hidden"] and (n["title"] or "") == CANONICAL_BOT_CHAT_TITLE)
                           and (at := n.last_active()) is not None and at < cutoff), key=lambda n: n.started)
        assert store.maintenance.list_idle_archive_candidates(days) == tuple(n.id for n in want), days
    assert "pin-recent-cont" not in store.maintenance.list_idle_archive_candidates(30)   # a recent pin keeps its chain
    assert {"tail-old", "bare"} <= set(store.maintenance.list_idle_archive_candidates(30))
    assert "tail-new" not in store.maintenance.list_idle_archive_candidates(30)          # its tail is past the head


def test_idle_archive_rows_match_the_full_graph_with_and_without_pins(store: Any):
    """``list_idle_archive_candidates`` filters in SQL (``maintenance.idle_archive_rows``): with pins kept or not, a
    pinned session, and rows sharing a start, it names exactly the rows
    the full session graph names, in the same order."""
    now = _seed_selection_store(store)
    store.messages.append_batch(sid("seg"), [NewMessage("user", "second fold", timestamp=now - 50 * DAY)])
    store.messages.append_batch(sid("seg"), [NewMessage("user", "after it", timestamp=now - 45 * DAY)])
    for name in ("pinned-folded", "tie-a", "tie-b"):
        create(store, name)
        end(store, name, at=now - 70 * DAY, started=now - 80 * DAY)
    store.messages.append_batch(sid("pinned-folded"), [NewMessage("user", "hi", timestamp=now - 80 * DAY)])
    pin(store, "pinned-folded")
    for days in (1, 30, 90, 400):
        cutoff = now - days * DAY
        for exclude_pinned in (True, False):
            with store.holder().read(snapshot=True) as conn:
                graph = Graph(conn)
                kept = maintenance.pinned_kept(graph) if exclude_pinned else set()
                want = sorted((n for n in graph.values()
                               if not n.archived and n.end_reason != "compression" and n.id not in kept
                               and not (n["hidden"] and (n["title"] or "") == CANONICAL_BOT_CHAT_TITLE)
                               and (at := n.last_active()) is not None and at < cutoff), key=lambda n: n.started)
            got = store.maintenance.list_idle_archive_candidates(days, exclude_pinned=exclude_pinned)
            assert got == tuple(n.id for n in want), (days, exclude_pinned)
    assert "pinned-folded" not in store.maintenance.list_idle_archive_candidates(30)     # a pin keeps the row
    assert "pinned-folded" in store.maintenance.list_idle_archive_candidates(30, exclude_pinned=False)


def test_a_workspace_filter_counts_through_the_full_graph(store: Any):
    """A filter on the workspace prefix (cwd, model, branch) is no cell of the narrow selection: it reads the catalog."""
    for workspace in ({"cwd_prefix": "/tmp"}, {"model_like": "gpt"}, {"branch_like": "main"}):
        assert not maintenance._narrow(30, PruneCriteria(**workspace))[1]
    resolved, narrow, cutoff = maintenance._narrow(30, PruneCriteria())
    assert narrow and cutoff is not None and cutoff == resolved.last_active_before < time.time() - 29 * DAY
    assert maintenance._narrow(None, PruneCriteria(started_before=1.0))[1:] == (True, None)
    with pytest.raises(ValueError):
        maintenance._narrow(-1, PruneCriteria())


# ------------------------------------------------------------------ settled-result compaction


def test_compact_settled_results_ages_from_the_first_call_and_skips_steering(store: Any, monkeypatch):
    create(store, "a")
    create(store, "b")
    body = json.dumps({"result": {"final_response": "ok", "messages": [{"role": "user", "content": "x"}]}})
    first = turn(store, "a", "terminal", turn_id="t1", result=body, outcome="completed",
                 settled=time.time() - 30 * DAY)                       # settled long ago: still ages from the 1st call
    turn(store, "b", "terminal", turn_id="t1-steer", result=body, outcome=STEERING)
    turn(store, "b", "queued", turn_id="t-live")
    assert store.maintenance.compact_settled_results() == 0          # the first call only marks
    marks = json.loads(raw(store, "SELECT value FROM state_meta WHERE key = 'housekeeping.settled_compact_marks.v1'")[0][0])
    assert set(marks["marks"]) == {first}
    assert store.maintenance.compact_settled_results() == 0          # nothing aged yet: no write
    clock = time.time() + RETRY_HORIZON_S + 60
    monkeypatch.setattr(maintenance.time, "time", lambda: clock)
    assert store.maintenance.compact_settled_results() == 1
    (text,) = raw(store, "SELECT result_text FROM turns WHERE id = 't1'")[0]
    assert json.loads(text)["result"] == {"final_response": "ok", "messages": []}
    (steer,) = raw(store, "SELECT result_text FROM turns WHERE id = 't1-steer'")[0]
    assert steer == body
    assert store.maintenance.compact_settled_results() == 0
    clock += RETRY_HORIZON_S + 60
    assert [store.maintenance.compact_settled_results() for _ in range(2)] == [0, 0]   # a compacted turn stays done


def test_compaction_reads_no_body_past_its_character_budget(store: Any, monkeypatch):
    create(store, "a")
    body = json.dumps({"result": {"final_response": "ok", "messages": [{"role": "user", "content": "x" * 500}]}})
    for k in range(3):
        turn(store, "a", "terminal", turn_id=f"big-{k}", result=body, outcome="completed")
    assert store.maintenance.compact_settled_results() == 0
    monkeypatch.setattr(maintenance, "_COMPACT_MAX_CHARS", 100)
    clock = time.time() + RETRY_HORIZON_S + 60
    monkeypatch.setattr(maintenance.time, "time", lambda: clock)
    loaded: list[int] = []
    real = maintenance.delete_engine.compact_result
    monkeypatch.setattr(maintenance.delete_engine, "compact_result", lambda text: loaded.append(1) or real(text))
    assert [store.maintenance.compact_settled_results() for _ in range(4)] == [1, 1, 1, 0]
    assert len(loaded) == 3


# ------------------------------------------------------------------ portability


def test_export_import_round_trip_keeps_rows_flags_inactive_rows_and_parents(store: Any, tmp_path: Path):
    seed_conversation(store, "src", exchanges=2)
    pin(store, "src")
    child(store, "src", "src-kid", SessionLineageKind.BRANCH)
    exported = store.maintenance.export_session(sid("src"), include_inactive=True)
    assert exported is not None and exported.session.id == "src" and exported.session.pinned == 1
    assert store.maintenance.assert_export_safe(sid("src"), 100) == len(exported.messages)
    kid = store.maintenance.export_session(sid("src-kid"))
    payload = [dict(exported.session.as_dict(), messages=[m.as_wire_row() for m in exported.messages]),
               dict(kid.session.as_dict(), messages=[])]
    payload[0]["messages"][0]["active"] = 0
    store.sessions.delete(sid("src"), media_root=str(tmp_path))
    store.sessions.delete(sid("src-kid"), media_root=str(tmp_path))
    refused = store.maintenance.import_sessions(payload)
    assert not refused.ok and "was deleted here" in refused.errors[0]
    for p in payload:
        p["id"] = "re-" + p["id"]
    payload[1]["parent_session_id"] = "re-src"
    payload[1]["model_config"] = json.dumps({"_branched_from": "re-src"})
    result = store.maintenance.import_sessions(payload)
    assert result.ok and result.imported_ids == ("re-src", "re-src-kid") and result.detached == 0
    assert store.maintenance.import_sessions(payload).skipped_ids == ("re-src", "re-src-kid")
    again = store.maintenance.export_session(sid("re-src"), include_inactive=True)
    assert [m.as_wire_row()["content"] for m in again.messages] == [m.as_wire_row()["content"] for m in exported.messages]
    assert len(store.messages.read_transcript(sid("re-src"))) == len(exported.messages) - 1
    assert again.session.pinned == 1 and again.session.started_at == exported.session.started_at
    assert store.sessions.get(sid("re-src-kid")).parent_session_id == "re-src"


def test_import_keeps_an_epoch_zero_timestamp(store: Any):
    result = store.maintenance.import_sessions([{"id": "z", "messages": [{"role": "user", "content": "hi", "timestamp": 0}]}])
    assert result.ok
    assert [m.timestamp for m in store.messages.read_transcript(sid("z"))] == [0.0]


def test_import_validates_everything_before_writing(store: Any):
    bad = [{"id": "ok", "messages": []}, {"id": "ok"}, {"id": "x", "messages": [{"role": ""}]},
           {"id": "y", "started_at": "never"}, "nope"]
    result = store.maintenance.import_sessions(bad)
    assert not result.ok and [e["index"] for e in result.errors] == [1, 2, 3, 4]
    assert not exists(store, "ok")
    with pytest.raises(ValueError):
        store.maintenance.import_sessions([{"id": str(n)} for n in range(501)])
    orphan = store.maintenance.import_sessions([{"id": "orphan", "parent_session_id": "missing"}])
    assert orphan.ok and orphan.detached == 1


def test_project_membership_uses_the_injected_check(store: Any, monkeypatch):
    seen = []
    monkeypatch.setattr(_portability, "_project_check", [lambda home, pid: seen.append(pid) or pid == "live"])
    store.maintenance.import_sessions([{"id": "p1", "project_id": "live"}, {"id": "p2", "project_id": "gone"},
                                       {"id": "p3", "project_id": ""}])
    assert raw(store, "SELECT session_id, project_id FROM session_views ORDER BY session_id") == [
        ("p1", "live"), ("p3", "")]
    assert sorted(seen) == ["gone", "live"]


def test_foreign_import_adopts_once_and_suffixes_a_taken_title(store: Any):
    create(store, "holder")
    store.sessions.set_title(sid("holder"), "Snapshot")
    origin = ForeignOrigin(tool="claude", path="/tmp/s.jsonl", foreign_session_id="f-1")
    first = store.maintenance.import_foreign_history(origin, [ForeignTurn("user", "hi"), ForeignTurn("assistant", "yo")],
                                                     title="Snapshot", cwd="/w", profile="default")
    assert not first.already_imported
    again = store.maintenance.import_foreign_history(origin, [], title="Snapshot", cwd=None, profile="default")
    assert again == type(first)(session_id=first.session_id, already_imported=True)
    assert store.maintenance.find_foreign_import(origin) == first.session_id
    record = store.sessions.get(first.session_id)
    assert record.title == f"Snapshot ({first.session_id[-12:]})" and record.source == "claude"
    assert record.origin == {"imported_from": origin.as_dict()} and record.profile_name == "default"
    assert [m.content for m in store.messages.read_transcript(first.session_id)] == ["hi", "yo"]


def test_export_lineage_and_all(store: Any):
    create(store, "l1")
    end(store, "l1", reason="compression")
    child(store, "l1", "l2", SessionLineageKind.NONE)
    lineage = store.maintenance.export_session_lineage(sid("l2"))
    assert lineage.lineage_session_ids == ("l1", "l2")
    assert store.maintenance.export_session_lineage(sid("missing")) is None
    assert {e.session.id for e in store.maintenance.export_all()} == {"l1", "l2"}
    assert store.maintenance.export_all(source="nope") == ()


def test_a_prune_removes_the_prompt_tools_and_folder_only_its_sessions_used(store: Any, tmp_path: Path):
    old = time.time() - 200 * DAY
    for name, prompt, tools, cwd in (("gone", "unique prompt", "old_tool", "/work/gone"),
                                     ("other", "shared prompt", "shared_tool", "/work/other"),
                                     ("kept", "shared prompt", "shared_tool", "/work/kept")):
        create(store, name, system_prompt=prompt, cwd=cwd)
        store.sessions.update_tool_pin(sid(name), [{"name": tools}])
        if name != "kept":
            end(store, name, at=old, started=old)
    assert set(store.maintenance.prune_sessions(90, media_root=str(tmp_path)).deleted_ids) == {"gone", "other"}
    assert raw(store, "SELECT system_prompt FROM prefix_prompts") == [("shared prompt",)]
    assert [json.loads(text) for text, in raw(store, "SELECT tools_json FROM prefix_tools")] == [[{"name": "shared_tool"}]]
    assert {cwd for cwd, in raw(store, "SELECT cwd FROM prefixes")} == {"/work/kept"}
    assert store.sessions.get(sid("kept")).system_prompt == "shared prompt"
    assert raw(store, "PRAGMA foreign_key_check") == []


def _shown(store: Any, name: str) -> list[Any]:
    return [m.content for m in store.messages.read_transcript(sid(name), TranscriptRead(view=TranscriptView.DISPLAY))]


def _exported(store: Any, name: str) -> dict[str, Any]:
    from hermes_cli.session_export import to_legacy_export_dict

    return json.loads(json.dumps(to_legacy_export_dict(
        store.maintenance.export_session(sid(name), include_inactive=True))))


def _reimport(store: Any, name: str) -> str:
    result = store.maintenance.import_sessions([{**_exported(store, name), "id": f"{name}-again"}])
    assert result.ok and result.imported == 1
    return f"{name}-again"


def test_a_compacted_chat_shows_each_message_once_after_an_import(store: Any):
    from persistence.conversation.messages import Watermark

    create(store, "chat")
    at = time.time() - DAY
    store.messages.append_batch(sid("chat"), [
        NewMessage(role, f"{role} {k}", timestamp=at + 2 * k + (role == "assistant"))
        for k in range(1, 6) for role in ("user", "assistant")])
    for round_ in (1, 2):                                     # the kept head is archived again by the second one
        rows = store.messages.read_transcript(sid("chat"))
        kept = [NewMessage(r.role, r.content, timestamp=r.timestamp, message_uid=r.message_uid) for r in rows]
        store.messages.compact(sid("chat"), [*kept[:2], NewMessage("user", f"SUMMARY {round_}", compressed_summary=True),
                                             *kept[-2:]], watermark=Watermark(rows[-1].id), carried_tail_count=2)
    before, live = _shown(store, "chat"), [m.content for m in store.messages.read_transcript(sid("chat"))]
    assert before[:2] == ["user 1", "assistant 1"] and before.count("user 1") == 1
    again = _reimport(store, "chat")
    assert _shown(store, again) == before
    assert [m.content for m in store.messages.read_transcript(sid(again))] == live
    assert _shown(store, _reimport(store, again)) == before


@pytest.mark.parametrize("twice", [False, True], ids=["compacted once", "compacted twice"])
@pytest.mark.parametrize("where", ["on the summary", "on the summary after a kept head", "in its own row"])
def test_a_question_restated_by_a_compaction_keeps_its_own_words_after_an_import(store: Any, where: str, twice: bool):
    from persistence.conversation.messages import Watermark
    from session_rules.turns import (
        _INFLIGHT_TASK_REPLAY_HEADER, _SUMMARY_END_MARKER, INFLIGHT_TASK_RESTATEMENT, SUMMARY_PREFIX,
    )

    question, chat = "refactor the parser please", sid("cut")
    create(store, "cut")
    store.messages.append_batch(chat, [NewMessage("user", "old question"), NewMessage("assistant", "old answer"),
                                       NewMessage("user", question)])
    for round_ in range(2 if twice else 1):               # the turn goes on, and is compacted again while it is open
        call = {"id": f"c{round_}", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
        store.messages.append_batch(chat, [
            NewMessage("assistant", f"working {round_}", tool_calls=(call,)),
            NewMessage("tool", f"output {round_}", tool_call_id=f"c{round_}", tool_name="terminal")])
        rows = store.messages.read_transcript(chat)
        if round_ == 0:
            asked, head = rows[2], rows[:2] if where.endswith("head") else []
        kept = [NewMessage(r.role, r.content, timestamp=r.timestamp, message_uid=r.message_uid) for r in head]
        restated = f"{_INFLIGHT_TASK_REPLAY_HEADER}\n{question}"
        summary = f"{SUMMARY_PREFIX}\nEarlier work {round_}.\n\n{_SUMMARY_END_MARKER}"
        if where == "in its own row":
            frame = [NewMessage("assistant", summary, compressed_summary=True),
                     NewMessage("user", restated, message_uid=asked.message_uid,
                                display_metadata={INFLIGHT_TASK_RESTATEMENT: True})]
        else:
            frame = [NewMessage("user", f"{summary}\n\n{restated}", compressed_summary=True,
                                absorbed_message_uids=(asked.message_uid,))]
        store.messages.compact(chat, [*kept, *frame], watermark=Watermark(rows[-1].id))
    before, live = _shown(store, "cut"), [m.content for m in store.messages.read_transcript(chat)]
    assert before.count(question) == 1
    again = _reimport(store, "cut")
    twice_over = _reimport(store, again)
    for name in (again, twice_over):
        assert _shown(store, name) == before
        assert [m.content for m in store.messages.read_transcript(sid(name))] == live


def test_a_shortened_tool_result_shows_once_after_an_import(store: Any):
    from persistence.conversation.messages import HeldMessage, PrunedRowChange

    create(store, "tooled")
    call = {"id": "call-1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
    store.messages.append_batch(sid("tooled"), [
        NewMessage("user", "run it"), NewMessage("assistant", "running", tool_calls=(call,)),
        NewMessage("tool", "LONG OUTPUT", tool_call_id="call-1", tool_name="terminal"), NewMessage("assistant", "done")])
    row = store.messages.read_transcript(sid("tooled"))[2]

    def tool(content: str) -> NewMessage:
        return NewMessage("tool", content, timestamp=row.timestamp, tool_call_id="call-1", tool_name="terminal",
                          message_uid=row.message_uid)
    held = HeldMessage("tool", row.content, tool_call_id="call-1", row_id=row.id, message_uid=row.message_uid)
    store.messages.rewrite_pruned_rows(sid("tooled"), [PrunedRowChange(
        original=held, replacement=tool("SHORT"), before=tool("LONG OUTPUT"))])
    assert _shown(store, "tooled") == ["run it", "running", "SHORT", "done"]
    assert _shown(store, _reimport(store, "tooled")) == ["run it", "running", "SHORT", "done"]


def test_reactions_of_an_imported_chat_clear_and_are_announced(store: Any):
    create(store, "src")
    store.messages.append_batch(sid("src"), [NewMessage("user", "hi"), NewMessage("assistant", "yo"),
                                             NewMessage("assistant", "seen before")])
    _user, reply, older = store.messages.read_transcript(sid("src"))
    store.messages.set_reaction(sid("src"), older.id, "heart", author="user")
    store.messages.take_unseen_reactions(sid("src"), author="user")
    store.messages.set_reaction(sid("src"), reply.id, "+1", author="user")
    payload = _exported(store, "src")
    for name in ("clear", "announce"):
        assert store.maintenance.import_sessions([{**payload, "id": name}]).ok
    row = store.messages.read_transcript(sid("clear"))[1]
    assert [r["emoji"] for r in row.display_metadata["reactions"]] == ["+1"]
    assert store.messages.set_reaction(sid("clear"), row.id, "+1", author="user") == ()
    assert "reactions" not in (store.messages.read_transcript(sid("clear"))[1].display_metadata or {})
    unseen = store.messages.take_unseen_reactions(sid("announce"), author="user")
    assert [u.emoji for u in unseen] == ["+1"]
    assert store.messages.take_unseen_reactions(sid("announce"), author="user") == ()


def _compressed_branch(store: Any, *, pinned: bool = False, tip_days: float = 1) -> None:
    """``B``, a branch of a session not in the store, compressed into ``C``, which carries B's marker."""
    now = time.time()
    marker = {"_branched_from": "origin-chat"}

    def chat(session_id: str, days: float, **fields: Any) -> dict[str, Any]:
        return {"id": session_id, "source": "cli", "started_at": now - days * DAY, "model_config": marker,
                "messages": [{"role": "user", "content": f"in {session_id}", "timestamp": now - days * DAY}], **fields}
    result = store.maintenance.import_sessions([
        chat("B", 200, ended_at=now - 199 * DAY, end_reason="compression", pinned=int(pinned)),
        chat("C", tip_days, parent_session_id="B", ended_at=now - tip_days * DAY + 60, end_reason="cli_close")])
    assert result.ok and result.imported == 2


def test_a_compressed_branch_is_pruned_and_exported_as_one_chat(store: Any, tmp_path: Path):
    _compressed_branch(store)
    assert store.maintenance.list_prune_candidates(90, whole_lineages=True) == ()
    assert store.maintenance.prune_sessions(90, media_root=str(tmp_path)).deleted_ids == ()
    for asked in ("B", "C"):
        assert store.maintenance.export_session_lineage(sid(asked)).lineage_session_ids == ("B", "C")
    assert store.maintenance.auto_archive_lineage(sid("C")) is True
    assert raw(store, "SELECT session_id, archived FROM session_views ORDER BY 1") == [("B", "auto"), ("C", "auto")]


def test_a_pin_keeps_the_continuation_of_a_branch(store: Any, tmp_path: Path):
    _compressed_branch(store, pinned=True, tip_days=190)
    assert store.maintenance.prune_sessions(90, media_root=str(tmp_path)).deleted_ids == ()


def test_retained_tree_reads(store: Any, tmp_path: Path):
    tree = tmp_path / "tree"
    tree.mkdir()
    create(store, "in-tree", cwd=str(tree / "sub"), chat_id="chat-9")
    assert store.maintenance.retained_tree_is_live(str(tree)) is False
    store.messages.append_batch(sid("in-tree"), [NewMessage("user", "hi")])
    assert store.maintenance.retained_tree_is_live(str(tree)) is True
    assert store.maintenance.retained_tree_is_live(str(tree), pending_only=True) is False
    assert store.maintenance.tree_served_sessions(str(tree)).served
    end(store, "in-tree")
    facts = store.maintenance.tree_served_sessions(str(tree))
    assert not facts.served and facts.chat_ids == frozenset({"chat-9"})
    write(store, "INSERT INTO automations(subject, kind, status, state_text, updated_at) VALUES ('in-tree', 'loop', NULL, "
                 "'{\"interval\": 5}', 0)")
    assert store.maintenance.tree_served_sessions(str(tree)).served
    write(store, "UPDATE automations SET status = 'done' WHERE subject = 'in-tree'")
    store.state_meta.set("goal:in-tree", '{"status": "active"}')
    assert store.maintenance.tree_served_sessions(str(tree)).served


# ------------------------------------------------------------------ G1: constant in N


def test_delete_many_and_delete_empty_are_constant_in_n(store: Any, tmp_path: Path):
    ids = [f"n-{k:03d}" for k in range(55)]
    for name in ids:
        seed_conversation(store, name, exchanges=1)
        child(store, name, f"{name}-d", SessionLineageKind.DELEGATE)
    windows = []
    for chunk in (ids[:5], ids[5:]):
        with measuring(store) as window:
            outcome = store.sessions.delete_many([sid(s) for s in chunk], media_root=str(tmp_path))
        assert outcome.deleted == len(chunk) and len(outcome.removed_ids) == 2 * len(chunk)
        windows.append(window)
    assert_independent_of_n(*windows, "delete_many with delegate closures")
    chained = []
    for size in (5, 50):
        names = [f"c{size}-{k}" for k in range(size)]
        for name in names:
            create(store, name)
        with measuring(store) as window:
            outcome = store.sessions.delete_many([sid(s) for s in names], include_compression_chain=True,
                                                 media_root=str(tmp_path))
        assert outcome.deleted == size
        chained.append(window)
    assert_independent_of_n(*chained, "delete_many with the compression chain")
    empties = []
    for size in (3, 30):
        names = [f"e{size}-{k}" for k in range(size)]
        for name in names:
            create(store, name)
            end(store, name)
        with measuring(store) as window:
            assert len(store.sessions.delete_empty(media_root=str(tmp_path))) == size
        empties.append(window)
    assert_independent_of_n(*empties, "delete_empty")


def test_prune_is_constant_in_n(store: Any, tmp_path: Path):
    long_ago = time.time() - 200 * DAY
    windows = []
    for size in (3, 30):
        for k in range(size):
            create(store, f"p{size}-{k}")
            end(store, f"p{size}-{k}", at=long_ago, started=long_ago)
        with measuring(store) as window:
            assert store.maintenance.prune_sessions(90, media_root=str(tmp_path)).count == size
        windows.append(window)
    assert_independent_of_n(*windows, "prune_sessions")


@pytest.mark.parametrize("continued_by_a_person", [False, True])
def test_a_delete_takes_a_compressed_delegates_next_session_unless_a_person_continued_it(
        store: Any, tmp_path: Path, continued_by_a_person: bool):
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage

    seed_conversation(store, "root", exchanges=1)
    child(store, "root", "worker", SessionLineageKind.DELEGATE)
    config = {"_chat_adopted": True} if continued_by_a_person else {"_delegate_from": "root"}
    store.lineage.publish_compression_child(
        sid("worker"), CompressionChild(session_id=sid("next"), source="subagent", model="m1", model_config=config),
        [NewMessage(role="user", content="summary")], require_compression_lease=False)
    announced = store.sessions.delete_targets(sid("root"))
    removed = store.sessions.delete(sid("root"), media_root=str(tmp_path))
    assert set(removed) == set(announced)
    assert exists(store, "next") is continued_by_a_person
