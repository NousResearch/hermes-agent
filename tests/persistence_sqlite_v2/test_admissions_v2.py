"""The sqlite-v2 admission ledger: the ``turns`` row lifecycle and its fences on the session's ``turn`` lease row, the
retired admissions read from ``turn_tombstone`` receipts (seeded as the delete engine writes them), the workers a turn
runs on (``runs``), boot recovery, the ``/retry`` rewrites and the discarded-turn closer on the log, the media door,
the statement budgets (G1) and the plan gate over every statement the admission modules declare (G2).
"""

from __future__ import annotations

import hashlib
import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pytest

from persistence import AuthorityRefusal, ProfileScope, SessionId
from persistence.authority.admissions import (
    ActiveReplace, ApiTargetClaim, CapturedResult, CarrierRewind, GateRefusal, QueuedFold, QueuedReplacement,
    RetryRewriteRefused, TurnBoundary,
)
from persistence.conversation.messages import ConversationRequest, NewMessage
from persistence.conversation.sessions import NewSession
from persistence.core.errors import FenceStale, UnknownExecution
from persistence.sqlite_v2 import _registry, sql_registry
from persistence.sqlite_v2._backend import SQLiteV2Backend
from persistence.sqlite_v2.workers._core import RETIRED_RECEIPT
from session_rules.turns import FAILED_TURN_DISPLAY_KIND, PARTIAL_FAILED_TURN_NOTICE
from tests.persistence_sqlite_v2 import test_query_plans as g2
from tests.persistence_sqlite_v2 import statement_counting

P = "telegram:dm:501"

# The plan gate's module-scoped stores (one per EQP state) and planners, shared with its own suite.
stores, planners, cli_stores = g2.stores, g2.planners, g2.cli_stores


@pytest.fixture(autouse=True)
def _clean_registry():
    yield
    _registry.close_all()


@pytest.fixture
def home(tmp_path: Path) -> Path:
    path = tmp_path / "profile"
    path.mkdir()
    return path


@pytest.fixture
def backend(home: Path) -> Iterator[SQLiteV2Backend]:
    built = SQLiteV2Backend({ProfileScope(profile_dir=home, name="default").hermes_home_key: home / "state.db"})
    try:
        yield built
    finally:
        built.close()


@pytest.fixture
def store(backend: SQLiteV2Backend, home: Path) -> Any:
    return backend.open(ProfileScope(profile_dir=home, name="default"))


@pytest.fixture
def adm(store: Any) -> Any:
    return store.admissions


def raw(store: Any, sql: str, params: tuple = ()) -> list[tuple]:
    """One test-side statement in its own write transaction (seeding and probes; not repository SQL)."""
    return store.holder().write(lambda conn: conn.execute(sql, params).fetchall())


def epoch(store: Any) -> int:
    return raw(store, "INSERT INTO epochs(epoch, instance_id, started_at) SELECT COALESCE(MAX(epoch), 0) + 1, 'i', 0 "
                      "FROM epochs RETURNING epoch")[0][0]


def session(store: Any, sid: str, **extra: Any) -> SessionId:
    store.sessions.create(NewSession(SessionId(sid), extra.pop("source", "telegram"), **extra))
    return SessionId(sid)


def admit(adm: Any, ep: int, request: str, sid: str = "s1", **extra: Any) -> Any:
    extra.setdefault("payload", {"text": request})
    extra.setdefault("principal_id", P)
    record, _created = adm.admit(epoch=ep, session_id=sid, request_id=request, **extra)
    return record


def run(store: Any, run_id: str, sid: str, ep: int, generation: int, status: str = "running",
        kind: str = "compute") -> None:
    ended = time.time() if status == "terminal" else None
    raw(store, "INSERT INTO runs(id, kind, session_id, status, owner_epoch, generation, adoption_digest, created_at, "
               "updated_at, ended_at) VALUES (?, ?, ?, ?, ?, ?, 'd', 0, 0, ?)",
        (run_id, kind, sid, status, ep, generation, ended))


def retire(store: Any, record: Any, *, result_text: Any = None, fenced: bool = False) -> None:
    """Retire ``record``'s session the way the delete engine does: its turn becomes a ``turn_tombstone`` receipt and
    the session a ``retired_session`` receipt; the session row goes. ``fenced`` keeps the turn's owner epoch and
    generation on the tombstone."""
    row = raw(store, "SELECT principal_id, session_id, request_id, payload_digest, ordinal, intent, status, outcome, "
                     "admitted_at, settled_at, owner_epoch, generation FROM turns WHERE id = ?",
              (record.admission_id,))[0]
    principal, sid, request, digest, ordinal, intent, status, outcome, admitted, settled, owner, generation = row
    stored = {"id": record.admission_id, "ordinal": ordinal, "intent": intent, "status": status, "outcome": outcome,
              "result_sha256": None, "result_text": result_text, "admitted_at": admitted, "settled_at": settled,
              "retired_at": 1.0}
    if fenced:
        stored.update(owner_epoch=owner, generation=generation)
    raw(store, "INSERT INTO receipts(key, kind, principal_id, session_id, request_id, digest, result_json, created_at) "
               "VALUES ('turn_tombstone:' || ?, 'turn_tombstone', ?, ?, ?, ?, ?, 1)",
        (record.admission_id, principal, sid, request, digest, json.dumps(stored)))
    raw(store, "DELETE FROM turns WHERE id = ?", (record.admission_id,))
    if not raw(store, "SELECT 1 FROM turns WHERE session_id = ?", (sid,)):
        raw(store, "DELETE FROM sessions WHERE id = ?", (sid,))
    raw(store, "INSERT INTO receipts(key, kind, session_id, created_at) VALUES ('retired_session:' || ?, "
               "'retired_session', ?, 1)", (sid, sid))


@contextmanager
def counted() -> Iterator[list[str]]:
    """The counted statements (G1-00) every holder runs inside the block."""
    seen: list[str] = []

    def observe(_holder_obj: Any, sql: str, _many: bool) -> None:
        seen.append(sql)
    statement_counting.add_statement_observer(observe)
    try:
        yield seen
    finally:
        statement_counting.remove_statement_observer(observe)


def lease(store: Any, sid: str) -> tuple:
    found = raw(store, "SELECT generation, revision FROM leases WHERE session_id = ? AND resource = 'turn'", (sid,))
    return found[0] if found else (0, 0)


# ── the queue and its claim ──────────────────────────────────────────────────


def test_ordinals_are_store_wide_and_the_claim_bumps_the_session_generation(store, adm):
    ep = epoch(store)
    session(store, "s1")
    session(store, "s2")
    first, second = admit(adm, ep, "r1"), admit(adm, ep, "r2")
    other = admit(adm, ep, "o1", "s2")
    assert (first.seq, second.seq, other.seq) == (1, 2, 3)          # store-wide (main ad8c14abf87)
    assert adm.admit(epoch=ep, principal_id=P, session_id="s1", request_id="r1", payload={"text": "r1"}) == (first, False)
    with pytest.raises(AuthorityRefusal, match="admission_conflict") as conflict:
        adm.admit(epoch=ep, principal_id=P, session_id="s1", request_id="r1", payload={"text": "other"})
    assert conflict.value.field == "request_id"
    claimed = adm.claim(epoch=ep, session_id="s1")
    assert (claimed.admission_id, claimed.generation, claimed.queued_owner_epoch) == (first.admission_id, 1, ep)
    assert lease(store, "s1") == (1, 0) and store.sessions.get("s1").runtime_generation == 1
    assert adm.claim(epoch=ep, session_id="s1") is None          # a started claim holds the FIFO
    settled = adm.settle(epoch=ep, admission_id=first.admission_id, generation=1, outcome="completed",
                         result={"result": {"final_response": "ok", "messages": [
                             {"role": "user", "content": "r1"}, {"role": "assistant", "content": "ok"}]}})
    assert settled.status == "terminal" and lease(store, "s1") == (1, 1)
    found = adm.settled_result(admission_id=first.admission_id)
    assert found.result["result"]["messages"][-1]["content"] == "ok"
    assert raw(store, "SELECT json_extract(result_text, '$._stored.reply_ref') FROM turns WHERE id = ?",
               (first.admission_id,)) == [(0,)]
    assert adm.claim(epoch=ep, session_id="s1", head="not-the-head") is False
    assert adm.claim(epoch=ep, session_id="s1", head=second.admission_id).generation == 2


def test_fences_refuse_with_the_typed_contract_errors(store, adm):
    ep = epoch(store)
    session(store, "s1")
    with pytest.raises(FenceStale, match="stale_epoch"):
        admit(adm, ep + 1, "r1")
    with pytest.raises(AuthorityRefusal, match="^not_found$"):
        admit(adm, ep, "r1", "absent")
    record = admit(adm, ep, "r1")
    with pytest.raises(AuthorityRefusal, match="runtime_draining"):
        adm.claim(epoch=ep, session_id="s1", gate=lambda: GateRefusal("runtime_draining"))
    claimed = adm.claim(epoch=ep, session_id="s1")
    with pytest.raises(FenceStale, match="stale_generation"):
        adm.settle(epoch=ep, admission_id=record.admission_id, generation=claimed.generation + 1, outcome="completed")
    assert adm.mark_unknown(epoch=ep, admission_id=record.admission_id, generation=claimed.generation) == "unknown"
    with pytest.raises(UnknownExecution):
        adm.claim(epoch=ep, session_id="s1")
    with pytest.raises(UnknownExecution):
        adm.cancel(epoch=ep, admission_id=record.admission_id)


def test_the_queue_cap_counts_queued_rows_only(store, adm):
    ep = epoch(store)
    session(store, "s1")
    for k in range(32):
        admit(adm, ep, f"r{k}")
    with pytest.raises(AuthorityRefusal, match="queue_full"):
        admit(adm, ep, "r-over")
    assert admit(adm, ep, "r0").seq == 1                           # an exact replay is not a new row
    adm.cancel(epoch=ep, admission_id=adm.list(session_id="s1")[0].admission_id)
    assert admit(adm, ep, "r-over").seq == 33


def test_return_claim_restores_the_queue_and_refuses_a_bound_worker(store, adm):
    ep = epoch(store)
    session(store, "s1")
    record = admit(adm, ep, "r1")
    claimed = adm.claim(epoch=ep, session_id="s1")
    run(store, "w1", "s1", ep, claimed.generation)
    with pytest.raises(FenceStale, match="stale_generation"):
        adm.return_claim(epoch=ep, admission_id=record.admission_id, generation=claimed.generation,
                         queued_owner_epoch=claimed.queued_owner_epoch)
    raw(store, "DELETE FROM runs WHERE id = 'w1'")
    back = adm.return_claim(epoch=ep, admission_id=record.admission_id, generation=claimed.generation,
                            queued_owner_epoch=claimed.queued_owner_epoch)
    assert (back.status, back.generation, back.owner_epoch, back.seq) == ("queued", None, ep, record.seq)
    assert lease(store, "s1")[0] == claimed.generation - 1
    assert adm.return_claim(epoch=ep, admission_id=record.admission_id, generation=claimed.generation,
                            queued_owner_epoch=None) == back


def test_live_and_unknown_workers_on_the_lineage_hold_the_claim(store, adm):
    ep = epoch(store)
    session(store, "s1")
    session(store, "s2")
    raw(store, "UPDATE sessions SET ended_at = 1, end_reason = 'compression' WHERE id = 's1'")
    raw(store, "INSERT INTO links(session_id, kind, from_session_id, created_at) VALUES ('s2', 'continuation', 's1', 1)")
    admit(adm, ep, "r1", "s2")
    run(store, "w1", "s1", ep, 1)
    assert adm.claim(epoch=ep, session_id="s2") is None            # a live worker on the compression parent
    raw(store, "UPDATE runs SET status = 'unknown' WHERE id = 'w1'")
    with pytest.raises(UnknownExecution):
        adm.claim(epoch=ep, session_id="s2")
    raw(store, "UPDATE runs SET status = 'terminal', ended_at = 1 WHERE id = 'w1'")
    assert adm.claim(epoch=ep, session_id="s2").seq == 1


def test_settlement_retires_its_workers_and_settles_its_transfers(store, adm):
    ep = epoch(store)
    session(store, "s1")
    head, delivered, undelivered = admit(adm, ep, "r1"), admit(adm, ep, "r2"), admit(adm, ep, "r3")
    claimed = adm.claim(epoch=ep, session_id="s1")
    run(store, "w1", "s1", ep, claimed.generation)
    run(store, "w-old", "s1", ep, claimed.generation - 1)
    for row in (delivered, undelivered):
        steered, created = adm.steer(epoch=ep, admission_id=row.admission_id, generation=claimed.generation)
        assert created and (steered.status, steered.outcome) == ("terminal", "steering")
    assert adm.steer(epoch=ep, admission_id=delivered.admission_id, generation=claimed.generation)[1] is False
    with pytest.raises(FenceStale, match="stale_generation"):
        adm.cancel(epoch=ep, admission_id=delivered.admission_id)
    adm.settle(epoch=ep, admission_id=head.admission_id, generation=claimed.generation, outcome="completed",
               transfers={delivered.admission_id: True, undelivered.admission_id: False})
    assert raw(store, "SELECT id, status FROM runs ORDER BY id") == [("w-old", "running"), ("w1", "terminal")]
    assert adm.get(admission_id=delivered.admission_id).outcome == "steered"
    back = adm.get(admission_id=undelivered.admission_id)
    assert (back.status, back.outcome, back.generation, back.seq) == ("queued", None, None, undelivered.seq)
    with pytest.raises(AuthorityRefusal, match="session_idle"):
        adm.steer(epoch=ep, admission_id=undelivered.admission_id, generation=claimed.generation)


def test_revert_steer_requeues_only_a_transfer_still_bound_to_its_claim(store, adm):
    ep = epoch(store)
    session(store, "s1")
    admit(adm, ep, "r1")
    steer = admit(adm, ep, "r2")
    claimed = adm.claim(epoch=ep, session_id="s1")
    adm.steer(epoch=ep, admission_id=steer.admission_id, generation=claimed.generation)
    assert adm.revert_steer(epoch=ep, admission_id=steer.admission_id, generation=claimed.generation + 1) is False
    assert adm.revert_steer(epoch=ep, admission_id=steer.admission_id, generation=claimed.generation) is True
    assert adm.list(session_id="s1")[1].status == "queued"


def test_recover_marks_foreign_work_unknown_and_retires_stale_children(store, adm):
    old = epoch(store)
    session(store, "s1")
    session(store, "child")
    admit(adm, old, "r1")
    steer = admit(adm, old, "r2")
    claimed = adm.claim(epoch=old, session_id="s1")
    adm.steer(epoch=old, admission_id=steer.admission_id, generation=claimed.generation)
    run(store, "w1", "s1", old, claimed.generation)
    run(store, "c1", "child", old, 1, kind="child")
    new = epoch(store)
    assert adm.recover(epoch=new) == 1
    assert raw(store, "SELECT id, status FROM runs ORDER BY id") == [("c1", "terminal"), ("w1", "unknown")]
    assert raw(store, "SELECT end_reason FROM sessions WHERE id = 'child'") == [("agent_close",)]
    assert adm.get(admission_id=steer.admission_id).outcome == "interrupted"
    assert [r.admission_id for r in adm.list_unknown()] == [claimed.admission_id]


def test_resolve_unknown_commits_a_captured_result_and_closes_the_turn_on_the_log(store, adm):
    ep = epoch(store)
    sid = session(store, "s1")
    record = admit(adm, ep, "r1")
    claimed = adm.claim(epoch=ep, session_id="s1")
    store.messages.append_batch(sid, [NewMessage("user", "r1")])
    adm.mark_unknown(epoch=ep, admission_id=record.admission_id, generation=claimed.generation)
    resolved = adm.resolve_unknown(epoch=ep, admission_id=record.admission_id, generation=claimed.generation,
                                   notice="gone", captured=CapturedResult(outcome="completed", result={"k": 1}))
    assert (resolved.status, resolved.outcome) == ("terminal", "completed")
    assert adm.settled_result(admission_id=record.admission_id).result == {"k": 1}
    rows = store.messages.read_conversation(sid, ConversationRequest())
    assert (rows[-1].role, rows[-1].content, rows[-1].display_kind) == (
        "assistant", PARTIAL_FAILED_TURN_NOTICE, FAILED_TURN_DISPLAY_KIND)
    again = adm.resolve_unknown(epoch=ep, admission_id=record.admission_id, generation=claimed.generation)
    assert again == resolved                                       # a resolved row replays
    assert len(store.messages.read_conversation(sid, ConversationRequest())) == len(rows)


def test_a_boundary_replaces_this_turns_own_failed_turn_notice_with_an_edit(store, adm):
    ep = epoch(store)
    sid = session(store, "s1")
    store.messages.append_batch(sid, [NewMessage("user", "old"), NewMessage(
        "assistant", "earlier failure", display_kind=FAILED_TURN_DISPLAY_KIND)])
    record = admit(adm, ep, "r1")
    claimed = adm.claim(epoch=ep, session_id="s1")
    store.messages.append_batch(sid, [NewMessage("user", "r1"), NewMessage(
        "assistant", "Send it again", display_kind=FAILED_TURN_DISPLAY_KIND)])
    adm.settle(epoch=ep, admission_id=record.admission_id, generation=claimed.generation, outcome="interrupted",
               boundary=TurnBoundary(notice="stopped by the owner", replace_after=claimed.transcript_mark,
                                     display_metadata={"error": "x"}))
    rows = store.messages.read_conversation(sid, ConversationRequest())
    assert [r.content for r in rows] == ["old", "earlier failure", "r1", "stopped by the owner"]
    assert rows[-1].display_metadata["error"] == "x"
    assert raw(store, "SELECT COUNT(*) FROM messages WHERE session_id = 's1' AND kind = 'edit'") == [(1,)]


# ── the typed extras ─────────────────────────────────────────────────────────


def test_replacement_supersede_and_fold_cancel_inside_the_admission(store, adm):
    ep = epoch(store)
    session(store, "s1")
    old = admit(adm, ep, "tick-1")
    new = admit(adm, ep, "tick-2", replaces=QueuedReplacement(old.admission_id))
    assert adm.get(admission_id=old.admission_id).outcome == "cancelled"
    assert admit(adm, ep, "tick-2", replaces=QueuedReplacement(old.admission_id)) == new
    with pytest.raises(AuthorityRefusal, match="admission_conflict"):
        admit(adm, ep, "tick-2", replaces=QueuedReplacement(new.admission_id))
    with pytest.raises(FenceStale, match="stale_generation"):
        admit(adm, ep, "tick-3", supersedes=old.admission_id)
    done = admit(adm, ep, "done-1", payload={"text": "done", "completion": {"id": "c1"}})
    later = admit(adm, ep, "later")
    with pytest.raises(FenceStale, match="stale_generation"):
        admit(adm, ep, "batch-1", fold=QueuedFold(done.admission_id, frozenset()))
    admit(adm, ep, "batch-1", fold=QueuedFold(done.admission_id, frozenset({later.admission_id, new.admission_id})))
    assert adm.get(admission_id=done.admission_id).outcome == "cancelled"


def test_an_api_request_id_names_one_target_live_or_tombstoned(store, adm):
    ep = epoch(store)
    session(store, "s1")
    session(store, "s2")
    session(store, "s3")
    claim_settings = ApiTargetClaim(settings={"model": "m"}, client_key=True)
    first = admit(adm, ep, "idem-1", principal_id="api", api_target=claim_settings)
    assert raw(store, "SELECT value FROM state_meta WHERE key = 'gateway.api.settings.v1.s1'") == [('{"model":"m"}',)]
    with pytest.raises(AuthorityRefusal, match="admission_conflict"):
        admit(adm, ep, "idem-1", "s2", principal_id="api", api_target=claim_settings)
    adm.cancel(epoch=ep, admission_id=first.admission_id)
    retire(store, first)
    with pytest.raises(AuthorityRefusal, match="admission_conflict"):
        admit(adm, ep, "idem-1", "s3", principal_id="api", api_target=claim_settings)
    minted = ApiTargetClaim(settings={}, client_key=False)
    assert admit(adm, ep, "idem-1", "s3", principal_id="api", api_target=minted).request_id == "idem-1"
    found = adm.match(request_id="idem-1", include_retired=True)
    assert [(r.target_session_id, r.status) for r in found] == [("s3", "queued"), ("s1", "terminal")]


def test_active_replace_rewrites_the_transcript_inside_the_admission_or_refuses(store, adm):
    ep = epoch(store)
    sid = session(store, "s1")
    store.messages.append_batch(sid, [NewMessage("user", "q"), NewMessage("assistant", "a")])
    ids = tuple(int(r[0]) for r in raw(store, "SELECT id FROM messages WHERE session_id = 's1' AND kind = 'message' "
                                              "ORDER BY seq"))
    with pytest.raises(RetryRewriteRefused):
        admit(adm, ep, "retry-0", rewrite=ActiveReplace(session_id="s1", messages=(), expected_active_ids=ids[:1]))
    assert adm.list(session_id="s1") == []
    admit(adm, ep, "retry-1", rewrite=ActiveReplace(session_id="s1", messages=({"role": "user", "content": "q"},),
                                                    expected_active_ids=ids))
    rows = store.messages.read_conversation(sid, ConversationRequest())
    assert [(r.role, r.content) for r in rows] == [("user", "q")]
    raw(store, "INSERT OR REPLACE INTO leases(session_id, resource, holder, expires_at) VALUES "
               "('s1', 'turn', 'agent', ?)", (time.time() + 60,))
    live = tuple(int(r[0]) for r in raw(store, "SELECT id FROM messages WHERE session_id = 's1' AND kind = 'message'"))
    with pytest.raises(RetryRewriteRefused):
        admit(adm, ep, "retry-2", rewrite=ActiveReplace(session_id="s1", messages=(), expected_active_ids=live))


def test_a_retry_keeps_the_rows_before_it_when_one_holds_a_large_tool_call(store, adm):
    ep = epoch(store)
    sid = session(store, "s1")
    call = {"id": "c1", "type": "function",
            "function": {"name": "write_file", "arguments": json.dumps({"content": "x" * (70 * 1024)})}}
    store.messages.append_batch(sid, [
        NewMessage("user", "write it"), NewMessage("assistant", "", tool_calls=(call,)),
        NewMessage("tool", "ok", tool_call_id="c1", tool_name="write_file"), NewMessage("assistant", "done"),
        NewMessage("user", "again"), NewMessage("assistant", "answer")])
    ids = tuple(int(i) for i in store.messages.active_message_ids(sid))
    kept = [m.as_openai_message() for m in store.messages.read_conversation(sid, ConversationRequest())][:4]
    admit(adm, ep, "retry-1", rewrite=ActiveReplace(session_id="s1", messages=tuple(kept), expected_active_ids=ids))
    assert tuple(int(i) for i in store.messages.active_message_ids(sid)) == ids[:4]


def test_carrier_rewind_refuses_a_changed_target_and_rewinds_an_unchanged_one(store, adm):
    ep = epoch(store)
    sid = session(store, "s1")
    store.messages.append_batch(sid, [NewMessage("user", "first"), NewMessage("assistant", "a")])
    ids = tuple(int(r[0]) for r in raw(store, "SELECT id FROM messages WHERE session_id = 's1' ORDER BY seq"))
    target = ids[0]
    with pytest.raises(RetryRewriteRefused):
        admit(adm, ep, "retry-0", rewrite=CarrierRewind(session_id="s1", target_row_id=target,
                                                        expected_active_ids=ids, expected_target_content="other"))
    admit(adm, ep, "retry-1", rewrite=CarrierRewind(session_id="s1", target_row_id=target, expected_active_ids=ids,
                                                    expected_target_content="first"))
    assert store.messages.read_conversation(sid, ConversationRequest()) == ()


# ── retirement ───────────────────────────────────────────────────────────────


def test_a_retired_target_replays_only_the_exact_retry_from_its_tombstone(store, adm):
    ep = epoch(store)
    session(store, "s1")
    record = admit(adm, ep, "r1")
    claimed = adm.claim(epoch=ep, session_id="s1")
    adm.settle(epoch=ep, admission_id=record.admission_id, generation=claimed.generation, outcome="completed",
               result={"k": 1})
    stored = raw(store, "SELECT result_text FROM turns WHERE id = ?", (record.admission_id,))[0][0]
    retire(store, claimed, result_text=stored)
    tombstone = adm.get(admission_id=record.admission_id)
    assert (tombstone.seq, tombstone.status, tombstone.outcome, tombstone.payload) == (1, "terminal", "completed", {})
    replay, created = adm.admit(epoch=ep, principal_id=P, session_id="s1", request_id="r1", payload={"text": "r1"})
    assert (replay.admission_id, created) == (record.admission_id, False)
    assert adm.retired_replay(epoch=ep, principal_id=P, session_id="s1", request_id="r1",
                              payload={"text": "r1"}).admission_id == record.admission_id
    with pytest.raises(AuthorityRefusal, match="^not_found$"):
        admit(adm, ep, "unseen")
    with pytest.raises(AuthorityRefusal, match="admission_conflict"):
        adm.admit(epoch=ep, principal_id=P, session_id="s1", request_id="r1", payload={"text": "else"})
    assert adm.settled_result(admission_id=record.admission_id).result == {"k": 1}
    assert adm.terminal_ids([record.admission_id, "absent"]) == frozenset({record.admission_id})
    assert adm.find(principal_id=P, session_id="s1", request_id="r1") is None
    session(store, "s2")
    assert adm.retired_replay(epoch=ep, principal_id=P, session_id="s2", request_id="r1", payload={}) is None


# ── reads ────────────────────────────────────────────────────────────────────


def test_reads_filter_through_their_keys(store, adm):
    ep = epoch(store)
    session(store, "s1")
    session(store, "s2", chat_id="c9")
    a = admit(adm, ep, "r1", payload={"text": "a", "lane_v1": {"n": 1}})
    b = admit(adm, ep, "r1", "s2", principal_id="other")
    c = admit(adm, ep, "r2", payload={"text": "c", "lane_v1": {"n": 2}})
    hook = admit(adm, ep, "w1", "s2", payload={"native_text_v1": {"source": {"chat_id": "c9", "platform": "webhook"}}})
    assert [r.admission_id for r in adm.match(request_id="r1")] == [a.admission_id, b.admission_id]
    assert [r.admission_id for r in adm.match(session_id="s1", request_id="r1")] == [a.admission_id]
    assert [r.admission_id for r in adm.match(admission_id=c.admission_id, principal_id=P)] == [c.admission_id]
    assert adm.match(admission_id=c.admission_id, principal_id="nobody") == []
    assert adm.latest_admission(session_id="s1", payload_marker="lane_v1") == c
    assert adm.latest_admission(session_id="s1", payload_marker="absent") is None
    assert adm.pending_targets(statuses=frozenset({"queued"})) == frozenset({"s1", "s2"})
    assert adm.pending_targets(statuses=frozenset({"queued"}), principal_id="other") == frozenset({"s2"})
    assert adm.has_pending(session_ids=["s2"], statuses=frozenset({"started"})) is False
    assert adm.has_pending(session_ids=["s2"]) is True and adm.has_pending() is True
    assert adm.ledger_busy("s1", "s1") is True and adm.ledger_busy("absent", "absent") is False
    assert adm.webhook_ingress_payloads(chat_id="c9") == [hook.payload]
    adm.cancel(epoch=ep, admission_id=c.admission_id)
    assert adm.pending_targets(statuses=frozenset({"terminal"}), principal_id=P) == frozenset({"s1"})
    assert adm.has_pending(session_ids=["s1"], statuses=frozenset({"terminal"})) is True
    assert [r.admission_id for r in adm.list(session_id="s1")] == [a.admission_id]
    assert [r.seq for r in adm.list(session_id="s1", pending_only=False)] == [1, 3]


def test_rehome_keeps_each_rows_store_wide_ordinal(store, adm):
    ep = epoch(store)
    for sid in ("s1", "s2", "s3"):
        session(store, sid)
    moved = [admit(adm, ep, f"r{k}", principal_id="local:a") for k in range(2)]
    admit(adm, ep, "x", principal_id="api")
    assert adm.rehome_queued(epoch=ep, old_session_id="s1", new_session_id="s2", principal_prefix="local:") == [
        r.admission_id for r in moved]
    assert [(r.admission_id, r.seq) for r in adm.list(session_id="s2")] == [(r.admission_id, r.seq) for r in moved]
    assert lease(store, "s1")[1] == 1 and lease(store, "s2")[1] == 1
    admit(adm, ep, "y", "s3")
    admit(adm, ep, "z", "s3")
    assert adm.rehome_queued(epoch=ep, old_session_id="s2", new_session_id="s3", principal_prefix="local:") == [
        r.admission_id for r in moved]
    assert [r.seq for r in adm.list(session_id="s3")] == [1, 2, 4, 5]   # each row keeps its seq (main ad8c14abf87)


def test_api_payload_compaction_rewrites_candidates_only(store, adm):
    ep = epoch(store)
    session(store, "s1")
    image = "data:image/png;base64," + "A" * 64
    row = admit(adm, ep, "chat:1", principal_id="api", payload={"api_turn_v1": {
        "history": [{"role": "user", "content": "hi"}], "media": [{"path": "/m/x.png", "sha256": "a" * 64,
                                                                   "data": image}]}})
    assert adm.api_compaction_candidates() == []
    adm.cancel(epoch=ep, admission_id=row.admission_id)
    assert adm.api_compaction_candidates() == [row.admission_id]
    digest = raw(store, "SELECT payload_digest FROM turns WHERE id = ?", (row.admission_id,))
    assert adm.compact_api_payloads(admission_ids=[row.admission_id, "absent"]) == 1
    assert raw(store, "SELECT payload_digest FROM turns WHERE id = ?", (row.admission_id,)) == digest
    assert adm.compact_api_payloads(admission_ids=[]) == 0


# ── media ────────────────────────────────────────────────────────────────────


def test_media_candidates_round_trip_the_contract_keys(store, adm):
    image = {"path": "/media/" + "a" * 64 + "/pic.png", "sha256": "a" * 64}
    adm.record_retired_media([image, dict(image, size=2)])
    key = "gateway.media.retired.v1." + hashlib.sha256(image["path"].encode()).hexdigest()
    assert adm.retired_candidates("media") == [(key, image)]
    raw(store, "INSERT INTO receipts(key, kind, result_json, created_at) VALUES "
               "('retired_spillover:arch-1', 'retired_spillover', '\"arch-1\"', 1)")
    assert adm.retired_candidates("spillover") == [("gateway.spillover.retired.v1.arch-1", "arch-1")]
    adm.drop_retired_candidates([key, "gateway.spillover.retired.v1.arch-1", "absent"])
    assert adm.retired_candidates("media") == [] and adm.retired_candidates("spillover") == []


def test_held_media_and_history_mentions_read_spilled_bodies(store, adm):
    ep = epoch(store)
    sid = session(store, "s1")
    held = {"path": "/m/" + "b" * 64 + "/held.png", "sha256": "b" * 64}
    spoken = {"path": "/m/" + "c" * 64 + "/said.png", "sha256": "c" * 64}
    loose = {"path": "/m/" + "d" * 64 + "/loose.png", "sha256": "d" * 64}
    admit(adm, ep, "r1", payload={"attachments_v1": {"media": [held]}})
    store.messages.append_batch(sid, [NewMessage("user", "x" * (70 * 1024) + " " + "c" * 64 + "/said.png")])
    high, mentioned = adm.history_mentions([spoken, loose])
    assert high > 0 and mentioned == frozenset({spoken["path"]})
    unheld = adm.unheld_media([held, spoken, loose], after_id=0, retain_history=True, media_root="/m")
    assert unheld.candidates == (loose,) and {held["path"], spoken["path"]} <= unheld.held
    assert adm.unheld_media([spoken], after_id=high, retain_history=True, media_root="/m").candidates == (spoken,)


# ── settlement's outbox, large bodies and the result codec ───────────────────


def subscription(store: Any, sub_id: str, sid: str, *, ended: bool = False) -> None:
    raw(store, "INSERT INTO subscriptions(id, session_id, client_kind, client_key, created_at, activated_at, ended_at) "
               "VALUES (?, ?, 'desktop', ?, 0, ?, ?)", (sub_id, sid, sub_id, None if ended else 0, 1 if ended else None))


def settled(store: Any, adm: Any, ep: int, request: str, sid: str = "s1", **settle: Any) -> tuple[Any, Any]:
    record = admit(adm, ep, request, sid)
    claimed = adm.claim(epoch=ep, session_id=sid)
    settle.setdefault("outcome", "completed")
    adm.settle(epoch=ep, admission_id=record.admission_id, generation=claimed.generation, **settle)
    return record, claimed


def payload_rows(store: Any) -> int:
    with store.holder().read() as conn:
        return conn.execute("SELECT COUNT(*) FROM pl.payloads").fetchone()[0]


def test_settlement_writes_one_pending_delivery_per_live_subscription(store, adm):
    ep = epoch(store)
    session(store, "s1")
    session(store, "s2")
    subscription(store, "live", "s1")
    subscription(store, "gone", "s1", ended=True)
    subscription(store, "elsewhere", "s2")
    record, _claimed = settled(store, adm, ep, "r1", result={"k": 1})
    assert raw(store, "SELECT turn_id, subscription_id, state, kind, chunk FROM deliveries") == [
        (record.admission_id, "live", "pending", "message", 0)]


def test_a_large_result_commits_to_payloads_first_and_reads_back_whole(store, adm):
    ep = epoch(store)
    session(store, "s1")
    big = {"note": "y" * (70 * 1024)}
    record, claimed = settled(store, adm, ep, "r1", result=big)
    inline, sha = raw(store, "SELECT result_text, result_sha256 FROM turns WHERE id = ?", (record.admission_id,))[0]
    assert inline is None and len(sha) == 64 and payload_rows(store) == 1
    assert adm.settled_result(admission_id=record.admission_id).result == big
    assert adm.settled_result(admission_id=record.admission_id, epoch=ep, generation=claimed.generation).result == big
    small, _claimed = settled(store, adm, ep, "r2", result={"k": 1})
    assert raw(store, "SELECT result_sha256 IS NULL FROM turns WHERE id = ?", (small.admission_id,)) == [(1,)]
    assert payload_rows(store) == 1


def test_a_captured_large_result_spills_on_resolution(store, adm):
    ep = epoch(store)
    session(store, "s1")
    record = admit(adm, ep, "r1")
    claimed = adm.claim(epoch=ep, session_id="s1")
    adm.mark_unknown(epoch=ep, admission_id=record.admission_id, generation=claimed.generation)
    big = {"note": "z" * (70 * 1024)}
    adm.resolve_unknown(epoch=ep, admission_id=record.admission_id, generation=claimed.generation,
                        captured=CapturedResult(outcome="completed", result=big))
    assert raw(store, "SELECT result_text IS NULL FROM turns WHERE id = ?", (record.admission_id,)) == [(1,)]
    assert adm.settled_result(admission_id=record.admission_id).result == big


def test_a_stored_result_replaces_only_unpaired_surrogates(store, adm):
    ep = epoch(store)
    session(store, "s1")
    record, _claimed = settled(store, adm, ep, "r1", result={"note": "x\ud800y \ud83c\udfae"})
    note = adm.settled_result(admission_id=record.admission_id).result["note"]
    assert note == "x\ufffdy \U0001f3ae"
    note.encode("utf-8")


@pytest.mark.parametrize("earlier_notice", [False, True], ids=["appended", "edited"])
def test_large_boundary_metadata_commits_to_payloads_first(store, adm, earlier_notice):
    ep = epoch(store)
    sid = session(store, "s1")
    record = admit(adm, ep, "r1")
    claimed = adm.claim(epoch=ep, session_id="s1")
    store.messages.append_batch(sid, [NewMessage("user", "r1")] + ([NewMessage(
        "assistant", "Send it again", display_kind=FAILED_TURN_DISPLAY_KIND)] if earlier_notice else []))
    meta = {"error": "e" * (70 * 1024)}
    adm.settle(epoch=ep, admission_id=record.admission_id, generation=claimed.generation, outcome="interrupted",
               boundary=TurnBoundary(notice="stopped", replace_after=claimed.transcript_mark, display_metadata=meta))
    assert raw(store, "SELECT COUNT(*) FROM parts WHERE blob_sha256 IS NOT NULL AND length(body) < 70 * 1024") == [(1,)]
    rows = store.messages.read_conversation(sid, ConversationRequest())
    assert (rows[-1].content, rows[-1].display_metadata["error"]) == ("stopped", meta["error"])


def test_settlement_retires_a_worker_compression_moved_to_the_child(store, adm):
    ep = epoch(store)
    session(store, "s1")
    session(store, "child")
    record = admit(adm, ep, "r1")
    claimed = adm.claim(epoch=ep, session_id="s1")
    raw(store, "INSERT INTO runs(id, kind, session_id, origin_turn_id, status, owner_epoch, generation, "
               "adoption_digest, created_at, updated_at) VALUES ('moved', 'compute', 'child', ?, 'running', ?, ?, 'd', 0, 0)",
        (record.admission_id, ep, claimed.generation))
    run(store, "other", "child", ep, claimed.generation)              # same fence, another turn's worker
    adm.settle(epoch=ep, admission_id=record.admission_id, generation=claimed.generation, outcome="completed")
    assert raw(store, "SELECT id, status FROM runs ORDER BY id") == [("moved", "terminal"), ("other", "running")]


def test_settlement_retires_its_workers_delegated_children_and_ends_their_sessions(store, adm):
    ep = epoch(store)
    session(store, "s1")
    for sid in ("kid", "grandkid", "stranger"):
        session(store, sid)
    record = admit(adm, ep, "r1")
    claimed = adm.claim(epoch=ep, session_id="s1")
    run(store, "w1", "s1", ep, claimed.generation)
    run(store, "w1/child:a", "kid", ep, 0, kind="child")
    run(store, "w1/child:a/child:b", "grandkid", ep, 0, kind="child")
    run(store, "w10/child:a", "stranger", ep, 0, kind="child")      # another worker's child: outside the range
    adm.settle(epoch=ep, admission_id=record.admission_id, generation=claimed.generation, outcome="completed")
    assert raw(store, "SELECT id, status FROM runs ORDER BY id") == [
        ("w1", "terminal"), ("w1/child:a", "terminal"), ("w1/child:a/child:b", "terminal"),
        ("w10/child:a", "running")]
    assert raw(store, "SELECT id, end_reason FROM sessions WHERE ended_at IS NOT NULL ORDER BY id") == [
        ("grandkid", "agent_close"), ("kid", "agent_close")]


@pytest.mark.parametrize("messages", [4, 100], ids=["inline", "spilled"])
@pytest.mark.parametrize("lost", [False, True], ids=["settled", "lost to a restart"])
def test_an_ended_turn_keeps_no_copy_of_the_conversation_its_worker_read(store, adm, messages, lost):
    ep = epoch(store)
    sid = session(store, "s1")
    store.messages.append_batch(sid, [NewMessage("user", f"{n} " + "x" * 1000) for n in range(messages)])
    record = admit(adm, ep, "r1")
    turn = adm.claim(epoch=ep, session_id="s1")
    worker = store.worker_executions.reserve_for_admission(
        epoch=ep, admission_id=record.admission_id, principal_id=P, profile_id="default", pid=1, birth=1.0,
        secret="s" * 32, owner=None)
    store.worker_executions.compression_history(
        epoch=ep, execution_id=worker.execution_id, session_id=sid, generation=worker.generation, sequence=1,
        target_session_id=sid, include_ancestors=False, include_inactive=False, repair_alternation=False,
        include_row_ids=False, include_compacted=False)
    [(text, sha)] = raw(store, "SELECT result_text, result_sha256 FROM run_receipts")
    assert (sha is not None) == (messages == 100) and (sha or "x" * 1000 in text)
    if lost:
        ep = epoch(store)
        adm.recover(epoch=ep)
        adm.resolve_unknown(epoch=ep, admission_id=record.admission_id, generation=turn.generation, notice="gone")
    else:
        adm.settle(epoch=ep, admission_id=record.admission_id, generation=turn.generation, outcome="interrupted")
    assert raw(store, "SELECT status FROM runs") == [("terminal",)]
    assert raw(store, "SELECT result_text, result_sha256 FROM run_receipts") == [(json.dumps(RETIRED_RECEIPT), None)]


def test_return_claim_refuses_while_a_moved_worker_holds_the_claim(store, adm):
    ep = epoch(store)
    session(store, "s1")
    session(store, "child")
    record = admit(adm, ep, "r1")
    claimed = adm.claim(epoch=ep, session_id="s1")
    raw(store, "INSERT INTO runs(id, kind, session_id, origin_turn_id, status, owner_epoch, generation, "
               "adoption_digest, created_at, updated_at) VALUES ('moved', 'compute', 'child', ?, 'running', ?, ?, 'd', 0, 0)",
        (record.admission_id, ep, claimed.generation))
    with pytest.raises(FenceStale, match="stale_generation"):
        adm.return_claim(epoch=ep, admission_id=record.admission_id, generation=claimed.generation,
                         queued_owner_epoch=claimed.queued_owner_epoch)
    assert adm.get(admission_id=record.admission_id).status == "started"


def test_match_keeps_a_sessions_ordinal_order_after_a_rehome(store, adm):
    ep = epoch(store)
    session(store, "a")
    session(store, "b")
    old = admit(adm, ep, "old", "a")
    new = admit(adm, ep, "new", "b")
    adm.rehome_queued(epoch=ep, old_session_id="a", new_session_id="b", principal_prefix=P)
    listed = [r.admission_id for r in adm.list(session_id="b")]
    assert listed == [old.admission_id, new.admission_id]          # seq order: the moved row was admitted first
    assert [r.admission_id for r in adm.match(session_id="b")] == listed
    assert [r.admission_id for r in adm.match(principal_id=P)] == listed


def test_an_unreadable_spilled_body_never_frees_media(store, adm):
    sid = session(store, "s1")
    ref = {"path": "/m/" + "c" * 64 + "/said.png", "sha256": "c" * 64}
    store.messages.append_batch(sid, [NewMessage("user", "c" * 64 + "/said.png " + "x" * (70 * 1024))])
    assert adm.history_mentions([ref])[1] == frozenset({ref["path"]})
    store.holder().write(lambda conn: conn.execute("DELETE FROM payloads"), file="payloads")
    with pytest.raises(AuthorityRefusal, match="storage_unavailable"):
        adm.history_mentions([ref])
    with pytest.raises(AuthorityRefusal, match="storage_unavailable"):
        adm.unheld_media([ref], after_id=0, retain_history=True, media_root="/m")


# ── reads and writes the review reproduced ───────────────────────────────────


def test_a_tombstone_keeping_its_fence_answers_the_original_owner(store, adm):
    ep = epoch(store)
    session(store, "s1")
    record, claimed = settled(store, adm, ep, "r1", result={"k": 1})
    stored = raw(store, "SELECT result_text FROM turns WHERE id = ?", (record.admission_id,))[0][0]
    retire(store, record, result_text=stored, fenced=True)
    found = adm.settled_result(admission_id=record.admission_id, epoch=ep, generation=claimed.generation)
    assert found.result == {"k": 1} and found.record.generation == claimed.generation
    with pytest.raises(FenceStale, match="stale_generation"):
        adm.settled_result(admission_id=record.admission_id, epoch=ep, generation=claimed.generation + 1)


def test_match_reads_live_rows_and_tombstones_in_one_snapshot(store, adm, monkeypatch):
    from persistence.sqlite_v2.authority import _admissions_reads as reads

    ep = epoch(store)
    session(store, "s1")
    record = admit(adm, ep, "idem-1", principal_id="api")
    adm.cancel(epoch=ep, admission_id=record.admission_id)
    original = reads.terminal_api_admissions

    def retired_meanwhile(conn: Any, request_id: str) -> list:
        retire(store, record)                                        # commits between the two reads
        return original(conn, request_id)
    monkeypatch.setattr(reads, "terminal_api_admissions", retired_meanwhile)
    found = adm.match(request_id="idem-1", include_retired=True)
    assert [r.admission_id for r in found] == [record.admission_id]


def test_a_claim_with_no_queued_head_opens_no_write(store, adm, monkeypatch):
    ep = epoch(store)
    session(store, "s1")
    holder = store.holder()
    writes: list[Any] = []
    original = holder.write
    monkeypatch.setattr(holder, "write", lambda fn, **kw: writes.append(fn) or original(fn, **kw))
    assert adm.claim(epoch=ep, session_id="s1") is None
    with pytest.raises(FenceStale, match="stale_epoch"):
        adm.claim(epoch=ep + 1, session_id="s1")
    run(store, "w1", "s1", ep, 1, status="unknown")
    writes.clear()
    with pytest.raises(UnknownExecution):
        adm.claim(epoch=ep, session_id="s1")
    assert writes == []


def test_polling_a_live_result_reads_only_its_status(store, adm):
    ep = epoch(store)
    session(store, "s1")
    record = admit(adm, ep, "r1", payload={"text": "p" * 1000})
    with counted() as seen:
        assert adm.settled_result(admission_id=record.admission_id) is None
    assert len(seen) == 1 and "p1_turns_live_cover" in seen[0] and "payload_json" not in seen[0]
    with counted() as seen:                                         # another process: no session known
        assert type(adm)(store).settled_result(admission_id=record.admission_id) is None
    # One primary-key read whose wide columns are returned only for a terminal row (a live row's are never read).
    assert len(seen) == 1
    for column in ("payload_json", "result_text", "result_sha256"):
        assert seen[0].count(column) == seen[0].count(f"CASE WHEN status = 'terminal' THEN {column} END") == 1
    adm.rehome_queued(epoch=ep, old_session_id="s1", new_session_id=session(store, "s2"), principal_prefix=P)
    assert adm.settled_result(admission_id=record.admission_id) is None    # a stale session hint reads the row
    claimed = adm.claim(epoch=ep, session_id="s2")
    adm.settle(epoch=ep, admission_id=record.admission_id, generation=claimed.generation, outcome="completed",
               result={"k": 1})
    assert adm.settled_result(admission_id=record.admission_id).result == {"k": 1}


def test_an_exact_retry_replays_without_preparing_its_rewrite(store, adm):
    ep = epoch(store)
    sid = session(store, "s1")
    store.messages.append_batch(sid, [NewMessage("user", "q"), NewMessage("assistant", "a")])
    ids = tuple(int(r[0]) for r in raw(store, "SELECT id FROM messages WHERE session_id = 's1' AND kind = 'message' "
                                              "ORDER BY seq"))
    first = admit(adm, ep, "retry-1", rewrite=ActiveReplace(session_id="s1", messages=(
        {"role": "user", "content": "q"},), expected_active_ids=ids))
    before = payload_rows(store)
    large = ActiveReplace(session_id="s1", messages=({"role": "user", "content": "q" * (70 * 1024)},),
                          expected_active_ids=())
    invalid = ActiveReplace(session_id="s1", messages=({"role": "nobody", "content": "q"},), expected_active_ids=())
    for rewrite in (large, invalid):
        replay, created = adm.admit(epoch=ep, principal_id=P, session_id="s1", request_id="retry-1",
                                    payload={"text": "retry-1"}, rewrite=rewrite)
        assert (replay, created) == (first, False)
    assert payload_rows(store) == before


# ── G1: statement budgets ────────────────────────────────────────────────────


def test_turn_path_verbs_issue_a_constant_number_of_statements(store, adm):
    ep = epoch(store)
    session(store, "s1")
    for k in range(10):                                            # a deep ledger does not change any budget
        admit(adm, ep, f"warm-{k}")
        adm.cancel(epoch=ep, admission_id=adm.list(session_id="s1")[0].admission_id)
    budgets = {}
    with counted() as seen:
        record = admit(adm, ep, "r1")
    budgets["admit"] = len(seen)
    with counted() as seen:
        claimed = adm.claim(epoch=ep, session_id="s1")
    budgets["claim"] = len(seen)
    for verb, call in (("find", lambda: adm.find(principal_id=P, session_id="s1", request_id="r1")),
                       ("get", lambda: adm.get(admission_id=record.admission_id)),
                       ("list", lambda: adm.list(session_id="s1")),
                       ("finish", lambda: adm.settled_result(admission_id=record.admission_id, epoch=ep,
                                                             generation=claimed.generation))):
        with counted() as seen:
            call()
        budgets[verb] = len(seen)
    with counted() as seen:
        adm.settle(epoch=ep, admission_id=record.admission_id, generation=claimed.generation, outcome="completed",
                   result={"k": 1})
    budgets["settle"] = len(seen)
    # admit: +1, the store-wide sequence's allocation (main ad8c14abf87)
    # claim: +1 and settle: +3, the turn clock's sync of the conversation's open rows (main 6e15c2a9328): the claim
    # reuses the local relatives it reads for the live workers, settle reads them (two statements) before the sync
    assert budgets == {"admit": 4, "claim": 9, "find": 1, "get": 1, "list": 1, "finish": 2, "settle": 8}  # pp-f L15 G2


# ── G2: the plan gate over the admission statements ──────────────────────────


def _admission_statements() -> list[str]:
    return sorted(s.name for s in sql_registry.all_statements() if s.name.startswith("admissions."))


def test_the_admission_modules_declare_their_statements():
    assert len(_admission_statements()) >= 60
    assert all(sql_registry.get(name).module.startswith("persistence.sqlite_v2.authority._admissions_")
               for name in _admission_statements())


@pytest.mark.parametrize("name", _admission_statements())
def test_every_admission_statement_plans_in_all_four_states_and_fires_no_scanning_program(
        name: str, planners: dict, cli_stores: dict):
    statement = sql_registry.get(name)
    sql = g2.query_of(statement.sql)
    assert sql is not None
    findings = {}
    for state in g2.STATES:
        own, programs = planners[state].plan(sql)
        problems = g2.judge(statement, own, programs)
        if g2.is_write(sql):
            _own, full, errors = g2.cli_plans(cli_stores[state], planners[state].layouts[sql], g2._temp_ddl(), sql)
            problems += errors + g2.program_flags(g2.programs_of(_own, full))
        if problems:
            findings[state] = problems + [f"plan: {own + programs}"]
    assert not findings, f"{name}: {findings}"
