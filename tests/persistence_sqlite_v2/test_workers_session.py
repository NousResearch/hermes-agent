"""The sqlite-v2 worker session, transcript and compression operations (``workers/_session.py``): every operation runs
the owner's verb on the receipt connection, commits with its receipt and replays from it; the payload checks refuse
before the sequence advances; the publication moves the conversation, the local target, the automation state and the
worker in one receipt; and the statement budgets (G1) stay constant in the batch size. Sessions and messages come from
their repositories; epochs, leases, receipts and routes are seeded as raw rows. The plan gate (G2,
``test_query_plans.py``) covers every statement the module declares."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pytest

from persistence import AuthorityRefusal, CompressionClosed, ProfileScope, SessionId, TurnLeaseLost
from persistence.authority.bindings import local_session_id
from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptView
from persistence.conversation.sessions import END_REASON_COMPRESSION, NewSession, SessionLifecycleStatus, TitleSource
from persistence.conversation.usage import TokenCounts, UsageDelta
from persistence.core.errors import CooldownRestoreRefused
from persistence.workers.compaction import WorkerCompaction, WorkerCompressionPublication
from persistence.workers.compression import WorkerCooldown, WorkerCooldownSnapshot
from persistence.workers.executions import WorkerKind, WorkerTurnLease
from persistence.workers.sessions import WorkerActivity, WorkerBillingRoute, WorkerTitleResult
from persistence.workers.vocabulary import SIDECAR_KEYS
from session_rules.automation import GoalState
from persistence.sqlite_v2 import _registry
from persistence.sqlite_v2._backend import SQLiteV2Backend
from persistence.sqlite_v2.workers import _core, _session
from tests.persistence_sqlite_v2 import statement_counting

SESSION = SessionId("sess-worker")
CHILD = SessionId("sess-worker-cont")
OTHER = SessionId("sess-other")
EXECUTION = "exec-1"
SECRET = "adoption-secret-0123456789abcdef"
HOLDER = "compression-holder-a"
STAMP = 1790000000.25


@pytest.fixture(autouse=True)
def _clean_registry():
    yield
    _registry.close_all()


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Any]:
    home = tmp_path / "profile"
    home.mkdir()
    backend = SQLiteV2Backend({ProfileScope(profile_dir=home, name="default").hermes_home_key: home / "state.db"})
    try:
        yield backend.open(ProfileScope(profile_dir=home, name="default"))
    finally:
        backend.close()


def raw(store: Any, sql: str, params: tuple = ()) -> list[tuple]:
    """One test-side statement in its own write transaction (seeding and probes; not repository SQL)."""
    return store.holder().write(lambda conn: conn.execute(sql, params).fetchall())


class Worker:
    """A registered compute worker on :data:`SESSION` with its own sequence counter."""

    def __init__(self, store: Any, session: NewSession | None = None) -> None:
        store.sessions.create(session or NewSession(session_id=SESSION, source="cli"))
        self.epoch = raw(store, "INSERT INTO epochs(epoch, instance_id, started_at) SELECT COALESCE(MAX(epoch), 0) + 1, "
                                "'i', 0 FROM epochs RETURNING epoch")[0][0]
        store.worker_executions.register(epoch=self.epoch, execution_id=EXECUTION, session_id=SESSION, generation=0,
                                         kind=WorkerKind.COMPUTE, adoption_secret=SECRET)
        self.store, self.session, self.sequence = store, SESSION, 0

    def ident(self, sequence: int | None = None) -> dict[str, Any]:
        """The receipt identity at ``sequence`` (the next one by default); a refused call names its sequence."""
        sequence = self.sequence + 1 if sequence is None else sequence
        self.sequence = max(self.sequence, sequence)
        return {"epoch": self.epoch, "execution_id": EXECUTION, "session_id": self.session, "generation": 0,
                "sequence": sequence}

    def __getattr__(self, verb: str) -> Any:
        def call(*, sequence: int | None = None, **kwargs: Any) -> Any:
            return getattr(self.store.worker_executions, verb)(**self.ident(sequence), **kwargs)
        return call

    def persist(self, operation: str, payload: dict[str, Any], *, sequence: int | None = None) -> Any:
        return self.store.worker_executions.persist_operation(**self.ident(sequence), operation=operation,
                                                              payload=payload)


def last_sequence(store: Any) -> int:
    return raw(store, "SELECT last_sequence FROM runs WHERE id = ?", (EXECUTION,))[0][0]


def revision(store: Any, sid: str = SESSION) -> int:
    row = raw(store, "SELECT revision FROM leases WHERE session_id = ? AND resource = 'turn'", (sid,))
    return row[0][0] if row else 0


@contextmanager
def refused(reason: str) -> Iterator[None]:
    with pytest.raises(AuthorityRefusal) as caught:
        yield
    assert caught.value.reason == reason, caught.value.reason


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


def msg(role: str, content: Any, **extra: Any) -> dict[str, Any]:
    return {"role": role, "content": content, "timestamp": STAMP, **extra}


def contents(store: Any, sid: str = SESSION) -> list[Any]:
    return [row.content for row in store.messages.read_transcript(SessionId(sid))]


# ── registration ─────────────────────────────────────────────────────────────


def test_every_persist_operation_has_a_registered_handler():
    for operation in _core.PERSIST_OPERATIONS:
        assert callable(_core.registered_handler(operation)), operation
    assert set(_session.HANDLERS) <= _core.PERSIST_OPERATIONS


# ── the receipt connection ───────────────────────────────────────────────────


def test_a_refused_nested_write_rolls_back_only_its_own_rows_and_the_receipt_commits(store):
    worker = Worker(store)
    store.sessions.create(NewSession(session_id=OTHER, source="cli"))
    store.sessions.set_title(OTHER, "Taken")
    before = revision(store)
    result = worker.set_session_title(title="Taken", source=TitleSource.USER)
    assert result == WorkerTitleResult(value=False, error="Title unavailable or invalid", title_candidate="Taken")
    assert (store.sessions.get(SESSION).title, last_sequence(store), revision(store)) == (None, 1, before)
    # The exact retry replays the refusal; the candidate authorizes the numbering.
    assert worker.set_session_title(sequence=1, title="Taken", source=TitleSource.USER) == result
    assert worker.next_session_title(base_title="Taken") == "Taken #2"
    with refused("permission_denied"):
        worker.next_session_title(base_title="Elsewhere")


def test_an_operation_failure_rolls_back_the_receipt_and_every_row_it_wrote(store):
    worker = Worker(store)
    with pytest.raises(TurnLeaseLost):
        worker.append_transcript(messages=[msg("user", "late")], turn_lease_holder="gone")
    assert (contents(store), last_sequence(store)) == ([], 0)
    assert worker.append_transcript(sequence=1, messages=[msg("user", "ok")]).count == 1


# ── session.* ────────────────────────────────────────────────────────────────


def test_session_payload_checks_refuse_before_the_sequence_advances(store):
    worker = Worker(store)
    bad = [("session.title", {"title": 1, "source": "user"}), ("session.title", {"title": "t", "source": "nope"}),
           ("session.activity", {"ts": True, "description": None, "provenance": None}),
           ("session.activity", {"ts": float("inf"), "description": None, "provenance": None}),
           ("session.billing_route", {"provider": 1, "base_url": None, "billing_mode": None}),
           ("session.sidecars", {"patch": {"_branched_from": "x"}}), ("session.tools", {"tool_names": "ab"}),
           ("session.tools", {"tool_names": {"version": "v", "tools": [], "extra": 1}}),
           ("session.user_content", {"row_id": 0, "content": "x"}), ("session.row_role", {"row_id": "1"}),
           ("session.end", {"end_reason": ""}), ("session.create", {"source": "cli", "model_config": {"_reset_from": "x"}}),
           ("session.lifecycle", {"x": 1}), ("transcript.append", {"messages": [{"role": "narrator"}]})]
    for operation, payload in bad:
        with refused("invalid_params"):
            worker.persist(operation, payload, sequence=1)
    assert last_sequence(store) == 0


def test_title_source_activity_billing_prompt_tools_and_sidecars_land_on_the_session(store):
    worker = Worker(store)
    assert worker.set_session_title_source(source=TitleSource.LLM) is False
    assert worker.set_session_title(title="Named", source=TitleSource.USER) == WorkerTitleResult(value=True)
    assert worker.set_session_title_source(source=TitleSource.LLM) is True
    worker.touch_session_activity(activity=WorkerActivity(ts=STAMP, description="tool: x", provenance="tool"))
    worker.touch_session_activity(activity=WorkerActivity(ts=STAMP - 60, description="old", provenance="model"))
    worker.clear_session_activity()
    worker.set_session_system_prompt(system_prompt="be brief")
    pin = {"version": "v1", "tools": [{"name": "t"}], "delegation_backend": "local"}
    worker.set_session_tool_pin(tool_pin=pin)
    worker.patch_session_sidecars(patch={"_context_route": {"r": 1}, "_worktrees": ["w"], "_usage_anchor": 3})
    worker.patch_session_sidecars(patch={"_usage_anchor": None})
    worker.set_session_billing_route(route=WorkerBillingRoute(provider="p", base_url="https://b", billing_mode="m"))
    record = store.sessions.get(SESSION)
    assert (record.title, record.title_source) == ("Named", TitleSource.LLM)
    assert (record.last_activity_at, record.last_activity_description, record.last_activity_provenance) == (
        STAMP, "", "unknown")
    assert (record.system_prompt, record.tool_pin) == ("be brief", pin)
    config = dict(record.model_config)
    assert (config.get("_context_route"), config.get("_worktrees"), "_usage_anchor" in config) == ({"r": 1}, ["w"], False)
    assert {"_context_route", "_worktrees"} <= SIDECAR_KEYS
    assert raw(store, "SELECT entry, billing_provider, billing_base_url, billing_mode FROM usage WHERE session_id = ?",
               (SESSION,)) == [("route", "p", "https://b", "m")]


def test_an_always_write_operation_moves_the_revision_even_when_nothing_changed(store):
    worker = Worker(store)
    start = revision(store)
    assert worker.compression_watermark() == 0
    assert revision(store) == start
    worker.set_session_system_prompt(system_prompt=None)
    worker.set_session_tool_pin(tool_pin=None)
    worker.clear_session_activity()
    assert revision(store) == start + 3


def test_create_fills_unset_facets_merges_beside_a_child_marker_and_refuses_foreign_identity(store):
    worker = Worker(store, NewSession(session_id=SESSION, source="cli", session_key="peer"))
    with refused("permission_denied"):
        worker.create_session(sequence=1, source="tui")
    with refused("permission_denied"):
        worker.create_session(sequence=1, source="cli", session_key="other")
    assert worker.create_session(sequence=1, source="cli", session_key="peer", model="m1",
                                 model_config={"max_tokens": 5}) == SESSION
    record = store.sessions.get(SESSION)
    assert (record.model, record.session_key, dict(record.model_config).get("max_tokens")) == ("m1", "peer", 5)


def test_end_lifecycle_api_content_user_content_and_roles(store):
    worker = Worker(store)
    store.sessions.create(NewSession(session_id=OTHER, source="cli"))
    assert worker.session_lifecycle() is SessionLifecycleStatus.EMPTY
    first = store.messages.append(SESSION, NewMessage("user", "first", timestamp=STAMP))
    structured = store.messages.append(SESSION, NewMessage("user", [{"z": 1, "a": 2}], timestamp=STAMP))
    foreign = store.messages.append(OTHER, NewMessage("user", "theirs", timestamp=STAMP))
    # Structured content matches on its stored encoding: the receipt's canonical payload sorted the keys.
    assert worker.set_latest_user_api_content(content=[{"z": 1, "a": 2}], api_content="x") == 0
    assert worker.set_message_api_content(row_id=first, content="first", api_content="sent") == 1
    assert worker.set_message_api_content(row_id=foreign, content="theirs", api_content="sent") == 0
    assert worker.set_user_message_content(row_id=first, content="edited", display_metadata={"k": 1}) == 1
    assert worker.set_user_message_content(row_id=foreign, content="edited") == 0
    rows = store.messages.read_transcript(SESSION)
    assert [(r.content, r.api_content) for r in rows] == [("edited", None), ([{"z": 1, "a": 2}], None)]
    assert rows[0].display_metadata == {"k": 1} and rows[1].id == structured
    assert (worker.latest_conversation_role(), worker.message_role(row_id=first),
            worker.message_role(row_id=foreign)) == ("user", "user", None)
    worker.end_session(end_reason="user_exit")
    worker.end_session(end_reason="other")
    assert store.sessions.get(SESSION).end_reason == "user_exit"


# ── transcript.append ────────────────────────────────────────────────────────


def test_transcript_append_replays_repairs_and_guards(store):
    worker = Worker(store)
    store.sessions.create(NewSession(session_id=OTHER, source="cli"))
    foreign = store.messages.append(OTHER, NewMessage("assistant", "theirs", timestamp=STAMP))
    first = worker.ident()
    batch = [msg("user", "q"), msg("assistant", "")]
    result = store.worker_executions.append_transcript(**first, messages=batch)
    assert result.count == 2
    assert store.worker_executions.append_transcript(**first, messages=batch) == result
    blank = result.annotations[1].row_id
    repaired = worker.append_transcript(messages=[msg("assistant", "a", _row_id=blank)])
    assert (repaired.count, repaired.annotations[0].row_id) == (0, blank)
    assert contents(store) == ["q", "a"]
    with refused("permission_denied"):
        worker.append_transcript(sequence=3, messages=[msg("assistant", "x", _row_id=foreign)])
    with refused("permission_denied"):
        worker.append_transcript(sequence=3, messages=[msg("assistant", "x", _row_id=10**9)])
    store.sessions.end(SESSION, END_REASON_COMPRESSION)
    with pytest.raises(CompressionClosed):
        worker.append_transcript(sequence=3, messages=[])
    assert last_sequence(store) == 2
    assert contents(store) == ["q", "a"]


# ── compression state and reads ──────────────────────────────────────────────


def test_cooldown_counters_watermark_and_reopen(store):
    worker = Worker(store)
    worker.record_compression_cooldown(cooldown=WorkerCooldown(cooldown_until=STAMP + 10, error="boom"))
    assert store.messages.read_compression_cooldown_snapshot(SESSION).until == STAMP + 10
    with pytest.raises(CooldownRestoreRefused):
        worker.restore_compression_cooldown(
            sequence=2, snapshot=WorkerCooldownSnapshot(session_exists=False, cooldown_until=None, error=None))
    worker.clear_compression_cooldown(sequence=2)
    assert store.messages.read_compression_cooldown_snapshot(SESSION).until is None
    worker.set_compression_fallback_streak(streak=3)
    worker.set_compression_ineffective_count(count=2)
    worker.set_compression_recovery_deadline(deadline=-5.0)
    lineage = store.lineage
    assert (lineage.compression_fallback_streak(SESSION), lineage.compression_ineffective_count(SESSION),
            lineage.compression_recovery_deadline(SESSION)) == (3, 2, 0.0)
    # The deadline is stored as sent; the owner's read clamps it.
    assert raw(store, "SELECT compaction_recovery_deadline FROM session_runtime WHERE session_id = ?",
               (SESSION,)) == [(-5.0,)]
    row = store.messages.append(SESSION, NewMessage("user", "x", timestamp=STAMP))
    assert worker.compression_watermark() == row
    assert worker.reopen_orphaned_compression() is False


def test_compression_reads_authorize_and_equal_the_owner_reads(store):
    worker = Worker(store)
    store.sessions.create(NewSession(session_id=OTHER, source="cli"))
    store.messages.append(SESSION, NewMessage("user", "hello", timestamp=STAMP))
    for verb, extra in (("compression_session_context", {}), ("compression_lineage_view", {}),
                        ("compression_history", dict.fromkeys(("include_ancestors", "include_inactive",
                                                               "repair_alternation", "include_row_ids",
                                                               "include_compacted"), False))):
        with refused("permission_denied"):
            getattr(worker, verb)(sequence=1, target_session_id=OTHER, **extra)
    context = worker.compression_session_context(sequence=1, target_session_id=SESSION)
    assert (context["id"], context["source"], context["started_at"]) == (
        SESSION, "cli", store.sessions.get(SESSION).started_at)
    view = worker.compression_lineage_view(target_session_id=SESSION)
    assert (view.readable_ids, view.tip, view.identity) == ((SESSION,), SESSION, (False, "cli"))
    history = worker.compression_history(target_session_id=SESSION, include_ancestors=False, include_inactive=False,
                                         repair_alternation=False, include_row_ids=False, include_compacted=False)
    expected = store.messages.read_conversation(SESSION, ConversationRequest(view=TranscriptView.ACTIVE))
    assert history == tuple(m.as_openai_message() for m in expected)
    # A read is a receipt whose replay is the recorded row.
    store.sessions.set_title(SESSION, "renamed")
    assert worker.compression_session_context(sequence=1, target_session_id=SESSION) == context


def test_compaction_is_the_messages_compact_inside_the_receipt(store):
    worker = Worker(store)
    store.messages.append_batch(SESSION, [NewMessage("user", c, timestamp=STAMP) for c in ("a", "b", "keep")])
    compaction = WorkerCompaction(messages=[msg("assistant", "summary"), msg("user", "keep")], tail_count=1,
                                  model_config_patch={"_usage_anchor": 5})
    result = worker.compact_transcript(sequence=1, compaction=compaction)
    assert contents(store) == ["summary", "keep"]
    assert result.value == 2 and len(result.annotations) == 2
    assert store.sessions.get(SESSION).model_config.get("_usage_anchor") == 5
    assert worker.compact_transcript(sequence=1, compaction=compaction) == result
    with refused("invalid_params"):
        worker.compact_transcript(sequence=2, compaction=WorkerCompaction(messages=[], model_config_patch={"x": 1}))


# ── publication ──────────────────────────────────────────────────────────────


def _local_conversation(store: Any) -> tuple[str, str]:
    """A local conversation whose creation receipt and route target its creation id; returns (id, route)."""
    logical, route = local_session_id("profile-a", "uid:1", "req-1"), "agent:main:local:1"
    store.sessions.create(NewSession(session_id=SessionId(logical), source="cli", chat_id=logical, user_id="uid:1",
                                     session_key=route))
    receipt = {"session_id": logical, "profile_id": "profile-a", "principal_id": "uid:1", "request_id": "req-1",
               "route": route, "entry": {"session_id": logical, "origin": "local"}}
    raw(store, "INSERT INTO receipts(key, kind, result_json, created_at) VALUES (?, 'create', ?, 0)",
        ("create:" + logical, json.dumps(receipt)))
    raw(store, "INSERT INTO routes(route_scope, session_key, entry_text, session_ref, updated_at) "
               "VALUES ('', ?, ?, ?, 0)", (route, json.dumps(receipt["entry"]), logical))
    return logical, route


def test_publication_moves_the_conversation_target_automation_and_worker_in_one_receipt(store):
    logical, route = _local_conversation(store)
    worker = Worker.__new__(Worker)
    worker.store, worker.session, worker.sequence = store, SessionId(logical), 0
    worker.epoch = raw(store, "INSERT INTO epochs(epoch, instance_id, started_at) VALUES (1, 'i', 0) RETURNING epoch")[0][0]
    store.worker_executions.register(epoch=worker.epoch, execution_id=EXECUTION, session_id=SessionId(logical),
                                     generation=0, kind=WorkerKind.COMPUTE, adoption_secret=SECRET)
    store.messages.append_batch(SessionId(logical), [NewMessage("user", "a", timestamp=STAMP)])
    mark = store.messages.active_watermark(SessionId(logical)).last_active
    store.messages.append_batch(SessionId(logical), [NewMessage("user", "late", timestamp=STAMP)])
    raw(store, "INSERT INTO state_meta(key, value) VALUES (?, ?)", (f"goal:{logical}", json.dumps({"goal": "ship"})))
    assert worker.acquire_compression_lock(lease=WorkerTurnLease(holder=HOLDER, ttl_seconds=300.0)) is True
    publication = WorkerCompressionPublication(child_session_id=CHILD, source="cli",
                                               messages=[msg("assistant", "summary")], compression_lock_holder=HOLDER,
                                               watermark=mark)
    result = worker.publish_compression_child(sequence=2, publication=publication)
    assert (result.parent, result.session_id) == (logical, CHILD)
    assert contents(store, CHILD) == ["summary", "late"]
    assert result.annotations[0].row_id == store.messages.read_transcript(CHILD)[0].id
    assert store.sessions.get(SessionId(logical)).end_reason == END_REASON_COMPRESSION
    stored = json.loads(raw(store, "SELECT result_json FROM receipts WHERE key = ?", ("create:" + logical,))[0][0])
    assert (stored["lineage"], stored["entry"]["session_id"]) == ([logical, CHILD], CHILD)
    assert raw(store, "SELECT json_extract(entry_text, '$.session_id'), session_ref FROM routes WHERE session_key = ?",
               (route,)) == [(CHILD, CHILD)]
    assert json.loads(raw(store, "SELECT value FROM state_meta WHERE key = ?", (f"goal:{CHILD}",))[0][0])["goal"] == "ship"
    assert GoalState.from_json(raw(store, "SELECT value FROM state_meta WHERE key = ?",
                                   (f"goal:{logical}",))[0][0]).status == "cleared"
    assert store.worker_executions.execution_session(execution_id=EXECUTION) == CHILD
    assert store.worker_executions.claim_origin(execution_id=EXECUTION, session_id=CHILD) == logical
    # The lost-acknowledgement retry addressed to the parent replays; the worker now writes on the child.
    assert worker.publish_compression_child(sequence=2, publication=publication) == result
    worker.session = CHILD
    assert worker.compression_lock_holder(sequence=3) is None


def test_publication_refusals_commit_nothing(store):
    worker = Worker(store, NewSession(session_id=SESSION, source="cli", cwd="/work"))
    store.messages.append(SESSION, NewMessage("user", "a", timestamp=STAMP))
    assert worker.acquire_compression_lock(lease=WorkerTurnLease(holder=HOLDER, ttl_seconds=300.0)) is True
    base = dict(child_session_id=CHILD, source="cli", messages=[msg("assistant", "s")], compression_lock_holder=HOLDER)
    for overrides, reason in (({"cwd": "/elsewhere"}, "permission_denied"), ({"source": "tui"}, "permission_denied"),
                              ({"model_config": {"_reset_from": "x"}}, "permission_denied"),
                              ({"lease_ttl_seconds": 0.0}, "invalid_params")):
        with refused(reason):
            worker.publish_compression_child(sequence=2, publication=WorkerCompressionPublication(**base | overrides))
    assert (store.sessions.get(CHILD), last_sequence(store)) == (None, 1)
    assert store.sessions.get(SESSION).ended_at is None


def test_compression_append_writes_under_the_turn_lease_with_its_ttl(store):
    worker = Worker(store)
    assert store.coordination.try_acquire_turn_lease(session_id=SESSION, holder="live", ttl_seconds=300.0) is True
    result = worker.append_compression_transcript(messages=[msg("user", "x")], compression_lock_holder=None,
                                                  turn_lease_holder="live", turn_lease_ttl_seconds=30.0)
    assert result.count == 1 and contents(store) == ["x"]
    with pytest.raises(TurnLeaseLost):
        worker.append_compression_transcript(sequence=2, messages=[], compression_lock_holder=None,
                                             turn_lease_holder="gone", turn_lease_ttl_seconds=30.0)
    with refused("invalid_params"):
        worker.append_compression_transcript(sequence=2, messages=[], compression_lock_holder=None,
                                             turn_lease_holder=None, turn_lease_ttl_seconds=0.0)
    assert last_sequence(store) == 1


# ── payload shapes, stored text, spilled candidates, queued usage ─────────────


def test_a_non_text_role_or_title_source_is_invalid_params(store):
    worker = Worker(store)
    with refused("invalid_params"):
        worker.persist("transcript.append", {"messages": [{"role": ["user"], "content": "text"}]}, sequence=1)
    for source in ({}, ["user"]):
        with refused("invalid_params"):
            worker.persist("session.title", {"title": "t", "source": source}, sequence=1)
        with refused("invalid_params"):
            worker.persist("session.title_source", {"source": source}, sequence=1)
    assert last_sequence(store) == 0


def test_the_context_carries_the_stored_origin_text_a_create_accepts(store):
    worker = Worker(store, NewSession(session_id=SESSION, source="cli", origin={"chat": "\u6771\u4eac"}))
    context = worker.compression_session_context(target_session_id=SESSION)
    assert "\\u6771" in context["origin_json"]
    assert worker.create_session(source="cli", origin_json=context["origin_json"]) == SESSION


def test_a_spilled_title_refusal_still_authorizes_its_candidate(store):
    worker = Worker(store)
    candidate = "x" * 69_000
    assert worker.set_session_title(title=candidate, source=TitleSource.USER).title_candidate == candidate
    assert raw(store, "SELECT result_text IS NULL, title_candidate = ? FROM run_receipts WHERE run_id = ? "
                      "AND sequence = 1", (candidate, EXECUTION)) == [(1, 1)]
    assert worker.next_session_title(base_title=candidate) == candidate


def _queue(store: Any, calls: int = 5, tokens: int = 13) -> None:
    store.usage.queue_usage(SESSION, UsageDelta(tokens=TokenCounts(input_tokens=tokens), api_call_count=calls))


def test_queued_usage_rides_the_worker_append_ahead_of_its_rows_and_survives_a_rollback(store):
    worker = Worker(store)
    _queue(store)
    with pytest.raises(TurnLeaseLost):
        worker.append_transcript(messages=[msg("user", "late")], turn_lease_holder="gone")
    assert raw(store, "SELECT COUNT(*) FROM usage WHERE session_id = ?", (SESSION,)) == [(0,)]
    assert store.holder().usage_buffer.pending() == 1 and store.holder().usage_buffer.in_flight() == 0
    assert worker.append_transcript(sequence=1, messages=[msg("user", "ok")]).count == 1
    assert raw(store, "SELECT entry, api_calls, input_tokens FROM usage WHERE session_id = ?", (SESSION,)) == [
        ("call", 5, 13)]
    assert store.holder().usage_buffer.pending() == store.holder().usage_buffer.in_flight() == 0
    # A worker route write drains the queue first, as the owner's does: the older call stays ahead of the route.
    _queue(store, calls=1, tokens=1)
    worker.set_session_billing_route(route=WorkerBillingRoute(provider="p", base_url="https://b", billing_mode="m"))
    assert [row[0] for row in raw(store, "SELECT entry FROM usage WHERE session_id = ? ORDER BY id", (SESSION,))] == [
        "call", "call", "route"]


def test_a_refused_nested_write_returns_its_flushed_usage_to_the_queue(store):
    Worker(store)
    _queue(store)
    holder = store.holder()
    with _session.usage_flushes(holder.usage_buffer):
        def write(conn: Any) -> None:
            receipt = _session._ReceiptHolder(holder, conn)
            with pytest.raises(RuntimeError):
                receipt.write(lambda _c: (_ for _ in ()).throw(RuntimeError("refused")), flush_usage=True)
            assert holder.usage_buffer.pending() == 1 and holder.usage_buffer.in_flight() == 0
        holder.write(write)
    assert raw(store, "SELECT COUNT(*) FROM usage") == [(0,)] and holder.usage_buffer.pending() == 1


def test_the_session_context_includes_queued_usage(store):
    worker = Worker(store)
    _queue(store)
    context = worker.compression_session_context(target_session_id=SESSION)
    assert (context["api_call_count"], context["input_tokens"]) == (5, 13)


def test_the_readable_ids_take_a_constant_statement_count_in_the_chain_length(store):
    worker = Worker(store)
    worker.compression_session_context(target_session_id=SESSION)
    counts, tip = [], SESSION
    for length in range(1, 5):
        store.sessions.end(tip, END_REASON_COMPRESSION)
        child = SessionId(f"sess-cont-{length}")
        store.sessions.create(NewSession(session_id=child, source="cli", parent_session_id=tip))
        tip = child
        with counted() as seen:
            assert worker.compression_session_context(target_session_id=tip)["id"] == tip
        counts.append(len(seen))
    assert len(set(counts)) == 1, counts


# ── statement budgets (G1) ───────────────────────────────────────────────────


def _append_count(store: Any, worker: Worker, rows: int) -> int:
    batch = [msg("user" if i % 2 == 0 else "assistant", f"m{i}") for i in range(rows)]
    with counted() as seen:
        assert worker.append_transcript(messages=batch).count == rows
    return len(seen)


def test_a_transcript_append_is_constant_in_the_batch_size(store):
    worker = Worker(store)
    _append_count(store, worker, 1)                 # warm the holder and the read pool
    one, many = _append_count(store, worker, 1), _append_count(store, worker, 40)
    assert one == many <= 14, (one, many)


def test_a_session_write_and_a_read_receipt_run_a_bounded_statement_count(store):
    worker = Worker(store)
    worker.set_session_system_prompt(system_prompt="warm")
    with counted() as prompt:
        worker.set_session_system_prompt(system_prompt="be brief")
    with counted() as context:
        worker.compression_session_context(target_session_id=SESSION)
    # + the page cache drop every non-page receipt runs (main 4c0afd288f6)
    assert len(prompt) <= 16 and len(context) <= 24, (len(prompt), len(context))


def test_a_publication_is_constant_in_the_handoff_size(store):
    counts = []
    for size, child in ((1, "sess-c1"), (12, "sess-c2")):
        sid = SessionId(f"sess-p{size}")
        store.sessions.create(NewSession(session_id=sid, source="cli"))
        epoch = raw(store, "INSERT INTO epochs(epoch, instance_id, started_at) SELECT COALESCE(MAX(epoch), 0) + 1, "
                           "'i', 0 FROM epochs RETURNING epoch")[0][0]
        eid = f"exec-{size}"
        store.worker_executions.register(epoch=epoch, execution_id=eid, session_id=sid, generation=0,
                                         kind=WorkerKind.COMPUTE, adoption_secret=SECRET)
        ident = {"epoch": epoch, "execution_id": eid, "session_id": sid, "generation": 0}
        store.worker_executions.acquire_compression_lock(**ident, sequence=1,
                                                         lease=WorkerTurnLease(holder=HOLDER, ttl_seconds=300.0))
        publication = WorkerCompressionPublication(
            child_session_id=SessionId(child), source="cli", compression_lock_holder=HOLDER,
            messages=[msg("user" if i % 2 == 0 else "assistant", f"s{i}") for i in range(size)])
        with counted() as seen:
            store.worker_executions.publish_compression_child(**ident, sequence=2, publication=publication)
        counts.append(len(seen))
    assert counts[0] == counts[1], counts
