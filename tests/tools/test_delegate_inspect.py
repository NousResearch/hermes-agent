"""Durable result recovery is owner-scoped, bounded, and never consumes delivery."""

import asyncio
from contextlib import closing
import json
import os
import sqlite3
from types import SimpleNamespace

import pytest

from agent.subagents import background as ledger
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from persistence_assembly import open_persistence, store_location
from tools import delegate_task_tool


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    from gateway import session_context
    token = set_hermes_home_override(str(tmp_path))
    monkeypatch.setattr(session_context, "get_session_env", lambda name, default="": default)
    yield tmp_path
    reset_hermes_home_override(token)


def _saved(*, running=False, batch=False):
    record = {"delegation_id": "deleg_recover", "parent_session_id": "parent-before", "origin_ui_session_id": "ui-own",
              "session_key": "", "dispatched_at": 100.0, "goal": "recover this goal"}
    if batch:
        record.pop("goal")
        record.update(goals=["first", "second"], is_batch=True)
    ledger._persist_dispatch(record)
    if not running:
        result = {"status": "completed", "summary": "recovered answer", "tool_trace": "PRIVATE TRACE"}
        if batch:
            result = {"results": [{"task_index": 3, "status": "completed", "summary": "first answer"},
                                  {"task_index": 4, "status": "error", "error": "second failed"}]}
        ledger._persist_completion({"delegation_id": record["delegation_id"], "status": "completed",
                                    "completed_at": 200.0}, result)
    return record["delegation_id"]


def _inspect(parent, delegation_id="deleg_recover", *, native=False):
    args = {"action": "inspect", "delegation_id": delegation_id}
    if native:
        from run_agent import AIAgent
        return json.loads(AIAgent._dispatch_delegate_task(parent, args))
    return json.loads(delegate_task_tool.registry.dispatch("delegate_task", args, parent_agent=parent))


def _row():
    with closing(sqlite3.connect(store_location(ledger._scope()))) as conn:
        return conn.execute("SELECT * FROM async_delegations WHERE delegation_id='deleg_recover'").fetchone()


@pytest.mark.parametrize("owner", ["parent", "lineage", "ui"])
@pytest.mark.parametrize("native", [False, True])
def test_owner_recovers_finished_result_without_changing_row(monkeypatch, owner, native):
    _saved(batch=True)
    parent = SimpleNamespace(session_id="parent-before" if owner == "parent" else "parent-after")
    if owner == "lineage":
        parent.persistence = SimpleNamespace(lineage=SimpleNamespace(resolve_resume_target=lambda sid: "parent-after"))
    if owner == "ui":
        from gateway import session_context
        monkeypatch.setattr(session_context, "get_session_env", lambda name, default="": "ui-own")
    before = _row()
    out = _inspect(parent, native=native)
    assert out == {"delegation_id": "deleg_recover", "state": "completed", "goal": "first; second",
                   "dispatched_at": 100.0, "completed_at": 200.0, "delivery_state": "pending",
                   "results": [{"task_index": 3, "status": "completed", "summary": "first answer"},
                               {"task_index": 4, "status": "error", "summary": "second failed"}]}
    assert _row() == before


def test_foreign_and_missing_ids_are_indistinguishable():
    _saved()
    foreign = SimpleNamespace(session_id="foreign")
    out = _inspect(foreign)
    assert out == _inspect(foreign, "absent")
    assert "not found" in out["error"].lower()
    assert "error" in _inspect(SimpleNamespace(session_id=""))


def test_summary_redacted_before_bounding_and_private_fields_omitted():
    _saved()
    # A synthetic PEM straddles the cap; redaction must see the entire value before slicing.
    summary = "prefix " + "-----BEGIN PRIVATE KEY-----\n" + "synthetic-body\n" * 600 + "-----END PRIVATE KEY-----"
    with closing(sqlite3.connect(store_location(ledger._scope()))) as conn, conn:
        conn.execute("UPDATE async_delegations SET task_json=?,result_json=? WHERE delegation_id='deleg_recover'",
                     (json.dumps({"goal": "g" * 5000}), json.dumps({"summary": summary + "\n" + "tail " * 2000,
                       "transcript": "PRIVATE TRACE", "tool_trace": "PRIVATE TRACE"})))
    before = _row()
    out = _inspect(SimpleNamespace(session_id="parent-before"))
    assert len(out["goal"]) <= 1000
    assert len(out["results"][0]["summary"]) <= 4000
    assert "prefix" in out["results"][0]["summary"]
    assert "synthetic-body" not in json.dumps(out)
    assert "PRIVATE TRACE" not in json.dumps(out)
    assert _row() == before


def test_running_inspect_returns_only_running_state():
    _saved(running=True)
    before = _row()
    assert _inspect(SimpleNamespace(session_id="parent-before")) == {"state": "running"}
    assert _row() == before


def test_non_string_and_oversized_ids_fail_cleanly():
    _saved()
    parent = SimpleNamespace(session_id="parent-before")
    assert "requires delegation_id" in _inspect(parent, 123)["error"]  # type: ignore[arg-type]
    assert "requires delegation_id" in _inspect(parent, None)["error"]  # type: ignore[arg-type]
    assert _inspect(parent, "x" * 513) == _inspect(parent, "absent")


def test_split_unit_goal_filters_by_task_indexes():
    record = {"delegation_id": "deleg_split", "parent_session_id": "parent-before", "origin_ui_session_id": "",
              "session_key": "", "dispatched_at": 100.0, "goals": ["zero", "one", "two"], "is_batch": True,
              "task_indexes": [1]}
    ledger._persist_dispatch(record)
    ledger._persist_completion({"delegation_id": "deleg_split", "status": "completed", "completed_at": 200.0},
                               {"results": [{"task_index": 1, "status": "completed", "summary": "unit one"}]})
    out = _inspect(SimpleNamespace(session_id="parent-before"), "deleg_split")
    assert out["goal"] == "one"
    assert out["results"] == [{"task_index": 1, "status": "completed", "summary": "unit one"}]


def test_inspect_action_exempt_from_subagent_spawn_cap_and_read_only():
    from agent.tool_guardrails import (
        LoopCapConfig, ToolCallGuardrailConfig, ToolCallGuardrailController,
        _READ_ONLY_ACTIONS, _subagent_spawn_count,
    )

    assert "inspect" in _READ_ONLY_ACTIONS
    assert _subagent_spawn_count({"action": "inspect", "delegation_id": "deleg_recover"}) == 0
    assert _subagent_spawn_count({"action": "inspect", "tasks": [{"goal": "x"}]}) == 0

    guard = ToolCallGuardrailController(ToolCallGuardrailConfig(loop_caps=LoopCapConfig(max_subagents=1)))
    assert guard.before_call("delegate_task", {"goal": "spawn one"}).action == "allow"
    # Per-turn cap is now reached (1/1): another spawn blocks, but inspect is still allowed.
    blocked = guard.before_call("delegate_task", {"goal": "spawn two"})
    assert blocked.code == "loop_subagent_cap"
    assert guard.before_call("delegate_task", {"action": "inspect", "delegation_id": "deleg_recover"}).action == "allow"


def test_worker_inspect_runs_off_loop_across_executions_and_compression_without_poisoning_outbox(tmp_path, monkeypatch):
    from agent import runtime_session_store
    from agent.runtime_session_store import RuntimeSessionStore, WorkerPersistenceError, WorkerRPCRefused
    from agent.subagents import worker_ledger as worker
    from gateway.session_worker_delegation import persist_worker_delegation
    from persistence.conversation.sessions import NewSession
    from persistence.core.errors import AuthorityRefusal
    from persistence.core.fences import AuthorityEpoch, ExecutionGeneration
    from persistence.core.identity import SessionId
    from persistence.workers.executions import WorkerExecutionId, WorkerKind

    _saved()
    # Save a second delegation owned by an unrelated conversation.
    ledger._persist_dispatch({
        "delegation_id": "deleg_foreign", "parent_session_id": "other-session", "origin_ui_session_id": "",
        "session_key": "", "dispatched_at": 100.0, "goal": "foreign secret",
    })
    ledger._persist_completion({"delegation_id": "deleg_foreign", "status": "completed", "completed_at": 200.0},
                               {"status": "completed", "summary": "foreign answer"})

    owner_store = open_persistence(ledger._scope())
    try:
        owner_store.sessions.create(NewSession(session_id=SessionId("parent-before"), source="cli"))
        owner_store.sessions.end(SessionId("parent-before"), reason="compression")
        owner_store.sessions.create(NewSession(session_id=SessionId("parent-after"), source="cli",
                                               parent_session_id=SessionId("parent-before")))
        owner_store.sessions.create(NewSession(session_id=SessionId("other-session"), source="cli"))
        with closing(sqlite3.connect(store_location(ledger._scope()))) as conn, conn:
            conn.execute("UPDATE async_delegations SET owner_execution_id='exec-before' WHERE delegation_id='deleg_recover'")
            conn.execute("UPDATE async_delegations SET owner_execution_id='exec-other' WHERE delegation_id='deleg_foreign'")
        epoch = AuthorityEpoch(owner_store.runtime.begin_epoch(instance_id="owner-test"))
        owner_store.worker_executions.register(
            epoch=epoch, execution_id=WorkerExecutionId("exec-after"), session_id=SessionId("parent-after"),
            generation=ExecutionGeneration(0), kind=WorkerKind.COMPUTE, adoption_secret="adoption-secret-value")

        before = _row()
        rpc_calls = []

        def rpc(method, **params):
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                pass
            else:
                raise WorkerRPCRefused("synchronous_rpc_on_event_loop")
            assert method == "worker.persist"
            rpc_calls.append((params["operation"], params["payload"]))
            try:
                if params["operation"].startswith("delegation."):
                    return persist_worker_delegation(
                        owner_store,
                        epoch=params["epoch"], execution_id=params["execution_id"], session_id=params["session_id"],
                        generation=params["generation"], sequence=params["sequence"], operation=params["operation"],
                        payload=params["payload"], worker_pid=params["pid"], worker_birth=params["birth"])
                return dict(owner_store.worker_executions.persist_operation(
                    epoch=params["epoch"], execution_id=params["execution_id"], session_id=params["session_id"],
                    generation=params["generation"], sequence=params["sequence"], operation=params["operation"],
                    payload=params["payload"]))
            except AuthorityRefusal as exc:
                raise WorkerPersistenceError(exc.reason) from exc

        def forbidden():
            pytest.fail("worker inspect opened local ledger")

        monkeypatch.setattr(runtime_session_store, "_worker_process", True)
        monkeypatch.setattr(worker, "_store", None)
        monkeypatch.setattr(ledger, "_ledger", forbidden)

        scope = {"profile_id": "default", "session_id": "parent-after", "execution_id": "exec-after",
                 "generation": 0, "epoch": epoch, "pid": os.getpid(), "birth": 1700000000.0}
        store = RuntimeSessionStore(rpc, scope, tmp_path / "worker-outbox")
        parent = SimpleNamespace(session_id="parent-after", persistence=None)

        async def run_on_event_loop():
            recovered = _inspect(parent, "deleg_recover")
            foreign = _inspect(parent, "deleg_foreign")
            absent = _inspect(parent, "absent")
            oversized = _inspect(parent, "x" * 513)
            return recovered, foreign, absent, oversized

        recovered, foreign, absent, oversized = asyncio.run(run_on_event_loop())

        assert recovered["delegation_id"] == "deleg_recover"
        assert recovered["goal"] == "recover this goal"
        assert recovered["results"][0]["summary"] == "recovered answer"
        assert recovered["delivery_state"] == "pending"
        assert foreign == absent == oversized
        assert "not found" in foreign["error"].lower()
        assert [op for op, _ in rpc_calls] == ["delegation.inspect"] * 3
        assert store.journal["pending"] == []
        assert store.failure is None

        # Outbox stays healthy after missing/foreign lookups: subsequent turn persistence succeeds.
        assert store.acquire_session_turn_lease("parent-after", "holder-1", ttl_seconds=60.0) is True
        assert store.refresh_session_turn_lease("parent-after", "holder-1", ttl_seconds=60.0) is True
        assert store.append_messages_batch(
            "parent-after", [{"role": "user", "content": "continued turn", "timestamp": 1700000200.0}]) == 1
        assert store.journal["pending"] == []
        assert _row() == before
    finally:
        owner_store.close()
