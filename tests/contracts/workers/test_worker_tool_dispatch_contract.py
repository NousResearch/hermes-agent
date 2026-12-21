"""Contract suite for a managed worker's durable tool-dispatch evidence: ``WorkerSessionVerbs.record_tool_dispatch`` (operation ``tool.dispatch``) and ``WorkerReceiptReads.tool_dispatches``.

The worker commits one ``tool.dispatch`` receipt immediately before it invokes a tool handler (``agent/tool_dispatch_evidence.py``); the receipt is the only proof a later reader has that the call may have run. Every case writes through the receipted verb or ``persist_operation`` and reads back through ``tool_dispatches``.
"""

from __future__ import annotations

import pytest

from persistence import ExecutionGeneration, SessionId
from persistence.conversation.sessions import NewSession
from persistence.workers.executions import WorkerExecutionId
from persistence.workers.receipts import WorkerToolDispatch
from tests.contracts.conftest import require_capability, require_failpoints
from tests.contracts._reference._authority import InjectedFailure, authority_state
from tests.contracts._reference.workers.receipt import WRITE_FAILPOINT
from tests.contracts.workers._support import EXECUTION, SESSION, begin_epoch, ident, last_sequence, refused, revision, user, worker

OTHER = SessionId("sess-dispatch-other")


def _dispatch(store, epoch, call_id="call-1", name="terminal", **overrides):
    return store.worker_executions.record_tool_dispatch(**ident(epoch, **overrides), tool_call_id=call_id, tool_name=name)


def test_a_dispatch_is_a_receipt_a_reader_sees_and_no_session_write(backend, scope_a):
    store, epoch = worker(backend, scope_a)
    before = revision(store)
    record = _dispatch(store, epoch)
    assert isinstance(record, WorkerToolDispatch)
    assert (record.execution_id, record.session_id, record.generation, record.sequence, record.tool_call_id, record.tool_name) == (
        EXECUTION, SESSION, ExecutionGeneration(0), 1, "call-1", "terminal")
    assert isinstance(record.dispatched_at, float) and record.dispatched_at > 0
    # The receipt advances the stream but changes no session state a client compares revisions on.
    assert (last_sequence(backend, scope_a, epoch), revision(store)) == (1, before)
    assert store.worker_executions.tool_dispatches(session_id=SESSION) == (record,)
    assert store.messages.read_transcript(SESSION) == ()


def test_an_exact_retry_returns_the_stored_record_without_a_second_one(backend, scope_a):
    store, epoch = worker(backend, scope_a)
    first = _dispatch(store, epoch)
    # A lost acknowledgement: the worker resends the same sequence and payload.
    assert _dispatch(store, epoch) == first
    assert store.worker_executions.tool_dispatches(session_id=SESSION) == (first,)
    assert last_sequence(backend, scope_a, epoch) == 1
    with refused("admission_conflict"):
        _dispatch(store, epoch, call_id="call-2")
    second = _dispatch(store, epoch, call_id="call-2", sequence=2)
    assert [d.tool_call_id for d in store.worker_executions.tool_dispatches(session_id=SESSION)] == ["call-1", "call-2"]
    assert second.sequence == 2


def test_the_wire_operation_and_the_typed_verb_share_one_receipt(backend, scope_a):
    store, epoch = worker(backend, scope_a)
    wire = store.worker_executions.persist_operation(**ident(epoch), operation="tool.dispatch",
                                                     payload={"tool_call_id": "call-1", "tool_name": "terminal"})
    assert set(wire) == {"tool_dispatch"}
    assert set(wire["tool_dispatch"]) == {"session_id", "tool_call_id", "tool_name", "dispatched_at"}
    typed = _dispatch(store, epoch)
    assert typed.dispatched_at == wire["tool_dispatch"]["dispatched_at"]
    assert store.worker_executions.tool_dispatches(session_id=SESSION) == (typed,)


@pytest.mark.parametrize("payload", [
    {"tool_call_id": "", "tool_name": "terminal"},
    {"tool_call_id": "call-1", "tool_name": ""},
    {"tool_call_id": "c" * 1025, "tool_name": "terminal"},
    {"tool_call_id": 7, "tool_name": "terminal"},
    {"tool_call_id": "call-1"},
    {"tool_call_id": "call-1", "tool_name": "terminal", "extra": 1},
    ["tool_call_id", "tool_name"],
])
def test_a_malformed_payload_commits_nothing(backend, scope_a, payload):
    store, epoch = worker(backend, scope_a)
    with refused("invalid_params"):
        store.worker_executions.persist_operation(**ident(epoch), operation="tool.dispatch", payload=payload)
    assert (last_sequence(backend, scope_a, epoch), store.worker_executions.tool_dispatches(session_id=SESSION)) == (0, ())


def test_the_receipt_fences_refuse_before_any_evidence(backend, scope_a):
    store, epoch = worker(backend, scope_a)
    store.sessions.create(NewSession(session_id=OTHER, source="contract"))
    with refused("permission_denied"):
        _dispatch(store, epoch, session_id=OTHER)
    with refused("stale_generation"):
        _dispatch(store, epoch, generation=1)
    with refused("not_found"):
        _dispatch(store, epoch, execution_id=WorkerExecutionId("ghost"))
    rotated = begin_epoch(backend, scope_a)
    with refused("stale_epoch"):
        _dispatch(store, epoch)
    with refused("stale_epoch"):
        _dispatch(store, rotated)
    assert store.worker_executions.tool_dispatches(session_id=SESSION) == ()
    assert store.worker_executions.tool_dispatches(session_id=OTHER) == ()


def test_evidence_outlives_the_execution_and_late_dispatches_are_refused(backend, scope_a):
    store, epoch = worker(backend, scope_a)
    record = _dispatch(store, epoch)
    store.worker_executions.append_transcript(**ident(epoch, sequence=2), messages=[user("after")])
    store.worker_executions.finish(**ident(epoch, sequence=3))
    # Finishing compacts read receipts only: the dispatch stays readable and replayable.
    assert store.worker_executions.tool_dispatches(session_id=SESSION) == (record,)
    assert _dispatch(store, epoch) == record
    with refused("stale_generation"):
        _dispatch(store, epoch, call_id="late", sequence=4)
    assert store.worker_executions.tool_dispatches(session_id=SESSION) == (record,)


def test_a_reader_after_a_crash_mid_tool_sees_the_dispatch(backend, scope_a):
    require_capability(backend, "reopen_durability")
    store, epoch = worker(backend, scope_a)
    record = _dispatch(store, epoch, call_id="call-inflight", name="write_file")
    # The worker dies inside the handler: no result row, no finish. A fresh open still holds the evidence.
    backend.reopen()
    fresh = backend.open(scope_a)
    assert fresh.worker_executions.tool_dispatches(session_id=SESSION) == (record,)
    assert fresh.messages.read_transcript(SESSION) == ()
    assert _dispatch(fresh, epoch, call_id="call-inflight", name="write_file") == record


def test_a_crash_before_the_receipt_leaves_no_evidence_then_the_retry_lands_once(backend, scope_a):
    require_failpoints(backend)
    store, epoch = worker(backend, scope_a)
    authority_state(backend, scope_a).failpoints.arm(WRITE_FAILPOINT)
    with pytest.raises(InjectedFailure):
        _dispatch(store, epoch)
    assert (last_sequence(backend, scope_a, epoch), store.worker_executions.tool_dispatches(session_id=SESSION)) == (0, ())
    record = _dispatch(store, epoch)
    assert store.worker_executions.tool_dispatches(session_id=SESSION) == (record,)


def test_the_read_lists_only_dispatch_receipts_of_the_session_in_stream_order(backend, scope_a):
    store, epoch = worker(backend, scope_a)
    first = _dispatch(store, epoch, call_id="call-a", name="read_file")
    store.worker_executions.append_transcript(**ident(epoch, sequence=2), messages=[user("between")])
    store.worker_executions.record_usage(**ident(epoch, sequence=3), input_tokens=1, api_call_count=1)
    second = _dispatch(store, epoch, call_id="call-b", name="patch", sequence=4)
    assert store.worker_executions.tool_dispatches(session_id=SESSION) == (first, second)
    assert store.worker_executions.tool_dispatches(session_id=SessionId("unknown")) == ()
