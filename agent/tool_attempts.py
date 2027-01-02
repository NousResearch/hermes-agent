"""Bind registry attempts to the flushed assistant request, never to the agent's next turn."""

from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock
from uuid import uuid4

from agent import turn_tool_tally
from agent.agent_init_session import agent_interface
from session_rules.turns import TOOL_CALL_UIDS, coalesce_tool_call_id, message_uid_or_none
from tools.context import CallIds, ToolNotStarted, before_tool_handler, is_interrupted

_request_call_uids: ContextVar[dict[str, str] | None] = ContextVar("request_call_uids", default=None)


def request_tool_call_uid(call_id: str) -> str | None:
    """The occurrence already persisted for this batch, if the caller has one."""
    return (_request_call_uids.get() or {}).get(call_id)


def bind_attempt_recorder(dispatch):
    """Carry this request's recorder into ``dispatch`` wherever middleware runs it: a continuation resumed on
    a worker thread starts with an empty context, and a handler must not start there unrecorded."""
    record = before_tool_handler.get()
    if record is None:
        return dispatch

    def bound(*args, **kwargs):
        token = before_tool_handler.set(record)
        try:
            return dispatch(*args, **kwargs)
        finally:
            before_tool_handler.reset(token)

    return bound


@contextmanager
def record_tool_attempts(agent, request):
    lease = getattr(agent, "_active_session_turn_lease_holder", None)
    store = agent_interface(agent) if lease and not getattr(agent, "_persist_disabled", False) else None
    session_id = getattr(agent, "session_id", None)
    message_uid = message_uid_or_none(request)
    call_ids = {coalesce_tool_call_id(tc) for tc in request.get("tool_calls") or ()}
    calls = dict(request.get(TOOL_CALL_UIDS) or {})
    # Captured now: a timed-out worker refused after the turn ended must not book into the next turn.
    tally = getattr(agent, "_turn_tool_tally", None)
    lock = Lock()
    closed = False
    failure = None

    def check_active() -> None:
        with lock:
            if closed or failure is not None:
                raise ToolNotStarted("Tool not started: request no longer active")
        if getattr(agent, "_interrupt_requested", False) or is_interrupted():
            raise ToolNotStarted("Tool not started: interrupted")

    def write(call_id: str) -> None:
        nonlocal failure
        check_active()
        try:
            uid = calls.get(call_id)
            if not (store is not None and message_uid and isinstance(uid, str) and store.messages.record_tool_attempt(
                session_id, message_uid=message_uid, call_id=call_id, call_uid=uid,
                attempt_uid=uuid4().hex, turn_lease_holder=lease,
            )):
                raise RuntimeError("Tool request no longer matches the transcript")
        except Exception as exc:
            from storage_errors import classify_persistence_error
            # Stop later segments now, but never publish a timed-out worker's error to a new turn.
            with lock:
                if not closed and failure is None:
                    failure = classify_persistence_error(exc)
                    agent._last_persistence_error_cause = failure
                    agent._incremental_persistence_failed = True
            raise ToolNotStarted("Tool not started: could not record dispatch") from exc
        check_active()

    def record(ids: CallIds) -> None:
        call_id = ids.tool_call_id
        if ids.session_id != session_id or not call_id or call_id not in call_ids:
            return
        try:
            write(call_id)
        except ToolNotStarted:
            # Proof this handler never ran, so the turn-end warning only counts calls that may have.
            turn_tool_tally.count_not_started(tally)
            raise

    token = before_tool_handler.set(record if store is not None else None)
    uid_token = _request_call_uids.set({key: uid for key, uid in calls.items() if isinstance(uid, str) and uid})
    try:
        yield
    finally:
        with lock:
            closed = True
            if failure is not None:
                agent._last_persistence_error_cause = failure
        before_tool_handler.reset(token)
        _request_call_uids.reset(uid_token)
