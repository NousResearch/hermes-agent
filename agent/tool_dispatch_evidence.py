"""Durable evidence, committed before a managed worker invokes a tool handler, that the call was dispatched.

The assistant row naming a call is persisted before any tool runs (``agent/turn_tool_round.py``), but that
row alone cannot tell a reader after a worker crash whether the handler started. A worker whose owner asked
for it (``tool_dispatch_v1`` in the hydrated request) commits a ``tool.dispatch`` receipt through its
``RuntimeSessionStore`` after the executor's policy guards and before the call's start is announced; the
receipt is the durable proof that the call may have run (``WorkerReceiptReads.tool_dispatches``). When that
write is not committed, or a Stop or the call's own abandonment arrived before or during it, the handler is
never invoked. In-process sessions record nothing here.
"""
from __future__ import annotations

import logging
from typing import Any

from agent.interrupt_control import interrupt_skip_wording
from agent.tool_dispatch_helpers import _worker_abandoned
from tools.context import is_interrupted

logger = logging.getLogger(__name__)

DISPATCH_UNRECORDED = "tool_dispatch_unrecorded"
DISPATCH_INTERRUPTED = "tool_dispatch_interrupted"
_UNRECORDED_MESSAGE = ("Tool was not executed: Hermes could not durably record that it was about to run this call, "
                       "so it never started. Do not assume any effect happened.")


def owner_requests_tool_dispatch(frame: dict) -> bool:
    """Whether the owner's hydrated request asked this worker for ``tool.dispatch`` receipts. An older
    owner refuses the operation, so it never asks and its worker never sends one."""
    from agent.managed_worker import worker_request
    asked = worker_request(frame).get('tool_dispatch_v1')
    return isinstance(asked, dict) and asked.get('before_handler') is True


def _stopped(agent: Any) -> dict[str, Any] | None:
    # A sequential deadline abandons the call through this thread's interrupt bit and the call's claim; the
    # claim alone outlives the worker, which clears the bit on exit while middleware may still run the callback.
    if getattr(agent, "_interrupt_requested", False) or is_interrupted() or _worker_abandoned():
        return {"error": DISPATCH_INTERRUPTED, "message": f"Tool was not executed. {interrupt_skip_wording(agent)}", "executed": False}
    return None


def refuse_unrecorded_dispatch(agent: Any, ref: Any) -> dict[str, Any] | None:
    """``None`` when the handler of ``ref`` may run now; else the blocked body (the JSON the model sees).

    Only a store that records dispatches (``records_tool_dispatch is True``) is asked. A Stop or abandonment
    seen before the write or after it returns, a missing call id, or a write that is not committed (storage
    unavailable, stale epoch or generation, permission refused) blocks the call. A committed record whose call
    is then blocked is the safe direction: the record means "may have run", and the blocked result row that
    follows, when the store can still save it, settles it as not run, including when abandonment wins the dispatch race.
    After dispatch, a timeout or cancel row leaves the outcome unknown.
    """
    store = getattr(agent, "_session_db", None)
    if store is None or getattr(store, "records_tool_dispatch", False) is not True:
        return None
    if (stopped := _stopped(agent)) is not None:
        return stopped
    if not ref.call_id:
        return {"error": DISPATCH_UNRECORDED, "message": _UNRECORDED_MESSAGE, "executed": False}
    from agent.runtime_session_store import call_off_event_loop
    try:
        call_off_event_loop(store.record_tool_dispatch, agent.session_id, ref.call_id, ref.name)
    except Exception as exc:  # health: allow BLE001 -- any uncommitted record blocks the handler; the store keeps the failure
        logger.warning("tool %s (%s) not dispatched: its dispatch record was not committed: %s", ref.name, ref.call_id, exc)
        return {"error": DISPATCH_UNRECORDED, "message": _UNRECORDED_MESSAGE, "executed": False}
    return _stopped(agent)
