"""The receipt-stream reads of the worker repository. None takes an epoch or writes.

``claim_origin`` and ``publication_target`` are the reads the owner makes outside any receipted write, before it serves a worker request (gateway/session_worker.py:19-62). Only a compression publication moves a worker to another session, and its receipt is the one that records the move (``worker_assignment``: the parent it left and the child it moved to). Both reads follow that record.

A ``tool.dispatch`` receipt (``WorkerSessionVerbs.record_tool_dispatch``) is a worker's durable proof that it was about to invoke one tool handler; :meth:`WorkerReceiptReads.tool_dispatches` reads those receipts back for a reader that outlives the worker.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Mapping, Protocol

from ..core.fences import ExecutionGeneration
from ..core.identity import JsonValue, SessionId

if TYPE_CHECKING:
    from .executions import WorkerExecutionId

__all__ = ["WorkerReceiptReads", "WorkerToolDispatch"]


@dataclass(frozen=True, slots=True)
class WorkerToolDispatch:
    """One ``tool.dispatch`` receipt: execution ``execution_id`` at ``generation`` committed at receipt ``sequence`` that it was about to invoke the handler of ``tool_call_id`` (``tool_name``) on ``session_id``, at owner time ``dispatched_at``. The call may have run: without its result row the outcome is unknown, never "not started"."""

    execution_id: WorkerExecutionId
    session_id: SessionId
    generation: ExecutionGeneration
    sequence: int
    tool_call_id: str
    tool_name: str
    dispatched_at: float


class WorkerReceiptReads(Protocol):
    """The receipt-stream reads of the worker repository."""

    def claim_origin(self, *, execution_id: WorkerExecutionId, session_id: SessionId) -> SessionId:
        """The session the execution's claim is bound to: the parent recorded by its lowest-sequence publication receipt, else ``session_id`` unchanged. Nothing is validated."""
        ...

    def publication_target(self, *, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, operation: str, payload: Mapping[str, JsonValue]) -> SessionId:
        """The session a worker request addresses. Any ``operation`` other than ``compression.publish`` answers ``session_id`` without reading. For a publication, ``operation`` and ``payload`` are digest inputs only: when the receipt at ``sequence`` has the same digest and recorded a move from ``session_id``, the worker's current session is resolved instead; then the assignment check runs (no such execution ``not_found``, another session ``permission_denied``, a generation other than the row's or the session's ``stale_generation``) and the resolved session is returned."""
        ...

    def tool_dispatches(self, *, session_id: SessionId) -> tuple[WorkerToolDispatch, ...]:
        """Every ``tool.dispatch`` receipt of the executions now assigned to ``session_id``, terminal ones included, ordered by execution id then sequence. Each record's ``session_id`` is the session the call was dispatched on, which a later compression publication may have moved the execution away from. Nothing is validated; a session without executions answers ``()``."""
        ...
