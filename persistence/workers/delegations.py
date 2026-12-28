"""The worker's delegation ledger: the ``delegation.*`` operations of the worker receipt stream.

A compute worker that dispatches background delegations keeps their rows on its owner (``agent/subagents/worker_ledger.py``); the owner settles each operation through these verbs after its claim check (gateway/session_worker_delegation.py). Each receipted verb is one operation of the receipt transaction documented in :mod:`persistence.workers.executions`, on the ``async_delegations`` table :class:`persistence.authority.coordination.CoordinationRepository` also serves. Each record carries the wire payload key for key, so the digest matches the producer's. A caller holding the worker's payload as sent passes it as a :class:`WorkerDelegationPayload` in place of the record (or of ``delegation_id``), so a payload no record can hold (a missing or extra key) still meets the fences first; one that is not a mapping is ``invalid_params`` before them, as every receipt payload. Payload checks refuse with ``invalid_params`` after the receipt fences and the replay.

Every receipted verb takes the worker's verified process identity, ``worker_pid`` and ``worker_birth`` (the claim's ``pid`` and ``birth``), apart from the payload, and checks it first (gateway/session_worker_delegation.py:176-181): ``execution_id`` a non-empty string of at most 512 characters, ``worker_pid`` a positive int, ``worker_birth`` a finite non-negative int or float, each else ``invalid_params``, before the payload's mapping check, the receipt fences and the replay of a stored receipt.

Ownership, the first step of every verb but ``dispatch_delegation``: ``delegation_id`` a non-empty string of at most 512 characters (``invalid_params``); an unknown id ``not_found``; another execution or a session outside the immutable dispatch parent's verified compression continuation ``permission_denied`` (branches and delegates are not continuations). The delivery attempt cap is ``DELEGATION_MAX_DELIVERY_ATTEMPTS`` and the claim staleness ``DELEGATION_CLAIM_STALE_SECONDS`` (``persistence/authority/coordination.py``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, is_dataclass
from typing import TYPE_CHECKING, Any, Literal, Mapping, Protocol

from .vocabulary import RECEIPT_PAYLOAD_MAX_BYTES
from ..authority.coordination import DELEGATION_MAX_DURABLE_PENDING, DELEGATION_ROUTE_KEYS, DELEGATION_TASK_KEYS
from ..core.errors import AuthorityRefusal
from ..core.fences import AuthorityEpoch, ExecutionGeneration
from ..core.identity import JsonValue, SessionId

if TYPE_CHECKING:
    from .executions import WorkerExecutionId

__all__ = [
    "SHARED_DISPATCH_KEYS",
    "WorkerDelegationChild",
    "WorkerDelegationClaim",
    "WorkerDelegationCompletion",
    "WorkerDelegationDispatch",
    "WorkerDelegationLedger",
    "WorkerDelegationPayload",
    "WorkerDelegationView",
    "delegation_payload",
    "dispatch_units",
]


SHARED_DISPATCH_KEYS = frozenset({"goals", "context"})
_OPTIONAL_DISPATCH_KEYS = frozenset({"siblings", "refusal_receipt"})


@dataclass(frozen=True, slots=True)
class WorkerDelegationDispatch:
    """A ``delegation.dispatch`` payload: the delegation's id, task document, dispatch time and the four route keys a completion repeats, plus optional siblings sharing that route and timestamp. Split units use nonempty, disjoint indexes into the first task's ``goals``. Siblings inherit ``goals`` and ``context``; the extra copies together must fit one receipt payload. A call names at most ``DELEGATION_MAX_DURABLE_PENDING`` units. ``refusal_receipt`` (``True`` only) asks the owner to return an occupied-ID ``admission_conflict`` as this sequence's recorded receipt instead of raising it, when the worker's probe passed."""

    delegation_id: str
    task: Mapping[str, JsonValue]
    dispatched_at: float
    session_key: str
    parent_session_id: str
    origin_ui_session_id: str
    origin_session_id: str
    siblings: list[Mapping[str, JsonValue]] | None = None
    refusal_receipt: Literal[True] | None = None


@dataclass(frozen=True, slots=True)
class WorkerDelegationCompletion:
    """A ``delegation.complete`` payload: the notification ``event`` (its ``delegation_id``, ``status``, ``completed_at`` and route keys are checked), the ``result`` document and the ``delivery`` the row takes: ``pending`` (offered to the parent), or ``delivered`` for a unit whose every child waits on a promised automatic resume, so nothing is published. The worker sends the ``delivery`` key only for ``delivered``, so a record with the default maps to the two-key payload."""

    event: Mapping[str, JsonValue]
    result: Mapping[str, JsonValue]
    delivery: Literal["pending", "delivered"] = "pending"


@dataclass(frozen=True, slots=True)
class WorkerDelegationChild:
    """A ``delegation.child`` payload: one child's partial result ``entry``, keyed by its ``task_index``."""

    delegation_id: str
    entry: Mapping[str, JsonValue]


@dataclass(frozen=True, slots=True)
class WorkerDelegationClaim:
    """A delivery claim token on one delegation (claim, ack, drop, defer, release)."""

    delegation_id: str
    claim_id: str


@dataclass(frozen=True, slots=True)
class WorkerDelegationPayload:
    """A ``delegation.*`` payload exactly as the worker sent it, well formed or not, in place of the operation's record."""

    payload: JsonValue


def delegation_payload(value: Any) -> Any:
    """The operation payload a verb argument stands for: a :class:`WorkerDelegationPayload`'s payload as sent, a record's fields key for key (absent optional dispatch fields and a completion's ``pending`` delivery left out, as the worker sends it), a bare ``delegation_id`` as ``{"delegation_id": value}``."""
    if isinstance(value, WorkerDelegationPayload):
        return value.payload
    if isinstance(value, WorkerDelegationCompletion) and value.delivery == "pending":
        return {"event": value.event, "result": value.result}
    if is_dataclass(value):
        payload = {field.name: getattr(value, field.name) for field in fields(value)}
        if isinstance(value, WorkerDelegationDispatch):
            for key in _OPTIONAL_DISPATCH_KEYS:
                if payload[key] is None:
                    del payload[key]
        return payload
    return {"delegation_id": value}


def _validate_split(units: dict[str, dict[str, Any]], shared: dict[str, Any]) -> None:
    goals = shared.get("goals")
    if not isinstance(goals, list) or len(units) > len(goals):
        raise AuthorityRefusal("invalid_params")
    seen: set[int] = set()
    for task in units.values():
        indexes = task.get("task_indexes")
        if not isinstance(indexes, list) or not indexes:
            raise AuthorityRefusal("invalid_params")
        for index in indexes:
            if type(index) is not int or not 0 <= index < len(goals) or index in seen:
                raise AuthorityRefusal("invalid_params")
            seen.add(index)
    if (len(units) - 1) * len(json.dumps(shared)) > RECEIPT_PAYLOAD_MAX_BYTES:
        raise AuthorityRefusal("invalid_params")


def dispatch_units(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    required = {"delegation_id", "task", "dispatched_at", *DELEGATION_ROUTE_KEYS}
    if not isinstance(payload, dict) or set(payload) - _OPTIONAL_DISPATCH_KEYS != required:
        raise AuthorityRefusal("invalid_params")
    if payload.get("refusal_receipt", True) is not True:
        raise AuthorityRefusal("invalid_params")
    siblings = payload.get("siblings", [])
    if not isinstance(siblings, list) or len(siblings) >= DELEGATION_MAX_DURABLE_PENDING:
        raise AuthorityRefusal("invalid_params")
    units: dict[str, dict[str, Any]] = {}
    first = {"delegation_id": payload["delegation_id"], "task": payload["task"]}
    shared = {}
    for unit in (first, *siblings):
        if not isinstance(unit, dict) or set(unit) != {"delegation_id", "task"}:
            raise AuthorityRefusal("invalid_params")
        did, task = unit["delegation_id"], unit["task"]
        if not isinstance(did, str) or not did or len(did) > 512 or not isinstance(task, dict) or set(task) - DELEGATION_TASK_KEYS:
            raise AuthorityRefusal("invalid_params")
        if did in units:
            raise AuthorityRefusal("admission_conflict")
        if unit is first:
            shared = {key: task[key] for key in SHARED_DISPATCH_KEYS if key in task}
        elif SHARED_DISPATCH_KEYS.intersection(task):
            raise AuthorityRefusal("invalid_params")
        units[did] = shared | task
    if siblings:
        _validate_split(units, shared)
    return units


@dataclass(frozen=True, slots=True)
class WorkerDelegationView:
    """The ``delegation.read`` answer: state, delivery bookkeeping and the decoded result document."""

    delegation_id: str
    origin_session: str
    state: str
    dispatched_at: float
    completed_at: float | None
    delivery_state: str
    delivery_attempts: int
    origin_session_id: str
    result: Mapping[str, JsonValue] | None


class WorkerDelegationLedger(Protocol):
    """The worker delegation operations; the receipted ones run on the worker's session ``session_id``."""

    def dispatch_delegation(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, dispatch: WorkerDelegationDispatch | WorkerDelegationPayload, worker_pid: int, worker_birth: float, owner_started_at: int | None, probe_refused: Literal['permission_denied', 'worker_not_live'] | None = None) -> Literal['admission_conflict', 'delegation_capacity'] | None:
        """``delegation.dispatch``. The seven required keys, optional ``siblings`` (a list of id/task pairs) and optional ``refusal_receipt`` (``True`` only; any other value is ``invalid_params``) admit the entire call atomically. Every id must be distinct and every task restricted to ``DELEGATION_TASK_KEYS``; ``dispatched_at`` must be finite and non-negative; a session that is missing or whose source is not in ``DELEGATION_ORIGIN_SOURCES`` is ``unsupported_producer``; route keys other than the session's own are ``permission_denied``; a worker whose probe passed (``probe_refused`` is None) sending ``refusal_receipt=True`` gets ``admission_conflict`` returned, not raised, for any occupied id without reading its owner, and that refusal is the sequence's stored receipt (``{'refused': 'admission_conflict'}``), so a replay answers it again; otherwise an existing id is checked for ownership then refused ``admission_conflict``; then ``probe_refused`` (the caller's probe of process ``worker_pid`` against ``worker_birth``, run before the call) is raised; then the call's report slots are reserved as :meth:`persistence.authority.coordination.CoordinationRepository.record_delegation_dispatch` reserves them, over the same table; then all rows are inserted ``running`` with ``owner_pid`` ``worker_pid`` and ``owner_started_at`` and None is returned. A full report budget is a committed receipt, not an error (as a ``child.reserve`` refusal is): nothing is inserted, the sequence is spent and ``delegation_capacity`` is returned. An exact replay returns the stored receipt and ignores both probe values."""
        ...

    def complete_delegation(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, completion: WorkerDelegationCompletion | WorkerDelegationPayload, worker_pid: int, worker_birth: float) -> None:
        """``delegation.complete``: the keys ``event`` and ``result``, plus ``delivery`` when sent; a delivery other than ``pending`` or ``delivered``, event keys outside ``DELEGATION_EVENT_KEYS``, a ``type`` other than ``async_delegation``, a status outside ``DELEGATION_COMPLETION_STATUSES`` or a result that is not a dict are ``invalid_params``; ownership; route keys repeating the dispatch (``permission_denied``); a finite non-negative ``completed_at``; a delegation no longer running is ``admission_conflict``. The row takes the status, completion time, event, result and delivery (``pending`` when the key is absent)."""
        ...

    def record_delegation_child(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, child: WorkerDelegationChild | WorkerDelegationPayload, worker_pid: int, worker_birth: float) -> None:
        """``delegation.child`` (:108-121): ownership; an entry dict with a non-negative int ``task_index``; a running delegation keeps one entry per index in its partial result, any other is left untouched."""
        ...

    def read_delegation(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, delegation_id: str | WorkerDelegationPayload, worker_pid: int, worker_birth: float) -> WorkerDelegationView:
        """``delegation.read`` (:124-129): ownership, then the view."""
        ...

    def claim_delegation_delivery(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, claim: WorkerDelegationClaim | WorkerDelegationPayload, worker_pid: int, worker_birth: float) -> bool:
        """``delegation.claim``: after ownership and token checks, refuse running work. Claim a free or stale pending delivery, or drop it and return False if no attempts remain."""
        ...

    def ack_delegation_delivery(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, claim: WorkerDelegationClaim | WorkerDelegationPayload, worker_pid: int, worker_birth: float) -> bool:
        """``delegation.ack`` (:146-164): for a pending delivery held by the token, delivered now and the claim released; else False."""
        ...

    def delivery_delegation_status(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, claim: WorkerDelegationClaim | WorkerDelegationPayload, worker_pid: int, worker_birth: float) -> Mapping[str, JsonValue]:
        """``delegation.status``: ownership, then ``{state, owned}`` for the exact token (empty token allowed, at most 512 characters). Verified compression continuations of the immutable dispatch parent are allowed; branches, delegates and other executions are not."""
        ...

    def renew_delegation_delivery(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, claim: WorkerDelegationClaim | WorkerDelegationPayload, worker_pid: int, worker_birth: float) -> bool:
        """``delegation.renew``: ownership and non-empty token text; refresh the exact pending claim without spending another attempt, else False."""
        ...

    def drop_delegation_delivery(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, claim: WorkerDelegationClaim | WorkerDelegationPayload, worker_pid: int, worker_birth: float) -> bool:
        """``delegation.drop``: as ``ack``, the delivery dropped."""
        ...

    def defer_delegation_delivery(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, claim: WorkerDelegationClaim | WorkerDelegationPayload, worker_pid: int, worker_birth: float) -> bool:
        """``delegation.defer``: as ``ack``, one attempt refunded (never below 0)."""
        ...

    def release_delegation_delivery(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, claim: WorkerDelegationClaim | WorkerDelegationPayload, worker_pid: int, worker_birth: float) -> bool:
        """``delegation.release``: as ``ack``, the delivery dropped once its attempts reach ``DELEGATION_MAX_DELIVERY_ATTEMPTS``."""
        ...

    def withdraw_delegation(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, delegation_id: str | WorkerDelegationPayload, worker_pid: int, worker_birth: float) -> None:
        """``delegation.unscheduled`` (:167-173): ownership; only a running delegation without a result is deleted (``admission_conflict`` otherwise)."""
        ...

    def pending_delegation_event(self, *, execution_id: WorkerExecutionId, session_id: SessionId, delegation_id: str) -> Mapping[str, JsonValue] | None:
        """One read after a completion commits (:221-224): ownership, then the stored event while its delivery is pending, else ``None``."""
        ...
