"""The admission ledger: every session input as one durable row, admitted once per (principal, session, request), claimed in FIFO order, settled with terminal evidence.

``AdmissionRepository`` offers the admission operations and the admission reads the gateway makes. Records keep the ``session_admissions`` row keys and these string vocabularies: statuses ``queued``, ``started``, ``unknown``, ``terminal``; outcomes ``completed``, ``interrupted``, ``rejected``, ``failed``, ``cancelled``, ``steering``, ``steered``. Refusals are ``AuthorityRefusal`` with a reason code (``FenceStale``, ``UnknownExecution``, ``ProofRejected`` for the fixed ones).

Owner-memory checks arrive as data: ``gate`` is the ``GateRefusal`` the caller decided, ``None``, or a zero-argument callable over owner memory that answers one of those at a fixed point inside the write, on every attempt, so a drain that begins while the write waits still refuses it; the verb raises the refusal at that point (``admit`` after the queue cap, ``claim`` right after the epoch fence), and exact replays bypass it. The SQL-bearing hooks callers pass into ``admit`` are typed parameters (``replaces``, ``supersedes``, ``api_target``, ``rewrite``, ``hosted``) run inside the same write after the gate, before the row is inserted.
"""

from __future__ import annotations

import builtins
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum, StrEnum
from typing import TYPE_CHECKING, Any, Literal, NewType, Protocol, runtime_checkable

from ..core.errors import AuthorityRefusal, Conflict
from .vocabulary import STEERING

if TYPE_CHECKING:
    from ..gateway.hosted_rooms import HostedMemberGuard

__all__ = [
    "ANY_HEAD",
    "WAIT_ROUTE_UNREACHABLE",
    "ActiveReplace",
    "AdmissionGate",
    "AdmissionHold",
    "AdmissionId",
    "AdmissionIntent",
    "AdmissionOutcome",
    "AdmissionRecord",
    "AdmissionRepository",
    "AdmissionResult",
    "AdmissionStatus",
    "AdmissionWait",
    "AnyHead",
    "ApiTargetClaim",
    "CapturedResult",
    "CarrierRewind",
    "ClaimedAdmission",
    "GateRefusal",
    "QueuedFold",
    "QueuedReplacement",
    "RetryRewriteRefused",
    "SteerEvidence",
    "SteerTransfers",
    "TranscriptRewrite",
    "TurnBoundary",
    "UnheldMedia",
    "merged_wait",
    "raise_gate",
    "steer_replayed",
    "wait_values",
    "wait_view",
]

#: Opaque identity of one admission row (the SQLite backend mints ``uuid4().hex``).
AdmissionId = NewType("AdmissionId", str)


# False returns an unread correction to the queue. True is a legacy delivery without finer evidence.
SteerEvidence = Literal["consumed", "needs_confirmation", "unknown"]
SteerTransfers = Mapping[str, bool | SteerEvidence]


class AdmissionIntent(StrEnum):
    """The stored ``intent`` strings; ``AdmissionRecord.intent`` carries the member."""

    QUEUE = "queue"
    STEER = "steer"
    REDIRECT = "redirect"


class AdmissionStatus(StrEnum):
    """The stored ``status`` strings; ``AdmissionRecord.status`` carries the member."""

    QUEUED = "queued"
    STARTED = "started"
    UNKNOWN = "unknown"
    TERMINAL = "terminal"


class AdmissionOutcome(StrEnum):
    """The ``outcome`` strings the store writes; records carry the stored string (``None`` until terminal), which compares equal to its member."""

    COMPLETED = "completed"
    INTERRUPTED = "interrupted"
    REJECTED = "rejected"
    FAILED = "failed"
    CANCELLED = "cancelled"
    STEERING = "steering"
    STEERED = "steered"


class AnyHead(Enum):
    """The type of :data:`ANY_HEAD`."""

    ANY_HEAD = "any_head"


#: ``claim(head=ANY_HEAD)`` claims whatever row heads the FIFO.
ANY_HEAD = AnyHead.ANY_HEAD


@dataclass(frozen=True, slots=True)
class AdmissionRecord:
    """One admission row: the ``session_admissions`` columns without ``payload_json``, ``payload_digest`` and ``lineage_json``, with ``payload`` decoded. A retired row is its terminal tombstone, read the same way."""

    seq: int
    admission_id: str
    request_id: str
    principal_id: str
    target_session_id: str
    payload: Mapping[str, Any]
    intent: AdmissionIntent
    status: AdmissionStatus
    outcome: str | None
    owner_epoch: int | None
    generation: int | None
    #: Epoch seconds of the claim that made the row ``started``, kept when it ends; ``None`` while queued and for a row
    #: claimed before the store recorded it.
    started_at: float | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        # The stored intent and status are CHECK-constrained sets: built from a row they become their enums (equal to the
        # strings), and a value outside them is refused here. ``outcome`` has no CHECK, so it stays the stored string.
        object.__setattr__(self, "intent", AdmissionIntent(self.intent))
        object.__setattr__(self, "status", AdmissionStatus(self.status))


@dataclass(frozen=True, slots=True)
class ClaimedAdmission(AdmissionRecord):
    """The row ``claim`` started: ``transcript_mark`` is the highest ``messages.id`` at the claim, ``queued_owner_epoch`` the ``owner_epoch`` the row held while queued, which ``return_claim`` restores. ``batch`` is the claimed siblings (``claim(batch=...)``) in FIFO order, each a ``ClaimedAdmission`` with its own ``queued_owner_epoch`` and an empty ``batch``.

    A grouped claim is one execution: every member is started under the same ``(owner_epoch, generation)`` on the same target, and that shared generation is the durable group key. ``return_claim``, ``settle``, ``mark_unknown``, ``recover`` and ``resolve_unknown`` addressed to ANY member move every member of its execution (the started or unknown rows on its target at its generation) together in one transaction.
    """

    transcript_mark: int
    queued_owner_epoch: int | None
    batch: tuple[ClaimedAdmission, ...] = ()


@dataclass(frozen=True, slots=True)
class AdmissionResult:
    """An admission and the stored result of its settlement, read together (``settled_result``)."""

    record: AdmissionRecord
    result: Mapping[str, Any] | None


#: The reason every wait record carries: the route's first hop refused or never answered a connection before any
#: HTTP exchange. A refused route is not proof the host is offline, nor that the step is safe to replay.
WAIT_ROUTE_UNREACHABLE = "route_unreachable"


@dataclass(frozen=True, slots=True)
class AdmissionWait:
    """Read-only evidence that a started admission's turn was waiting for its route (``record_wait``).

    ``claim_status`` describes the admission, not current connectivity. A failed cleanup can leave a record
    after the route recovers. Times are wall-clock seconds: ``first_observed_at`` when the wait was recognised, ``deadline_at``
    the original bound, neither ever moved later by a repeat record. This grants nothing: no resume, no replay."""

    admission_id: str
    owner_epoch: int
    generation: int
    reason: str
    first_observed_at: float
    deadline_at: float
    claim_status: Literal["started", "unknown"]


def wait_values(first_observed_at: Any, deadline_at: Any) -> tuple[float, float]:
    """``record_wait``'s value checks, shared by every backend: ``invalid_params`` unless valid."""
    import math
    times = (first_observed_at, deadline_at)
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in times) or deadline_at < first_observed_at:
        raise AuthorityRefusal("invalid_params")
    return float(first_observed_at), float(deadline_at)


def merged_wait(held: Mapping[str, Any] | None, *, epoch: int, generation: int, first: float, deadline: float) -> dict[str, Any]:
    """The record to store: a held record at this fence keeps its earlier times (a repeat never widens them)."""
    if held is not None and held.get("epoch") == epoch and held.get("generation") == generation:
        first, deadline = min(first, held["first_observed_at"]), min(deadline, held["deadline_at"])
    return {"epoch": epoch, "generation": generation, "reason": WAIT_ROUTE_UNREACHABLE,
            "first_observed_at": first, "deadline_at": deadline}


def wait_view(admission_id: str, held: Mapping[str, Any] | None, status: str, owner_epoch: Any, generation: Any) -> AdmissionWait | None:
    """The read of a stored record against its row's current claim (``AdmissionRepository.wait``)."""
    if held is None or owner_epoch != held.get("epoch") or generation != held.get("generation"):
        return None
    if status not in ("started", "unknown"):
        return None
    return AdmissionWait(admission_id=admission_id, owner_epoch=held["epoch"], generation=held["generation"],
                         reason=held["reason"], first_observed_at=held["first_observed_at"],
                         deadline_at=held["deadline_at"], claim_status=status)


@dataclass(frozen=True, slots=True)
class GateRefusal:
    """An owner check the caller decided before the call: the verb that takes it raises its refusal at the point it checks the gate."""

    reason: str
    field: str | None = None
    detail: str | None = None

    def refusal(self) -> AuthorityRefusal:
        """The refusal the verb raises: ``AuthorityRefusal(reason, field=field, detail=detail)``."""
        return AuthorityRefusal(self.reason, field=self.field, detail=self.detail)


#: A verb's ``gate``: the refusal the caller decided, ``None`` (open), or a zero-argument callable answering either at the
#: gate's point inside the write, on every attempt, so a drain that began while the write waited still refuses it. The
#: callable reads owner memory only: it never touches the store or its connection.
AdmissionGate = GateRefusal | Callable[[], GateRefusal | None] | None


def check_batch(head: str | None | AnyHead, batch: Sequence[str]) -> tuple[str, ...]:
    """``claim``'s ``batch`` as a tuple, or ``invalid_params``: a non-empty batch needs a named ``head``, distinct non-empty text ids and no ``head`` among them."""
    batch = tuple(batch)
    if batch and (not isinstance(head, str) or not head or head in batch or len(set(batch)) != len(batch)
                  or any(not isinstance(item, str) or not item for item in batch)):
        raise AuthorityRefusal("invalid_params", field="batch")
    return batch


def check_return_batch(members: Iterable[str], batch: Mapping[str, int | None] | None) -> None:
    """``return_claim``'s ``batch`` must name exactly the execution's other ``members``, else ``invalid_params``."""
    if set(members) != set(batch or {}):
        raise AuthorityRefusal("invalid_params", field="batch")


def raise_gate(gate: AdmissionGate) -> None:
    """Raise ``gate``'s refusal when it is one, or when the callable answers one now; return when open."""
    if isinstance(gate, GateRefusal):
        decided: GateRefusal | None = gate
    elif callable(gate):
        decided = gate()
    else:
        decided = None
    if decided is not None:
        raise decided.refusal()


@dataclass(frozen=True, slots=True)
class TurnBoundary:
    """The discarded-turn closer ``settle`` runs: ``notice`` is the boundary copy, ``replace_after`` the claim's transcript mark, ``display_metadata`` the error card the boundary carries."""

    notice: str
    replace_after: int | None = None
    display_metadata: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class CapturedResult:
    """The result this owner captured before its settlement write failed; ``resolve_unknown`` commits it."""

    outcome: Literal["completed", "interrupted", "failed"]
    result: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class QueuedReplacement:
    """``admit`` replaces the still-queued ``admission_id``."""

    admission_id: str


@dataclass(slots=True)
class AdmissionHold:
    """The queue-hold outcome of the ``admit`` write that creates the row, stamped inside that write (an exact replay leaves both False): ``held`` when the session's hold names this request id after it (a held row it replaces, folds or moves from), ``kept`` when an ``unknown`` turn or worker fencing the FIFO kept its ``resumes_hold`` from releasing the hold (whether or not a hold was stored: a Stop whose write failed holds only in its owner's view). The caller reads it only once ``admit`` returned: no second read can interleave a later write."""

    held: bool = False
    kept: bool = False


@dataclass(frozen=True, slots=True)
class QueuedFold:
    """``admit`` folds the still-queued completion ``admission_id`` into this batch: it must be the FIFO tail but for ``skip_ids`` (the finishing process's ticks, withdrawn right after)."""

    admission_id: str
    skip_ids: frozenset[str]


@dataclass(frozen=True, slots=True)
class ApiTargetClaim:
    """An API turn's target claim: one target per API request id, and the session's API settings written with the admitted turn. ``client_key`` is whether the request id came from the client, so a retired tombstone also spends it."""

    settings: Mapping[str, Any]
    client_key: bool


@dataclass(frozen=True, slots=True)
class CarrierRewind:
    """The ``/retry`` rewind of a composite compaction carrier: rewind ``target_row_id`` keeping the handoff, when the active ids are still ``expected_active_ids`` and the target content is still ``expected_target_content``."""

    session_id: str
    target_row_id: int
    expected_active_ids: tuple[int, ...]
    expected_target_content: Any


@dataclass(frozen=True, slots=True)
class ActiveReplace:
    """The ``/retry`` replacement of the active transcript: the active rows become ``messages`` and the rows it drops are marked removed, when the active ids are still ``expected_active_ids``."""

    session_id: str
    messages: tuple[Mapping[str, Any], ...]
    expected_active_ids: tuple[int, ...]


#: The ``/retry`` transcript rewrite ``admit`` runs inside the admission write.
TranscriptRewrite = CarrierRewind | ActiveReplace


@dataclass(frozen=True, slots=True)
class UnheldMedia:
    """``unheld_media``'s answer: the given references nothing holds (``candidates``) and every held path (``held``)."""

    candidates: tuple[Mapping[str, Any], ...]
    held: frozenset[str]


class RetryRewriteRefused(Conflict, RuntimeError):
    """The planned ``/retry`` rewrite no longer applies (the transcript changed since the read, a turn lease is live, the session closed): the re-send was refused with it and nothing was written."""

    def __init__(self, session_id: str, message: str) -> None:
        super().__init__("transcript", session_id)
        self.args = (message,)

    def __str__(self) -> str:
        return str(self.args[0])


def steer_replayed(row: AdmissionRecord | Mapping[str, Any]) -> bool:
    """``row`` is a committed transfer (still in flight, or settled ``steered``): an exact retry of ``prompt.steer_queued`` replays it."""
    status = row["status"] if isinstance(row, Mapping) else row.status
    outcome = row["outcome"] if isinstance(row, Mapping) else row.outcome
    return status == "terminal" and outcome in (STEERING, "steered")


@runtime_checkable
class AdmissionRepository(Protocol):
    """The admission ledger of the handle's profile; every verb is one transaction."""

    # Writes

    def admit(self, *, epoch: int, principal_id: str, session_id: str, request_id: str, payload: Mapping[str, Any], intent: Literal['queue', 'steer', 'redirect'] = 'queue', gate: AdmissionGate = None, replaces: QueuedReplacement | None = None, supersedes: str | None = None, api_target: ApiTargetClaim | None = None, rewrite: TranscriptRewrite | None = None, hosted: HostedMemberGuard | None = None, fold: QueuedFold | None = None, resumes_hold: bool = False, inherits_hold_from: str | None = None, hold_result: AdmissionHold | None = None) -> tuple[AdmissionRecord, bool]:
        """Admit one input; the bool is ``created``.

        The session's queue hold (:meth:`hold_queue`) changes only in the write that creates the row: a ``replaces``, ``supersedes`` or ``fold`` of a held request holds this request too, as does ``inherits_hold_from`` (a session whose queue hold names this request id: a route wake moved here), and ``resumes_hold`` (a person's new input) releases the hold unless an ``unknown`` admission is pending on the session or an ``unknown`` worker on its runtime lineage. An exact replay changes neither. ``hold_result`` (:class:`AdmissionHold`) receives that write's hold outcome.

        The digest covers the target, the payload without the owner's ``surface_v1.client`` stamp (``vocabulary.retry_input``) and the intent; the stored payload keeps the stamp.

        Order: identity texts, intent and payload encoding (``invalid_params``); the tombstone read on a retired target (epoch fence; an exact retry replays its tombstone with ``created`` False, an unseen identity is ``not_found``, another digest ``admission_conflict`` with :data:`ADMITTED_REQUEST_CONFLICT`); then one write: epoch, session (``not_found``), the (principal, target, request) row (another digest ``admission_conflict`` with :data:`ADMITTED_REQUEST_CONFLICT`; an exact live replay runs only the ``replaces`` check and returns ``created`` False), the queue cap (``queue_full`` at :data:`ADMISSION_QUEUE_MAX` queued rows), ``gate`` (its refusal is raised when given; a callable is answered here, on every attempt), then the typed extras: ``replaces`` (the replaced row must still be queued, else ``admission_started``; it is cancelled and bound to this identity), ``supersedes`` (that queued row on this target is cancelled, else ``stale_generation``), ``api_target`` (another target holds this API request id, live or, for a client key, tombstoned: ``admission_conflict``; the settings are stored), ``rewrite`` (the ``/retry`` rewrite; a failure other than a refusal is ``RetryRewriteRefused``), ``hosted`` (the hosted member check, ``permission_denied``), ``fold`` (the folded row must still be queued on this target with no later queued row outside ``skip_ids``, else ``stale_generation``; it is cancelled and its payload becomes ``session_rules.automation.folded_payload`` of it); then the queued insert.
        """
        ...

    def claim(self, *, epoch: int, session_id: str, gate: AdmissionGate = None, head: str | None | AnyHead = ANY_HEAD, batch: tuple[str, ...] = ()) -> ClaimedAdmission | Literal[False] | None:
        """Start a redirect alone before ordinary FIFO input and its ``batch`` siblings.

        ``batch`` is the exact ordered ids of the queued admissions right after ``head`` that this execution takes too; a non-empty ``batch`` needs ``head`` to name an admission, distinct ids and no ``head`` among them, else ``invalid_params`` (checked before the epoch).
        Order: epoch, ``gate`` (its refusal is raised when given; a callable is answered here, on every attempt), session (``not_found``); an ``unknown`` admission or worker on the session is ``unknown_execution``; a started admission or a live worker is ``None``; ``head`` other than :data:`ANY_HEAD` must name the current head (``None``: none queued) else ``False``; the queued rows after it must begin with exactly ``batch`` in order (a cancelled, steered or missing sibling) else ``False``, claiming nothing; an empty queue is ``None``; a head or sibling whose request id the session's queue hold names refuses ``queue_held``, claiming nothing. The claim bumps ``runtime_generation`` once and starts the head and every sibling under ``epoch`` at that generation.
        """
        ...

    def return_claim(self, *, epoch: int, admission_id: str, generation: int, queued_owner_epoch: int | None, batch: Mapping[str, int | None] | None = None) -> AdmissionRecord:
        """Undo a claim whose turn never started (the claim's two updates reversed).

        Order: epoch (``stale_epoch``); the row (``not_found``); a row already ``queued`` with no generation is returned unchanged; otherwise the row must be ``started`` with ``owner_epoch == epoch`` and this ``generation``, the session's ``runtime_generation`` must equal ``generation``, and no worker execution and no steering transfer may be bound to ``(epoch, generation)``, else ``stale_generation``; ``batch`` (the other members' ids to their ``queued_owner_epoch``) must name exactly the execution's other members, else ``invalid_params``. Every member goes back to ``queued`` with its ``queued_owner_epoch`` and no generation (each ``seq`` unchanged) and ``runtime_generation`` back to ``generation - 1``; no revision bump.
        """
        ...

    def settle(self, *, epoch: int, admission_id: str, generation: int, outcome: Literal['completed', 'interrupted', 'rejected', 'failed'], result: Mapping[str, Any] | None = None, transfers: SteerTransfers | None = None, boundary: TurnBoundary | None = None) -> AdmissionRecord:
        """Settle a started admission.

        Order: outcome (``invalid_params``); epoch; the row (``not_found``); its session (``not_found``); the composite fence (started, owned by ``epoch``, at ``generation``, the session at ``generation``; else ``stale_generation``); then: its workers retire, ``boundary`` closes the turn on the current physical transcript, ``result`` is stored compacted and encoded, the row goes terminal, the steering ``transfers`` settle (delivered ones ``steered`` on ``completed`` else ``interrupted``, undelivered ones queued again), the session revision bumps. Every member of the row's execution settles identically in the same write: ``boundary`` closes the turn once, ``result`` is stored for each member (compacted against that member's own text), every member goes terminal with ``outcome``.
        """
        ...

    def cancel(self, *, epoch: int, admission_id: str) -> AdmissionRecord:
        """Cancel a queued admission: ``unknown`` refuses ``unknown_execution``; ``started`` or an in-flight steer refuses ``stale_generation``; a queued row goes terminal ``cancelled``; a terminal row is returned unchanged. The session's queue hold is unchanged: the other held rows stay held."""
        ...

    def hold_queue(self, *, epoch: int, session_id: str, request_ids: Iterable[str]) -> frozenset[str]:
        """Add ``request_ids`` to the session's durable queue hold (a person's Stop): :meth:`claim` refuses ``queue_held`` for a head or sibling it names, across owner restarts, until :meth:`release_queue_hold` or an ``admit`` with ``resumes_hold``. Order: each id (``invalid_params``), epoch, session (``not_found``). Returns the whole hold."""
        ...

    def release_queue_hold(self, *, epoch: int, session_id: str) -> bool:
        """Clear the session's queue hold (a person's Resume); epoch first. True when a hold was cleared."""
        ...

    def steer(self, *, epoch: int, admission_id: str, generation: int) -> tuple[AdmissionRecord, bool]:
        """Hand a queued admission to its FIFO's running claim: an already committed transfer replays ``(row, False)``; a row not queued refuses ``admission_started``; no started claim at ``(epoch, generation)`` on its target refuses ``session_idle``; else the row is terminal ``steering`` bound to the claim, ``(row, True)``."""
        ...

    def revert_steer(self, *, epoch: int, admission_id: str, generation: int) -> bool:
        """Queue a transfer whose text never reached the claim's agent again at its original ``seq``; False when the claim's settlement already decided it."""
        ...

    def send_next(self, *, epoch: int, admission_id: str) -> tuple[AdmissionRecord, bool]:
        """Move a queued admission ahead of the ordinary FIFO: :meth:`claim` takes it next, alone, as a ``redirect``. The same write releases the session's queue hold unless an ``unknown`` admission or worker fences it; the bool is True when that fence kept the hold. Order: epoch, the row (``not_found``), a row not queued refuses ``admission_started``. The latest pick outranks every queued ``redirect`` before it: it takes the first of their ``seq`` places and they move back one in order; with no other ``redirect`` its ``seq`` is unchanged. The submission's digest is unchanged, so an exact retry of its ``admit`` still replays it."""
        ...

    def mark_unknown(self, *, epoch: int, admission_id: str, generation: int, transfers: SteerTransfers | None = None) -> Literal['unknown', 'terminal']:
        """Mark this owner's started admission ``unknown`` after its settlement failed: another owner or generation refuses ``stale_generation``; a terminal or unknown row answers its status; a queued row refuses ``stale_generation``; else the row and every other started member of its execution go ``unknown``, its transfers settle (delivered ones ``interrupted``, others queued again) and the session revision bumps."""
        ...

    def rehome_queued(self, *, epoch: int, old_session_id: str, new_session_id: str, principal_prefix: str) -> builtins.list[str]:
        """Move the old owner's queued ``principal_prefix*`` admissions to ``new_session_id``, keeping ids, request ids and ``seq``, re-keying their digests; a moved row in the old session's queue hold (:meth:`queue_hold`) joins the new session's hold in the same write; nothing moves behind an ``unknown`` row; both revisions bump when any moved. Returns the moved ids in FIFO order."""
        ...

    def retarget_local_automation(self, *, epoch: int, session_id: str, principal_id: str, old_targets: Iterable[str], new_target: str) -> builtins.list[str]:
        """Point the queued ``principal_id`` automation rows whose ``local_automation_v1.target`` is in ``old_targets`` at ``new_target``, re-keying their digests; nothing moves behind an ``unknown`` row; the revision bumps when any moved."""
        ...

    def recover(self, *, epoch: int) -> int:
        """Boot recovery: stale child workers retire, foreign-epoch live workers go ``unknown``, foreign-epoch in-flight steers settle ``interrupted``, and foreign-epoch started admissions go ``unknown`` (a grouped execution's members all share its epoch, so they go together); returns how many admissions it marked."""
        ...

    def resolve_unknown(self, *, epoch: int, admission_id: str, generation: int, notice: str | None = None, captured: CapturedResult | None = None, owner_settle: bool = False) -> AdmissionRecord:
        """The operator's resolution of an ``unknown`` admission.

        A row already terminal at ``generation`` (``interrupted``, or with a stored result) replays; a row not ``unknown`` at ``generation`` refuses ``stale_generation``. ``captured`` commits (outcome and stored result) when the row's ``owner_epoch`` is ``epoch``; then the discarded-turn closer runs, with ``notice`` unless ``captured`` committed; the workers retire, the row goes terminal and the revision bumps. Every ``unknown`` member of the row's execution resolves identically in the same write (one closer, ``captured`` stored for each member, each terminal with the same outcome).

        ``owner_settle`` (the owner settling a lost chat turn itself, never an operator's Discard): an already-terminal row refuses ``stale_generation`` instead of replaying, so exactly one caller wins the transition and may announce it.
        """
        ...

    def record_wait(self, *, epoch: int, admission_id: str, generation: int, first_observed_at: float, deadline_at: float) -> AdmissionWait:
        """Record that this claim's turn is waiting for its route (evidence only; grants no resume or replay). The record's ``reason`` is :data:`WAIT_ROUTE_UNREACHABLE`.

        Order: values (times finite, ``deadline_at >= first_observed_at``, else ``invalid_params``); epoch; the row (``not_found``); the composite fence of ``settle`` (``stale_generation``). A record already held at this fence keeps its earlier ``first_observed_at`` and earlier ``deadline_at``; a record of another fence is replaced. Answers the stored wait, ``claim_status`` set to ``started``.
        """
        ...

    def clear_wait(self, *, epoch: int, admission_id: str, generation: int) -> bool:
        """Drop this claim's wait before its turn continues or stops: epoch (``stale_epoch``); True when a record at ``(epoch, generation)`` was deleted, False when none was (a record of another fence is left alone). ``claim``, ``return_claim``, ``settle`` and ``resolve_unknown`` drop the row's record in their own writes (a returned claim's generation is reused; a resolved row leaves no stale record)."""
        ...

    def compact_api_payloads(self, *, admission_ids: Sequence[str]) -> int:
        """One write: each given row re-read under the candidate predicate and, when ``session_rules.api_payloads.compacted_api_payload`` changes its payload, rewritten with it; ``payload_digest`` is untouched. Returns the rows written."""
        ...

    def unheld_media(self, references: Sequence[Mapping[str, Any]], *, after_id: int, retain_history: bool, media_root: str) -> UnheldMedia:
        """One write transaction that writes nothing: the held paths (live admissions' media, API media of every row, live hosted prompts' documents under ``media_root``, and transcript mentions above ``after_id`` when ``retain_history``) and the given references not held."""
        ...

    def record_retired_media(self, references: Sequence[Mapping[str, Any]]) -> None:
        """Record durable media retirement candidates, keyed by path digest, first write wins."""
        ...

    def drop_retired_candidates(self, keys: Sequence[str]) -> None:
        """Delete collected candidate keys."""
        ...

    # Reads

    def find(self, *, principal_id: str, session_id: str, request_id: str) -> AdmissionRecord | None:
        """The live row at its exact (principal, target, request) identity."""
        ...

    def match(self, *, request_id: str | None = None, admission_id: str | None = None, principal_id: str | None = None, session_id: str | None = None, include_retired: bool = False) -> builtins.list[AdmissionRecord]:
        """Live rows matching every given filter, in ``seq`` order; ``include_retired`` appends the API tombstones carrying ``request_id`` that match the other filters."""
        ...

    def list(self, *, session_id: str, pending_only: bool = True) -> builtins.list[AdmissionRecord]:
        """The session's rows in ``seq`` order; pending is ``queued``, ``started`` or ``unknown``."""
        ...

    def get(self, *, admission_id: str) -> AdmissionRecord | None:
        """The live row, else its terminal tombstone, else ``None``."""
        ...

    def queue_hold(self, *, session_id: str) -> frozenset[str]:
        """The request ids of the session's queue hold (:meth:`hold_queue`); empty when nothing is held."""
        ...

    def steer_evidence(self, *, admission_id: str) -> SteerEvidence | None:
        """The delivery evidence a transfer that reached the claim's agent and then ended ``interrupted`` settled with (``settle``/``mark_unknown`` take it as the truthy ``transfers`` value; a bare ``True`` is ``unknown``): ``consumed`` when a model response came back from a request carrying it, ``needs_confirmation`` when it was sent and none came back. ``None`` for any other admission. It never changes the outcome."""
        ...

    def latest_admission(self, *, session_id: str, payload_marker: str, accept: Callable[[Mapping[str, Any]], bool] | None = None) -> AdmissionRecord | None:
        """The session's newest row by ``seq``, of any status, whose decoded payload holds the top-level key ``payload_marker`` and, when given, passes ``accept`` (a pure test of that payload); ``None`` when no row does. Reading stops at the answer."""
        ...

    def admitting(self, *, session_id: str, identity: str) -> AdmissionRecord | None:
        """The session's first row by ``seq``, of any status, admitted by a producer (principal ``automation:...``) whose automation descriptor admits ``identity`` (``session_rules.automation.admits_identity``): its own, or a member of its completion batch. ``None`` when no row does. A person's inputs are never read."""
        ...

    def settled_result(self, *, admission_id: str, epoch: int | None = None, generation: int | None = None) -> AdmissionResult | None:
        """The row and its stored result. Without ``epoch``: the row (``not_found``), ``None`` unless it is terminal with a stored result. With ``epoch`` and ``generation``: epoch, the row (``not_found``), its owner (``stale_generation``); a row not terminal answers with result ``None``; a terminal row without a stored result refuses ``storage_unavailable``."""
        ...

    def wait(self, *, admission_id: str) -> AdmissionWait | None:
        """The recorded wait of a matching ``started`` or ``unknown`` claim, otherwise ``None``. Writes nothing."""
        ...

    def settled_result_text(self, *, admission_id: str) -> str | None:
        """The final response of a terminal admission, without decoding the stored result. ``None`` when the row is
        not terminal or has no stored result; a present result with an empty reply answers ``''``."""
        ...

    def retired_replay(self, *, epoch: int, principal_id: str, session_id: str, request_id: str, payload: Mapping[str, Any], intent: Literal['queue', 'steer', 'redirect'] = 'queue') -> AdmissionRecord | None:
        """``None`` for a live target; on a retired target the tombstone of the exact retry, ``not_found`` for an unseen identity, ``admission_conflict`` with :data:`ADMITTED_REQUEST_CONFLICT` for another digest."""
        ...

    def pending_targets(self, *, statuses: frozenset[str], principal_id: str | None = None) -> frozenset[str]:
        """The distinct targets holding an admission in ``statuses`` (and of ``principal_id`` when given)."""
        ...

    def list_unknown(self) -> builtins.list[AdmissionRecord]:
        """Every ``unknown`` admission in ``seq`` order."""
        ...

    def has_pending(self, *, session_ids: Sequence[str] = (), statuses: frozenset[str] | None = None) -> bool:
        """Whether a row targets one of ``session_ids`` (any target when empty) with a status in ``statuses`` (any status when ``None``)."""
        ...

    def ledger_busy(self, session_id: str, target: str) -> bool:
        """A queued, started or unknown admission on ``session_id``, or a live worker on ``session_id`` or ``target``."""
        ...

    def webhook_ingress_payloads(self, *, chat_id: str) -> builtins.list[Mapping[str, Any]]:
        """Payloads of the signed webhook ingress admissions for ``chat_id``: ``native_text_v1.source`` names the chat on platform ``webhook`` and carries no ``automation``."""
        ...

    def unfinalized_webhook_admissions(self) -> builtins.list[str]:
        """Ids of terminal webhook ingress admissions with a generation whose ``webhook`` session has not ended."""
        ...

    def terminal_ids(self, admission_ids: Sequence[str]) -> frozenset[str]:
        """The given ids that are terminal, live or tombstoned."""
        ...

    def api_compaction_candidates(self) -> builtins.list[str]:
        """Terminal API admissions carrying an inline image beside committed media, or a client history outside ``responses:``."""
        ...

    def history_mentions(self, references: Sequence[Mapping[str, Any]]) -> tuple[int, frozenset[str]]:
        """One read: the highest ``messages.id`` and the reference paths a transcript row mentions by their ``<sha256>/<name>`` tail, raw or JSON-escaped."""
        ...

    def settled_media(self) -> builtins.list[Sequence[Mapping[str, Any]]]:
        """The ``attachments_v1`` and ``native_text_v1`` media lists of terminal admissions, one list per row."""
        ...

    def retired_candidates(self, kind: Literal['media', 'spillover']) -> builtins.list[tuple[str, Any]]:
        """``(key, decoded value)`` of the durable retirement candidates of ``kind`` in key order."""
        ...
