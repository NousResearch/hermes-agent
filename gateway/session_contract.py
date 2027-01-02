"""Public session authority contract; live execution state never crosses this boundary."""

from dataclasses import dataclass, field
from typing import Literal, Mapping, Protocol

from persistence.core.errors import AuthorityRefusal

JsonObject = Mapping[str, object]

# Authenticated local WebSocket family, separate from the legacy Desktop API contract.
CANONICAL_GATEWAY_PROTOCOL = 'hermes-gateway-v1'
# Refusal tags for requests that require an active ``session.resume`` subscription on this connection.
SUBSCRIPTION_REQUIRED = {'field': 'subscription', 'detail': 'resume required'}


ExecutionState = Literal["idle", "running", "waiting", "unknown", "terminal"]


@dataclass(frozen=True)
class SessionActor:
    subject: str
    profile_id: str
    capabilities: frozenset[str]
    transport_id: str


@dataclass(frozen=True)
class SessionRef:
    profile_id: str
    session_id: str


@dataclass(frozen=True)
class SessionHandle:
    ref: SessionRef
    instance_id: str
    authority_epoch: int
    revision: int
    execution_generation: int
    execution_state: ExecutionState


def stale_generation(handle: SessionHandle) -> AuthorityRefusal:
    """The refusal a client's control for a moved execution generation gets: the current generation
    rides on it (``session_controls._refusal_data`` serializes it into ``error.data``), so a client
    whose Stop or steer lost the turn-claim race retries against it without a ``session.resume``."""
    refusal = AuthorityRefusal('stale_generation', field='execution_generation',
                               detail=f'the session is at execution generation {handle.execution_generation}')
    refusal.execution_generation = handle.execution_generation
    return refusal


def generation_refusal(handle: SessionHandle, generation: int) -> AuthorityRefusal:
    """The refusal for a control whose own generation no longer runs: a moved generation is named so
    the client retries against it without a ``session.resume``, while a current one only names the
    state — that fence already matches the client's, and re-sending it as fresh would move a cache no
    event announced."""
    if handle.execution_generation == generation:
        return AuthorityRefusal('stale_generation', field='execution_state',
                                detail=f'the session is {handle.execution_state}, expected running')
    return stale_generation(handle)


@dataclass(frozen=True)
class SessionCreate:
    request_id: str
    cwd: str
    source: str
    policy: JsonObject


@dataclass(frozen=True)
class Submission:
    request_id: str
    ref: SessionRef
    payload: JsonObject
    intent: Literal["queue", "steer", "redirect"]
    interrupt_admission_id: str | None = None


@dataclass(frozen=True)
class AdmissionReceipt:
    admission_id: str
    ref: SessionRef
    sequence: int
    status: Literal["queued", "started", "unknown", "terminal"]
    outcome: str | None
    authority_epoch: int
    execution_generation: int | None


@dataclass(frozen=True)
class DetachedHoldWindow:
    first_detected_at: float
    check_deadline_at: float
    remaining_s: float


@dataclass(frozen=True)
class PendingAdmission(AdmissionReceipt):
    input_id: str
    text: str
    # The queued-row verbs this owner serves for the row (``steer`` / ``replace``); empty otherwise.
    controls: list[str] = field(default_factory=list)
    # A queued admission in transfer to the running turn (``prompt.steer_queued``): it reads ``started``
    # but goes back to its queue place if its text never reached that turn.
    steering: bool = False
    # Who sent it, so a viewer that did not can show where a turn came from: the label the submitting
    # connection announced (``client.capabilities``; attribution only, it grants nothing), and whether
    # the gateway admitted it for an automation (a background-process result, a plugin or bot wake).
    client: dict | None = None
    automation: bool = False
    # ``hidden`` for model-facing text no client may show as a user bubble (``session_display``).
    display_kind: str | None = None
    detached_hold: DetachedHoldWindow | None = None


@dataclass(frozen=True)
class SubscriptionSnapshot:
    subscription_id: str
    handle: SessionHandle
    replay_epoch: str
    last_sequence: int
    history: tuple[JsonObject, ...]
    pending: tuple[PendingAdmission, ...]
    prompts: tuple[JsonObject, ...]
    # The physical transcript a history-less attach read with the rest of its snapshot (``history=False``).
    transcript_target: str | None = None
    # Epoch seconds the running turn was claimed; None while the session is idle.
    turn_started_at: float | None = None
    # Carried rows keep their first display position, independently of the live order in history.
    display_row_ids: tuple[int, ...] = ()


class SessionAuthority(Protocol):
    async def create(self, actor: SessionActor, request: SessionCreate) -> SessionHandle: ...
    async def resolve(self, actor: SessionActor, ref: SessionRef) -> SessionHandle: ...
    async def attach(self, actor: SessionActor, ref: SessionRef, *, history: bool = True,
                     replay_from: tuple[str, int] | None = None) -> SubscriptionSnapshot: ...
    async def detach(self, actor: SessionActor, subscription_id: str, *, end_reason: str | None = None,
                     reset_to: str | None = None) -> None: ...
    async def submit(self, actor: SessionActor, request: Submission) -> AdmissionReceipt: ...
    async def receipt(self, actor: SessionActor, ref: SessionRef, admission_id: str) -> AdmissionReceipt: ...
    async def cancel_queued(self, actor: SessionActor, ref: SessionRef, admission_id: str) -> AdmissionReceipt: ...
    async def interrupt(self, actor: SessionActor, ref: SessionRef, generation: int) -> SessionHandle: ...
    async def respond(self, actor: SessionActor, ref: SessionRef, generation: int,
                      prompt_id: str, response: JsonObject) -> JsonObject: ...
    async def mutate(self, actor: SessionActor, ref: SessionRef, revision: int,
                     request_id: str, action: str, arguments: JsonObject) -> SessionHandle: ...
