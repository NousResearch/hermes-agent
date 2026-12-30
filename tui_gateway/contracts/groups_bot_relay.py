"""Hosted Group Chat rooms (``groups.*``) and cross-connection bot relay (``bot_relay.*``).

Handlers: ``tui_gateway/methods_groups.py``, ``tui_gateway/methods_bot_relay.py``. Room / event / page shapes are produced by
``gateway/hosted_rooms.py`` (``_room_from_row`` / ``_event_from_row`` / ``read_events``) and
``gateway/hosted_room_replicas.py``; the RoomLink catalog by ``gateway/hosted_room_peer.py``.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, RootModel, model_validator

from .base import JsonValue, Params, Result, WireEnum
from .common import OkResult, OpenModel, ProfileParams
from .registry import method
from .server_requests import ApprovalChoice

# ── shared room shapes ────────────────────────────────────────────────────────────────────────


class RoomMember(OpenModel):
    """One roster row (``hosted_room_discussion.validate_roster``); legacy rooms may carry
    pre-normalisation rows, so the set stays open."""

    member_id: str | None = None
    profile: str | None = None
    handle: str | None = None
    display_name: str | None = None
    target: dict[str, JsonValue] | None = None


class RoomActor(Result):
    """``hosted_rooms._ACTOR_FIELDS``; member replies carry ``profile`` plus, when known,
    ``display_name`` and the peer ``connection_id`` (``hosted_room_discussion._member_actor``)."""

    kind: str
    id: str
    profile: str | None = None
    display_name: str | None = None
    connection_id: str | None = None


class RoomEvent(Result):
    """``gateway/hosted_rooms.py::_event_from_row``."""

    room_id: str
    seq: int
    event_id: str
    kind: str
    actor: RoomActor
    authority_epoch: int | None = None
    payload: dict[str, JsonValue]
    created_at: float
    idempotent: bool = False


class Room(Result):
    """``gateway/hosted_rooms.py::_room_from_row`` plus the branch-only keys ``create`` (legacy
    adoption), ``state`` (``authority_claim``) and ``rename`` (``event``) add."""

    room_id: str
    name: str
    members: list[RoomMember]
    authority_gateway_id: str
    authority_epoch: int
    revision: int
    created_at: float
    updated_at: float
    idempotent: bool = False
    disbanded_at: float | None = None
    latest_seq: int | None = None
    adopted: bool | None = None
    claim_event: RoomEvent | None = None
    authority_claim: RoomEvent | None = None
    event: RoomEvent | None = None


class RoomAuthority(Result):
    gateway_id: str
    epoch: int


class RoomMemberInput(Params):
    """A roster row as the client proposes it; ``validate_roster`` owns the exact rules."""

    member_id: str | None = None
    profile: str | None = None
    handle: str | None = None
    display_name: str | None = None
    target: dict[str, JsonValue] | None = None
    model_config = Params.model_config | {"extra": "allow"}


class RoomParams(ProfileParams):
    """Any method addressed at one hosted room."""

    room_id: str


# ── RoomLink catalog ──────────────────────────────────────────────────────────────────────────


class RoomExecutionPolicy(Result):
    """``gateway/hosted_room_execution_policy.py::execution_policy_mapping``."""

    version: int
    target_profile: str
    enabled_toolsets: list[str]
    approval_mode: str
    max_iterations: int
    policy_digest: str


class RoomLinkEndpoint(Result):
    """``GatewayRoomCatalog.endpoint_mapping``: ``url``/``transport_security`` when available,
    ``reason`` when not."""

    available: bool
    url: str | None = None
    transport_security: str | None = None
    reason: str | None = None


class RoomLinkCatalog(Result):
    """``gateway/hosted_room_peer.py::GatewayRoomCatalog.as_mapping``."""

    installation_id: str
    protocol_versions: list[int]
    link_modes: list[str]
    persistent_process: bool
    text: bool
    attachments: bool
    execution_policy: RoomExecutionPolicy
    catalog_digest: str
    endpoint: RoomLinkEndpoint | None = None


class RoomLinkStatus(Result):
    """``enabled`` with ``profile``/``catalog``/``endpoint``, or disabled with a ``reason``."""

    enabled: bool
    profile: str | None = None
    catalog: RoomLinkCatalog | None = None
    endpoint: RoomLinkEndpoint | None = None
    reason: str | None = None


# ── groups.capabilities ───────────────────────────────────────────────────────────────────────


class GroupsCapabilitiesParams(ProfileParams):
    pass


class GroupsCapabilitiesResult(Result):
    protocol_version: int
    #: On the canonical gateway (hermes gateway run, also via forwarding hermes serve),
    #: owning a group chat with peer members requires a running driver on the home.
    driver: bool
    #: The canonical home must be persistent to drive the group chat with Desktop closed.
    #: Standalone hermes serve derives this from its lending catalog; clients should not
    #: treat it as a home for gateway-owned group chats.
    persistent_process: bool
    authority_gateway_id: str
    #: On the canonical gateway, lending requires room_link.enabled with its catalog and
    #: endpoint; the home need not enable its own. Standalone hermes serve skips its
    #: API-server and endpoint checks.
    room_link: RoomLinkStatus
    features: list[str]
    #: On the canonical gateway, owning requires groups.peer.register; lending requires groups.peer.invite.
    methods: list[str]
    max_log_limit: int
    #: Local profiles THIS caller may seat in a new group (``gateway/session_hosted_members``): served
    #: bots, minus retiring/unaddressable ones, plus usable ``hosted_rooms.profiles`` entries; only a
    #: host-scoped caller gets served siblings. Absent on gateways that predate it.
    seatable_profiles: list[str] | None = None


method("groups.capabilities", params=GroupsCapabilitiesParams, result=GroupsCapabilitiesResult,
       doc="Describe the hosted-room protocol implemented by this gateway.")


# ── groups.list / create / state ──────────────────────────────────────────────────────────────


class GroupsListParams(ProfileParams):
    include_disbanded: bool | None = None
    limit: int | None = None
    offset: int | None = None


class GroupsListResult(Result):
    rooms: list[Room]
    next_offset: int | None = None


method("groups.list", params=GroupsListParams, result=GroupsListResult,
       doc="List rooms hosted by this gateway, most recently changed first.")


class GroupsCreateParams(ProfileParams):
    room_id: str
    name: str
    members: list[RoomMemberInput]
    # Ignored: authority is always this gateway's install identity (a client cannot spoof it).
    authority_gateway_id: str | None = None


class GroupsCreateResult(Result):
    room: Room


method("groups.create", params=GroupsCreateParams, result=GroupsCreateResult,
       doc="Create a hosted room idempotently; authority is this gateway's stable install identity.")


class GroupsStateParams(RoomParams):
    include_disbanded: bool | None = None


class PeerRouteStatus(Result):
    room_id: str
    member_id: str
    #: Over a saved machine: ``ready``, ``connecting``, ``offline`` (not reachable now; its turns are queued)
    #: or ``needs_attention`` (a person must act). Over a RoomLink URL, and from older gateways: ``ready``,
    #: ``unavailable`` or ``needs_reauthorization``.
    status: str
    #: Why the route is ``offline`` (``unreachable``, ``asleep``...) or ``needs_attention``
    #: (``tui_gateway/hosted_room_machine_link.py::ATTENTION_REASONS``); absent when unknown.
    reason: str | None = None
    #: The home's saved machine the member is reached over; absent for a RoomLink address.
    connection_id: str | None = None
    #: While the member's machine does not answer: ``since`` (epoch seconds) and, on ``groups.state``,
    #: ``queued`` (its turns that wait). Both absent otherwise and from older gateways.
    since: float | None = None
    queued: int | None = None


class RoomMemberActivity(Result):
    """One live room task: ``status`` is ``queued``, ``running`` or ``stopping``. ``thread_id`` and
    ``round_index`` name the thread and 0-based round it works in; ``started_at`` is when it began running;
    ``tool`` (the tool it is in now) and ``progress_at`` (its last frame) come only from the process running
    the turn."""

    member_id: str
    status: str
    thread_id: str | None = None
    round_index: int | None = None
    started_at: float | None = None
    tool: str | None = None
    progress_at: float | None = None


class RoomDelegatedChild(Result):
    """Metadata of an exact room member admission's child. Times are Unix seconds."""
    id: str
    status: Literal["queued", "running", "completed", "failed", "cancelled", "unknown"]
    started_at: float | None = None
    completed_at: float | None = None


class RoomDelegationActivity(Result):
    member_id: str
    task_id: str
    execution_generation: int
    thread_id: str
    children: list[RoomDelegatedChild]


class RoomDriverStatus(Result):
    """``HostedRoomService.status(room_id)``; ``pending_actions`` rows are the exact attempt
    (``hosted_room_service.attempt_action``: ``kind`` + ``member_id``/``task_id``/``execution_generation``)
    or the driver's approval action (``kind: approval`` + run/session/approval context), or a stalled
    room preparation's Retry (``task_id`` ``prepare:<room_id>``, ``member_id`` the members not woken).
    ``member_activity`` lists live tasks in admission order (absent from older gateways).
    ``last_error`` is this room's last preparation failure, null once one succeeds."""

    running: bool
    working: bool
    blocked: bool
    counts: dict[str, int]
    pending_actions: list[dict[str, JsonValue]]
    member_activity: list[RoomMemberActivity] = Field(default_factory=list)
    #: Recent children of room-owned member attempts. Independent of whether a member's own turn is running.
    delegation_activity: list[RoomDelegationActivity] = Field(default_factory=list)
    delegation_activity_truncated: bool = False
    last_error: str | None = None
    max_rounds: int | None = None
    #: How many times one discussion paused at its cap may Continue (absent from older gateways).
    max_continues: int | None = None
    #: Room routing modes this gateway accepts (absent from older gateways: everyone and lead).
    routing_modes: list[str] | None = None
    peer_routes: list[PeerRouteStatus]


class RoomContext(Result):
    """``gateway/hosted_room_context.py::room_context``: the purpose and shared notes every member's turn
    prompt carries (inside the user-role message)."""

    purpose: str
    notes: str
    #: ``everyone`` (every member answers an unaddressed message), ``lead`` (the lead assigns it) or ``auto``
    #: (one ``auxiliary.group_router`` call picks who answers; recorded as ``room.routed``).
    routing: Literal["everyone", "lead", "auto", "orchestrator"] = "everyone"
    lead_member_id: str = ""


class GroupsStateResult(Result):
    """``change_events``: this backend broadcasts ``groups.changed`` when the room moves, so a client's poll is
    only a backstop (absent on older backends: keep polling at the old rate)."""
    room: Room
    driver_status: RoomDriverStatus | None = None
    context: RoomContext | None = None
    workspace: str | None = None
    change_events: bool | None = None


method("groups.state", params=GroupsStateParams, result=GroupsStateResult,
       doc="One hosted room's replay cursor and fenced authority state, plus live driver status.")


# ── groups.send / rename / log ────────────────────────────────────────────────────────────────


class GroupsSendParams(RoomParams):
    event_id: str | None = None
    payload: dict[str, JsonValue]


class GroupsSendResult(Result):
    event: RoomEvent
    client_event_id: str | None = None
    accepted: bool = True
    driver_started: bool = True


method("groups.send", params=GroupsSendParams, result=GroupsSendResult,
       doc="Append one inert message.user event idempotently; the actor is server-owned.")


class GroupsRenameParams(RoomParams):
    event_id: str
    name: str


class GroupsRenameResult(Result):
    room: Room


method("groups.rename", params=GroupsRenameParams, result=GroupsRenameResult,
       doc="Rename one hosted room atomically with its replay event.")


class GroupsMembersUpdateParams(RoomParams):
    event_id: str
    expected_revision: int
    members: list[RoomMemberInput]


method("groups.members.update", params=GroupsMembersUpdateParams, result=GroupsRenameResult,
       doc="Replace the local roster of an idle hosted room while preserving the room and its history.")


class GroupsContextParams(RoomParams):
    event_id: str
    purpose: str
    notes: str
    #: Omitted routing fields keep the room's current routing.
    routing: Literal["everyone", "lead", "auto", "orchestrator"] | None = None
    lead_member_id: str | None = None


class GroupsContextResult(Result):
    context: RoomContext
    event: RoomEvent


method("groups.context", params=GroupsContextParams, result=GroupsContextResult,
       doc="Set one hosted room's purpose and shared notes; members see them from the next message.")


class GroupsLogParams(RoomParams):
    since_seq: int | None = None
    limit: int | None = None
    include_disbanded: bool | None = None


class GroupsLogResult(Result):
    """``gateway/hosted_rooms.py::read_events`` page — also the ``page`` ``groups.replicate`` ingests."""

    events: list[RoomEvent]
    cursor: int
    latest_seq: int
    has_more: bool
    authority: RoomAuthority


method("groups.log", params=GroupsLogParams, result=GroupsLogResult,
       doc="A monotonic room-log delta after since_seq, bounded by count and page bytes.")


# ── groups.disband / stop / approve / retry ───────────────────────────────────────────────────


class GroupsDisbandParams(RoomParams):
    cancel_id: str | None = None


class RoomTombstone(Result):
    room_id: str
    disbanded_at: float
    idempotent: bool
    history_expired: bool | None = None
    event: RoomEvent | None = None


class GroupsDisbandResult(Result):
    tombstone: RoomTombstone


method("groups.disband", params=GroupsDisbandParams, result=GroupsDisbandResult,
       doc="Permanently tombstone a hosted room id after stopping its work and revoking peer routes.")


class GroupsStopParams(RoomParams):
    cancel_id: str | None = None


class GroupsStopResult(Result):
    cancelled: int


method("groups.stop", params=GroupsStopParams, result=GroupsStopResult,
       doc="Durably cancel queued or running work for one hosted room.")


class GroupsContinueParams(RoomParams):
    discussion_event_id: str


class GroupsContinueResult(Result):
    continued: bool = True
    event: RoomEvent


method("groups.continue", params=GroupsContinueParams, result=GroupsContinueResult,
       doc="Grant a discussion paused at its cap (room.activity bounded) one more budget; writes room.continued.")


class GroupsApproveParams(RoomParams):
    member_id: str
    task_id: str
    execution_generation: int
    choice: ApprovalChoice
    request_id: str


class GroupsApproveResult(Result):
    """``result`` is the local ``approval.respond`` answer or the peer's run-action receipt."""

    approved: bool = True
    result: dict[str, JsonValue]


method("groups.approve", params=GroupsApproveParams, result=GroupsApproveResult,
       doc="Resolve one exact pending approval raised by a local or peer room member.")


class GroupsRetryParams(RoomParams):
    task_id: str
    # The pending action's exact attempt; absent only from clients that predate it.
    member_id: str | None = None
    execution_generation: int | None = None


class RoomTaskReceipt(Result):
    room_id: str
    task_id: str
    thread_id: str
    turn_id: str
    status: str
    execution_generation: int
    cancel_generation: int


class GroupsRetryResult(Result):
    retried: bool = True
    task: RoomTaskReceipt


method("groups.retry", params=GroupsRetryParams, result=GroupsRetryResult,
       doc="Retry one indeterminate room task after explicit user confirmation.")


# ── replication / authority takeover ──────────────────────────────────────────────────────────


class GroupsReplicateParams(RoomParams):
    room_name: str
    members: list[RoomMemberInput]
    page: dict[str, JsonValue]  # a verbatim ``groups.log`` result


class GroupsReplicateResult(Result):
    room_id: str
    stored_seq: int
    ingested: int
    authority: RoomAuthority
    caught_up: bool


method("groups.replicate", params=GroupsReplicateParams, result=GroupsReplicateResult,
       doc="Persist one authority-stamped replay page into the local replica store; idempotent.")


class GroupsReplicaStateParams(RoomParams):
    pass


class GroupsReplicaStateResult(Result):
    room_id: str
    name: str
    members: list[RoomMember]
    authority: RoomAuthority
    last_seq: int
    latest_seq: int
    event_bytes: int
    created_at: float
    updated_at: float


method("groups.replica_state", params=GroupsReplicaStateParams, result=GroupsReplicaStateResult,
       doc="The local replica's coverage and authority lineage for one room.")


class GroupsPromoteParams(RoomParams):
    confirm: bool | None = None
    reason: str | None = None


class GroupsPromoteResult(Result):
    room_id: str
    authority_gateway_id: str
    authority_epoch: int
    previous_gateway_id: str
    previous_epoch: int
    claim_seq: int
    latest_seq: int


method("groups.promote", params=GroupsPromoteParams, result=GroupsPromoteResult,
       doc="Continue a replicated room on this gateway at epoch + 1; requires confirm=true.")


class GroupsDemoteParams(RoomParams):
    observed_gateway_id: str
    observed_epoch: int


class GroupsDemoteResult(Result):
    room_id: str
    authority_gateway_id: str
    authority_epoch: int
    idempotent: bool


method("groups.demote", params=GroupsDemoteParams, result=GroupsDemoteResult,
       doc="Fence this gateway's stale room authority against a proven newer epoch.")


# ── peer routes (RoomLink) ────────────────────────────────────────────────────────────────────


class GroupsPeerInviteParams(ProfileParams):
    room_id: str | None = None
    home_install_id: str | None = None
    authority_gateway_id: str | None = None
    authority_epoch: int | None = None
    member_id: str | None = None
    grant_id: str | None = None
    ttl_seconds: float | None = None
    status_ttl_seconds: float | None = None


class GroupsPeerInviteResult(Result):
    grant: str
    target_profile: str
    catalog: RoomLinkCatalog
    endpoint: RoomLinkEndpoint


method("groups.peer.invite", params=GroupsPeerInviteParams, result=GroupsPeerInviteResult,
       doc="Mint one target-issued room/profile grant for a prospective room home.")


class GroupsPeerRevokeParams(ProfileParams):
    grant: str


class GroupsPeerRevokeResult(Result):
    revoked: bool = True


method("groups.peer.revoke", params=GroupsPeerRevokeParams, result=GroupsPeerRevokeResult,
       doc="Revoke one target-issued grant using its exact profile scope.")


class GroupsPeerRegisterParams(RoomParams):
    member_id: str
    #: Exactly one of the two: a RoomLink address, or a machine in the home's saved gateway list.
    target_url: str | None = None
    connection_id: str | None = None
    target_profile: str
    grant: str
    catalog: dict[str, JsonValue]  # a RoomLinkCatalog mapping; ``GatewayRoomCatalog.from_mapping`` is exact
    cancellation_scope_id: str | None = None
    trace_id: str | None = None


class GroupsPeerRegisterResult(Result):
    registered: bool = True
    mode: str
    transport_security: str
    target_install_id: str
    target_profile: str


method("groups.peer.register", params=GroupsPeerRegisterParams, result=GroupsPeerRegisterResult,
       doc="Register and probe one scoped peer route on the room home.")


class GroupsPeerSeatParams(RoomParams):
    member_id: str
    #: A machine in this home's saved gateway list.
    connection_id: str


method("groups.peer.seat", params=GroupsPeerSeatParams, result=GroupsPeerRegisterResult,
       doc="Operator only: the home itself invites and registers a peer member over a machine it has saved.")


class GroupsPeerReachableParams(ProfileParams):
    connection_ids: list[str]
    #: The bot profiles wanted per connection id; ``default`` when absent.
    profiles: dict[str, list[str]] | None = None


class PeerMachine(Result):
    """``ready``: every wanted profile can be seated now, else the first ``reason`` why not."""

    ready: bool
    reason: str | None = None
    installation_id: str | None = None
    catalogs: dict[str, RoomLinkCatalog]


class GroupsPeerReachableResult(RootModel[dict[str, PeerMachine]]):
    """One row per requested connection id."""


method("groups.peer.reachable", params=GroupsPeerReachableParams, result=GroupsPeerReachableResult,
       doc="Operator only: which saved machines this home can seat a room member from, without waking one.")


# ── bot relay ─────────────────────────────────────────────────────────────────────────────────


class RelayAgentRow(Params):
    """A roster row the Desktop pushes (``bots/relay.py::_normalize_roster_row``); invalid
    rows are dropped server-side, so the shape stays open."""

    profile: str | None = None
    handle: str | None = None
    connection_id: str | None = None
    connection_label: str | None = None
    title: str | None = None
    description: str | None = None
    online: bool | None = None
    #: Hash of the machine the connection reaches; rows of several Desktops that agree are one target.
    install: str | None = None
    model_config = Params.model_config | {"extra": "allow"}


RelayDesktopId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]


class BotRelayRosterSyncParams(ProfileParams):
    agents: list[RelayAgentRow] | None = None
    #: The publishing Desktop's relay identity (``bots/relay.py::relay_owner``); absent from a
    #: Desktop that predates it, whose rows are the unowned set.
    desktop: RelayDesktopId | None = None


class BotRelayRosterSyncResult(Result):
    count: int


method("bot_relay.roster.sync", params=BotRelayRosterSyncParams, result=BotRelayRosterSyncResult,
       doc="Replace the calling Desktop's rows in this gateway's view of agents on other connections; "
           "answers the accepted row count.")


class BotRelayOutboxDrainParams(ProfileParams):
    #: The draining Desktop's relay identity: it is handed unstamped envelopes and its own.
    desktop: RelayDesktopId | None = None


class RelayEnvelope(OpenModel):
    """``bots/relay.py::enqueue_envelope``."""

    id: str
    created_at: int | float
    from_profile: str
    from_handle: str
    target_connection: str
    target_profile: str
    target_handle: str
    message: str


class BotRelayOutboxDrainResult(Result):
    envelopes: list[RelayEnvelope]


method("bot_relay.outbox.drain", params=BotRelayOutboxDrainParams, result=BotRelayOutboxDrainResult,
       doc="Atomically claim the pending cross-connection envelopes the calling Desktop may carry: unstamped ones and its own.")


class BotRelayDeliverParams(Params):
    """``profile`` here is the TARGET profile on this gateway (also what the desktop route wrapper adds)."""

    id: str
    profile: str
    message: str
    from_profile: str | None = None
    from_handle: str | None = None
    from_connection: str | None = None


class BotRelayDeliverResult(Result):
    """A delivery's receipt from the target profile's authority (``gateway/session_bot.py``), the same
    on the canonical door and across this relay bridge. It names its admission, unless ``refused``: a
    terminal ``failed`` receipt for a delivery that was never admitted (refused by the FIFO, or settled
    as not sent), which the relay settles as the sender's answer."""

    status: str
    delivery_id: str
    profile_home: str
    session_id: str
    admission_id: str | None = None
    refused: Literal[True] | None = None
    message: str
    reply: str | None = None
    retry_admission_id: str | None = None
    error: str | None = None
    reason: str | None = None
    # The target Bot Chat's live state at answer time (``gateway/session_bot_state.py``); never stored.
    target_state: Literal['idle', 'working', 'waiting_approval', 'waiting_clarify', 'paused'] | None = None

    @model_validator(mode='after')
    def _admitted_or_refused(self):
        if (self.admission_id is None) != (self.refused is True) or (self.refused and self.status != 'failed'):
            raise ValueError('a deliver result names its admission, or is a refused failed receipt without one')
        return self


method("bot_relay.deliver", params=BotRelayDeliverParams, result=BotRelayDeliverResult,
       doc="Forward an identified DM to the target profile's authority and return its delivery receipt.")


class BotRelayReplyParams(ProfileParams):
    id: str
    reply: str | None = None
    error: str | None = None
    reason: str | None = None


method("bot_relay.reply", params=BotRelayReplyParams, result=OkResult,
       doc="Write a relayed reply and/or typed error for an envelope so the sender-side waiter resolves.")


# ── teammate deliveries a bot is waiting on ───────────────────────────────────────────────────


class BotDeliveryListParams(ProfileParams):
    """``profile`` is the SENDER bot; it routes the call to that profile's connection."""


class BotDeliveryState(WireEnum):
    queued = "queued"
    claimed = "claimed"
    working = "working"
    waiting_on_you = "waiting_on_you"
    failed = "failed"


class BotDeliveryRow(Result):
    """``bots/delivery_status.py::list_sender_deliveries``. ``since`` is the receipt's last
    write (epoch seconds); ``waiting_on`` is set for ``waiting_on_you``, ``reason`` (+ ``error``)
    for ``failed`` — ``unknown_outcome`` means the target may have acted: never resend it."""

    delivery_id: str
    target: str
    target_handle: str
    state: BotDeliveryState
    since: float
    preview: str
    waiting_on: str | None = None
    reason: str | None = None
    error: str | None = None


class BotDeliveryListResult(Result):
    sender: str
    deliveries: list[BotDeliveryRow]


method("bot_delivery.list", params=BotDeliveryListParams, result=BotDeliveryListResult,
       doc="Read-only: this bot's unsettled message_agent deliveries to local teammates, newest first.")


__all__ = [
    "GroupsLogResult", "RelayEnvelope", "Room", "RoomAuthority", "RoomEvent", "RoomLinkCatalog",
    "RoomMember", "RoomMemberInput",
]
