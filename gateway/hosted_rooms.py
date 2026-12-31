"""Durable state for gateway-hosted Bot Mode rooms.

Owns only hosted-room identity and its append-only event log; delivery, relay leasing and agent turns
belong to the relay and the hosted-room driver, so the log composes with a durable relay without a second
transport queue. Each function validates its arguments, then calls the storage interface's ``hosted_rooms`` or
``hosted_room_peers`` verb on the caller's store handle; ``placement`` names the file: ``'profile'`` the profile's
``state.db``, ``'shared'`` the install's root ``shared-state.db``.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import fields, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from gateway.hosted_room_peer import MAX_STATUS_GRANT_TTL_SECONDS
from gateway.hosted_rooms_common import (
    bounded_int, canonical_json, clock as _now, compact_json, identifier)
from hermes_constants import get_hermes_home, profile_layout_root
from persistence.gateway.hosted_rooms import (
    AuthorityConflictError, AuthoritySupersededError, EventConflictError, HostedOwnerClaim, HostedPlacement,
    HostedRoomError, RemoteRunIdentity, RemoteRunReceipt, RoomGrantClaims, RoomHistoryExpiredError, RoomLinkRecord,
    RoomNotFoundError)

if TYPE_CHECKING:
    from persistence_assembly import Persistence

PROTOCOL_VERSION = 2
MAX_ROOM_ID_CHARS = 128
MAX_EVENT_ID_CHARS = 128
MAX_ROOM_NAME_CHARS = 200
MAX_EVENT_KIND_CHARS = 64
MAX_ACTOR_ID_CHARS = 128
MAX_ACTOR_LABEL_CHARS = 200
MAX_MEMBERS = 128
MAX_MEMBERS_JSON_BYTES = 128 * 1024
MAX_EVENT_JSON_BYTES = 256 * 1024
MAX_LOG_LIMIT = 500
MAX_LOG_PAGE_BYTES = 2 * 1024 * 1024
MAX_ROOM_LIST_LIMIT = 500
MAX_ACTIVE_ROOMS = 256
MAX_DISBANDED_ROOM_TOMBSTONES = 512
DISBANDED_ROOM_RETENTION_SECONDS = 90 * 24 * 60 * 60
MAX_EVENTS_PER_ROOM = 50_000
MAX_ROOM_EVENT_BYTES = 256 * 1024 * 1024
# Leave substantial headroom below the pre-update state.db snapshot ceiling: event accounting excludes
# SQLite indexes and repeated room ids, so the logical budget must stay well below the physical-file limit.
MAX_GATEWAY_EVENT_BYTES = 16 * 1024 * 1024
CONTROL_EVENT_COUNT_RESERVE = 64
CONTROL_EVENT_BYTE_RESERVE = 1024 * 1024

_EVENT_KIND_RE = re.compile(r"^[a-z][a-z0-9_.-]*$")
_EVENT_KINDS_BY_ACTOR = {
    "user": frozenset({"message.user"}), "member": frozenset({"message.member"}),
    "gateway": frozenset({
        "member.unavailable", "room.activity", "room.assignment", "room.continued", "room.routed", "room.stop_requested",
        "turn.deferred", "turn.reassigned",
        "turn.cancelled", "turn.failed", "turn.settled", "turn.started", "turn.tools"}),
    "system": frozenset({
        "authority.claimed", "authority.lost", "room.context_set", "room.created", "room.disbanded",
        "room.members_changed", "room.renamed", "room.workspace_set"})}
_OPTIONAL_ACTOR_FIELDS = (
    ("display_name", MAX_ACTOR_LABEL_CHARS), ("profile", MAX_ACTOR_ID_CHARS), ("connection_id", MAX_ACTOR_ID_CHARS))
_ACTOR_FIELDS = frozenset({"kind", "id", *(field for field, _ in _OPTIONAL_ACTOR_FIELDS)})


# --- validation ---------------------------------------------------------------
_canonical_json = partial(canonical_json, error=HostedRoomError, ensure_ascii=False)
_validate_identifier = partial(identifier, error=HostedRoomError)
_room_id = partial(_validate_identifier, label="room_id", max_chars=MAX_ROOM_ID_CHARS)
_event_id = partial(_validate_identifier, label="event_id", max_chars=MAX_EVENT_ID_CHARS)
_actor_json = partial(_canonical_json, label="actor", max_bytes=4 * 1024)
_payload_json = partial(_canonical_json, label="payload", max_bytes=MAX_EVENT_JSON_BYTES)
_bounded_int = partial(bounded_int, error=HostedRoomError)
_validate_room_name = partial(
    _validate_identifier, label="name", max_chars=MAX_ROOM_NAME_CHARS, pattern=None, invalid="invalid room name")
_validate_event_kind = partial(
    _validate_identifier, label="kind", max_chars=MAX_EVENT_KIND_CHARS, pattern=_EVENT_KIND_RE,
    invalid="invalid event kind")


def _actor_id(value: Any, label: str) -> str:
    return _validate_identifier(value, label=label, max_chars=MAX_ACTOR_ID_CHARS)


def _require_positive_int(value: Any, label: str) -> int:
    return _bounded_int(value, message=f"{label} must be a positive integer", low=1)


def _bounded_limit(value: Any, maximum: int) -> int:
    return _bounded_int(value, message=f"limit must be between 1 and {maximum}", low=1, high=maximum)


def _non_negative(value: Any, label: str) -> int:
    return _bounded_int(value, message=f"{label} must be a non-negative integer")


def user_event_id(client_event_id: Any) -> str:
    """Map a client retry key into the server-owned user-event namespace."""
    return f"user:{hashlib.sha256(_event_id(client_event_id).encode('utf-8')).hexdigest()}"


def _validate_members(value: Any) -> tuple[list[dict[str, Any]], str]:
    if not isinstance(value, list):
        raise HostedRoomError("members must be a list")
    if len(value) > MAX_MEMBERS:
        raise HostedRoomError("too many room members")
    if not all(isinstance(member, dict) for member in value):
        raise HostedRoomError("each room member must be an object")
    members = [dict(member) for member in value]
    return members, _canonical_json(members, label="members", max_bytes=MAX_MEMBERS_JSON_BYTES)


def _validate_actor(value: Any, *, kind: str) -> tuple[dict[str, str], str]:
    if not isinstance(value, dict):
        raise HostedRoomError("actor must be an object")
    unknown = set(value) - _ACTOR_FIELDS
    if unknown:
        raise HostedRoomError(f"unknown actor fields: {', '.join(sorted(unknown))}")
    actor_kind = value.get("kind")
    if not isinstance(actor_kind, str) or actor_kind not in _EVENT_KINDS_BY_ACTOR:
        raise HostedRoomError("invalid actor.kind")
    if kind not in _EVENT_KINDS_BY_ACTOR[actor_kind]:
        raise HostedRoomError(f"actor kind '{actor_kind}' cannot append '{kind}'")
    actor = {"kind": actor_kind, "id": _actor_id(value.get("id"), "actor.id")}
    for field, max_chars in _OPTIONAL_ACTOR_FIELDS:
        field_value = value.get(field)
        if field_value is None:
            continue
        if not isinstance(field_value, str):
            raise HostedRoomError(f"actor.{field} must be a string")
        if len(field_value := field_value.strip()) > max_chars:
            raise HostedRoomError(f"actor.{field} is too long")
        if field_value:
            actor[field] = field_value
    return actor, _actor_json(actor)


# --- store paths and identity ---------------------------------------------------
def default_db_path(home: Path | None = None) -> Path:
    """Return the hosted-room coordination database for the install of ``home`` (the active home by default).

    Profile gateways (``~/.hermes/profiles/<name>/``) resolve to the shared
    ROOT ``shared-state.db`` instead of the master ``state.db``: hosted-room
    coordination is the only thing this module owns, and pointing profile
    gateways at the master session store makes every profile process a
    long-lived writer on state.db — the recurring multi-writer corruption
    vector observed across a 6-gateway fleet (state.db WAL/FTS collisions
    during bot-gateway restart storms, 2026-09-03). Keeping the hosted_room*
    tables in a dedicated file means profile gateways never open the master
    session store writable.
    """
    return profile_layout_root(Path(get_hermes_home() if home is None else home)) / "shared-state.db"


def local_authority_gateway_id() -> str:
    """Return the stable server-owned identity for hosted-room authority."""
    from hermes_cli.install_identity import get_install_id
    install_id = get_install_id()
    if not install_id:
        raise HostedRoomError("stable gateway install identity is unavailable")
    return _actor_id(f"install:{install_id}", "authority_gateway_id")


def prune_disbanded_rooms(store: Persistence, *, placement: HostedPlacement, now: float | None = None) -> int:
    """Purge deleted Group Chat payloads while reserving their identities."""
    return store.hosted_rooms.prune_disbanded_rooms(placement=placement, now=_now(now))


# --- room links / grants / reservations / remote runs ---------------------------------
def room_has_peer_obligations(
    store: Persistence, *, placement: HostedPlacement, room_id: Any, now: float | None = None) -> bool:
    """Whether metadata-only Disband needs a runtime to settle peer access."""
    return store.hosted_room_peers.room_has_peer_obligations(placement=placement, room_id=_room_id(room_id), now=_now(now))


def _typed(record_type: type, record: Mapping[str, Any]) -> Any:
    """``record_type`` built from the same-named keys of ``record``."""
    return record_type(**{field.name: record[field.name] for field in fields(record_type)})


def list_room_link_records(store: Persistence, *, placement: HostedPlacement) -> list[dict[str, Any]]:
    """Return private RoomLink records without logging or formatting grants."""
    return [dict(row) for row in store.hosted_room_peers.list_room_link_records(placement=placement)]


def upsert_room_link_record(
    store: Persistence, *, placement: HostedPlacement, record: Mapping[str, Any], max_links: int,
    hold_replaced: bool = False, repin_member: bool = False) -> None:
    """Atomically insert or replace one private RoomLink record. With ``hold_replaced``, a replaced grant that
    outlives its replacement (by its hard expiry) is kept as a held owed revoke, so the room's end still revokes
    the scope for as long as that grant could pass. With ``repin_member``, the room's member record takes the
    link's capability digest in the same write."""
    store.hosted_room_peers.upsert_room_link_record(
        placement=placement, record=_typed(RoomLinkRecord, record), max_links=max_links, hold_replaced=hold_replaced,
        repin_member=repin_member)


def update_room_link_status(
    store: Persistence, *, placement: HostedPlacement, room_id: str, member_id: str, status: str,
    now: float | None = None) -> bool:
    """Persist a non-secret route health classification."""
    return store.hosted_room_peers.update_room_link_status(
        placement=placement, room_id=room_id, member_id=member_id, status=status, now=_now(now))


def delete_room_link_records(store: Persistence, *, placement: HostedPlacement, room_id: str) -> int:
    """Delete persisted peer routes after their target grants are revoked."""
    return store.hosted_room_peers.delete_room_link_records(placement=placement, room_id=room_id)


def retire_room_link_records(
    store: Persistence, *, placement: HostedPlacement, room_id: str, owe_routes: bool = False,
    now: float | None = None, revoked_digests: set[str] | None = None) -> int:
    """Drop one room's persisted peer routes and release the room's held owed revokes. With
    ``owe_routes`` each route's grant becomes an owed revoke (until its hard expiry) in the same
    transaction; without it the caller already revoked every route and every unexpired held grant
    at its member gateway, so those are forgotten. ``revoked_digests`` limits that cleanup to this
    pass: a held grant received during peer I/O requires another revoke pass. Returns the routes dropped."""
    return store.hosted_room_peers.retire_room_link_records(
        placement=placement, room_id=room_id, owe_routes=owe_routes, now=_now(now),
        revoked_digests=None if revoked_digests is None else frozenset(revoked_digests))


def owe_room_grant_revoke(
    store: Persistence, *, placement: HostedPlacement, room_id: str, member_id: str, target_url: str, grant: str,
    expires_at: float, now: float | None = None) -> None:
    """Record a revoke owed for a grant the home was handed but never stored as a route."""
    store.hosted_room_peers.owe_room_grant_revoke(
        placement=placement, room_id=room_id, member_id=member_id, target_url=target_url, grant=grant,
        expires_at=expires_at, now=_now(now))


def owes_room_grant_revokes(store: Persistence, *, placement: HostedPlacement) -> bool:
    """Whether any owed revoke is recorded (read-only)."""
    return store.hosted_room_peers.owes_room_grant_revokes(placement=placement)


def hold_room_grant_revoke(
    store: Persistence, *, placement: HostedPlacement, room_id: str, member_id: str, target_url: str, grant: str,
    expires_at: float, now: float | None = None) -> None:
    """Durably hold a grant until Disband commits; after its tombstone it is already owed."""
    store.hosted_room_peers.hold_room_grant_revoke(
        placement=placement, room_id=room_id, member_id=member_id, target_url=target_url, grant=grant,
        expires_at=expires_at, now=_now(now))


def due_room_grant_revokes(
    store: Persistence, *, placement: HostedPlacement, limit: int, now: float | None = None) -> list[dict[str, Any]]:
    """Owed revokes due now, oldest first; one whose grant has expired is dropped instead. Read-only
    unless an expired row is there to drop, so an idle worker cycle never takes the write lock."""
    return [dict(row) for row in store.hosted_room_peers.due_room_grant_revokes(
        placement=placement, limit=int(limit), now=_now(now))]


def held_room_grant_revokes(
    store: Persistence, *, placement: HostedPlacement, room_id: str, now: float | None = None) -> list[dict[str, Any]]:
    """Retained grants that must be revoked before Disband can forget them."""
    return [dict(row) for row in store.hosted_room_peers.held_room_grant_revokes(
        placement=placement, room_id=room_id, now=_now(now))]


def settle_room_grant_revoke(
    store: Persistence, *, placement: HostedPlacement, room_id: str, member_id: str, grant_digest: str,
    retry_at: float | None = None) -> None:
    """Forget an owed revoke once done (``retry_at`` None), else schedule its next attempt."""
    store.hosted_room_peers.settle_room_grant_revoke(
        placement=placement, room_id=room_id, member_id=member_id, grant_digest=grant_digest,
        retry_at=None if retry_at is None else float(retry_at))


def _claim_values(claims: Mapping[str, Any], keys: tuple[str, ...]) -> dict[str, str]:
    return {key: str(claims.get(key) or "") for key in keys}


def _room_grant_scope_key(claims: Mapping[str, Any]) -> str:
    """Return a stable non-secret key for one room/home/target/profile scope."""
    fields = _claim_values(claims, (
        "room_id", "home_install_id", "authority_gateway_id", "authority_epoch", "member_id", "target_install_id",
        "target_profile"))
    if not all(fields.values()):
        raise HostedRoomError("room grant scope is incomplete")
    return hashlib.sha256(compact_json(fields).encode("utf-8")).hexdigest()


def _grant_claims(claims: Mapping[str, Any]) -> RoomGrantClaims:
    """The grant's claim keys as the scope key and the revocation fence read them."""
    values = _claim_values(claims, (
        "room_id", "home_install_id", "authority_gateway_id", "member_id", "target_install_id", "target_profile"))
    return RoomGrantClaims(
        **values, authority_epoch=int(claims.get("authority_epoch") or 0),
        issued_at=float(claims.get("issued_at") or 0))


def revoke_room_grant_scope(
    store: Persistence, *, placement: HostedPlacement, claims: Mapping[str, Any], expires_at: float,
    now: float | None = None) -> None:
    """Revoke every grant issued at or before now for one exact room scope.

    The record outlives the grant it was made with: an older grant of the scope may live longer, and
    a new invitation makes the scope's reservation live again. No grant issued by now outlives the
    longest status horizon, so the record is kept that long."""
    _room_grant_scope_key(claims)
    timestamp = _now(now)
    expiry = float(expires_at)
    if expiry <= timestamp:
        return
    store.hosted_room_peers.revoke_room_grant_scope(
        placement=placement, claims=_grant_claims(claims),
        expires_at=max(expiry, timestamp + MAX_STATUS_GRANT_TTL_SECONDS), now=timestamp)


def _reservation_claims(claims: Mapping[str, Any]) -> tuple[str, str, str, str, int]:
    """Validate (room_id, member_id, target_profile, authority_gateway_id, authority_epoch)."""
    room_id = _room_id(claims.get("room_id"))
    member_id = _actor_id(claims.get("member_id"), "member_id")
    target_profile = _actor_id(claims.get("target_profile"), "target_profile")
    authority_gateway_id = _actor_id(claims.get("authority_gateway_id"), "authority_gateway_id")
    authority_epoch = int(claims.get("authority_epoch") or 0)
    if authority_epoch < 1:
        raise HostedRoomError("authority_epoch must be positive")
    return (room_id, member_id, target_profile, authority_gateway_id, authority_epoch)


def _reservation_grant(claims: Mapping[str, Any]) -> RoomGrantClaims:
    """The grant's claims with the reservation key validated."""
    room_id, member_id, target_profile, gateway_id, epoch = _reservation_claims(claims)
    return replace(
        _grant_claims(claims), room_id=room_id, member_id=member_id, target_profile=target_profile,
        authority_gateway_id=gateway_id, authority_epoch=epoch)


def reserve_peer_room(
    store: Persistence, *, placement: HostedPlacement, claims: Mapping[str, Any], expires_at: float,
    now: float | None = None) -> None:
    """Fence direct Desktop prompts before the first peer run is admitted."""
    timestamp = _now(now)
    expiry = float(expires_at)
    if expiry <= timestamp:
        raise HostedRoomError("peer room reservation must expire in the future")
    store.hosted_room_peers.reserve_peer_room(
        placement=placement, claims=_reservation_grant(claims), expires_at=expiry, now=timestamp)


def peer_room_grant_is_current(
    store: Persistence, *, placement: HostedPlacement, claims: Mapping[str, Any], now: float | None = None) -> bool:
    """Require a grant to match the target's current live reservation."""
    timestamp = _now(now)
    return store.hosted_room_peers.peer_room_grant_is_current(
        placement=placement, claims=_reservation_grant(claims), now=timestamp)


def room_grant_is_revoked(
    store: Persistence, *, placement: HostedPlacement, claims: Mapping[str, Any], now: float | None = None) -> bool:
    """Return whether a grant predates its exact scope's revocation fence."""
    timestamp = _now(now)
    _room_grant_scope_key(claims)
    return store.hosted_room_peers.room_grant_is_revoked(
        placement=placement, claims=_grant_claims(claims), now=timestamp)


def upsert_remote_run_receipt(
    store: Persistence, *, placement: HostedPlacement, record: Mapping[str, Any], now: float | None = None) -> None:
    """Durably bind one logical peer task attempt to its remote run handle."""
    timestamp = _now(now)
    store.hosted_room_peers.upsert_remote_run_receipt(
        placement=placement, receipt=_typed(RemoteRunReceipt, record), now=timestamp)


def drop_remote_run_receipt(
    store: Persistence, *, placement: HostedPlacement, record: Mapping[str, Any], run_id: str) -> bool:
    """Forget one attempt's receipt, only while it still names *run_id*: the member gateway
    answered that it holds no such run (its admission was refused after the receipt was saved)."""
    return store.hosted_room_peers.drop_remote_run_receipt(
        placement=placement, identity=_typed(RemoteRunIdentity, record), run_id=run_id)


def remote_run_receipt(
    store: Persistence, *, placement: HostedPlacement, record: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the exact durable remote run handle for one task attempt."""
    return store.hosted_room_peers.remote_run_receipt(placement=placement, identity=_typed(RemoteRunIdentity, record))


# --- rooms and events -------------------------------------------------------------
def create_room(
    store: Persistence, *, placement: HostedPlacement, room_id: Any, name: Any, members: Any,
    authority_gateway_id: Any, now: float | None = None, owner: HostedOwnerClaim | None = None,
) -> dict[str, Any]:
    """Create a room, or return the identical existing room idempotently.

    With ``owner`` (``placement='profile'`` only), the owner claim runs first inside the write transaction (after
    payload validation), so the claim commits only together with this create."""
    room_id = _room_id(room_id)
    name = _validate_room_name(name)
    normalized_members, _ = _validate_members(members)
    authority_gateway_id = _actor_id(authority_gateway_id, "authority_gateway_id")
    now = _now(now)
    return store.hosted_rooms.create_room(
        placement=placement, room_id=room_id, name=name, members=normalized_members,
        authority_gateway_id=authority_gateway_id, owner=owner, now=now)


def list_rooms(
    store: Persistence, *, placement: HostedPlacement, include_disbanded: bool = False,
    limit: int = MAX_ROOM_LIST_LIMIT, offset: int = 0
) -> list[dict[str, Any]]:
    """Return one bounded read-only page ordered by most recent change."""
    limit = _bounded_limit(limit, MAX_ROOM_LIST_LIMIT)
    offset = _non_negative(offset, "offset")
    return store.hosted_rooms.list_rooms(
        placement=placement, include_disbanded=include_disbanded, limit=limit, offset=offset)


def list_profile_rooms_with_owners(
    store: Persistence, *, include_disbanded: bool = False
) -> list[tuple[dict[str, Any], str | None]]:
    """Return every profile room paired with its recorded owner (or None) in one read-only scan."""
    return store.hosted_rooms.list_profile_rooms_with_owners(include_disbanded=include_disbanded)


def rename_room(
    store: Persistence, *, placement: HostedPlacement, room_id: Any, event_id: Any, name: Any,
    now: float | None = None) -> dict[str, Any]:
    """Rename a live room and append its replay event atomically."""
    room_id = _room_id(room_id)
    event_id = _event_id(event_id)
    name = _validate_room_name(name)
    now = _now(now)
    return store.hosted_rooms.rename_room(placement=placement, room_id=room_id, event_id=event_id, name=name, now=now)


def append_event(
    store: Persistence, *, placement: HostedPlacement, room_id: Any, event_id: Any, kind: Any, actor: Any,
    payload: Any, authority_gateway_id: Any = None, authority_epoch: Any = None, now: float | None = None,
    expected_latest_seq: int | None = None, control_reserve: bool = False) -> dict[str, Any]:
    """Append one immutable event and allocate its per-room sequence atomically; repeating an ``event_id``
    with identical content returns the original, different content fails closed. ``control_reserve`` lets a
    bounded gateway notice use the control headroom, so a room whose log is full can still say why."""
    room_id = _room_id(room_id)
    event_id = _event_id(event_id)
    if expected_latest_seq is not None:
        _bounded_int(expected_latest_seq, message="expected_latest_seq must be a nonnegative integer")
    kind = _validate_event_kind(kind)
    normalized_actor, _ = _validate_actor(actor, kind=kind)
    # Every admitted actor kind is room-scoped, so authority fields are always required.
    authority_gateway_id = _actor_id(authority_gateway_id, "authority_gateway_id")
    if normalized_actor["kind"] == "gateway" and normalized_actor["id"] != authority_gateway_id:
        raise HostedRoomError("gateway actor.id must match authority_gateway_id")
    authority_epoch = _require_positive_int(authority_epoch, "authority_epoch")
    if not isinstance(payload, dict):
        raise HostedRoomError("payload must be an object")
    _payload_json(payload)
    now = _now(now)
    return store.hosted_rooms.append_event(
        placement=placement, room_id=room_id, event_id=event_id, kind=kind, actor=normalized_actor, payload=payload,
        authority_gateway_id=authority_gateway_id, authority_epoch=authority_epoch,
        expected_latest_seq=expected_latest_seq, now=now,
        **({'control_reserve': True} if control_reserve else {}))


def probe_hosted_room(store: Persistence, *, placement: HostedPlacement, room_id: Any) -> bool:
    """Check room ownership without creating or migrating the shared store; runs on the synchronous
    prompt-admission path for older Desktop clients, so it fails fast under contention instead of blocking
    the WebSocket reader for SQLite's ten-second timeout."""
    return store.hosted_rooms.probe_hosted_room(placement=placement, room_id=_room_id(room_id))


def probe_peer_room_reservation(
    store: Persistence, *, placement: HostedPlacement, room_id: Any, target_profile: Any,
    now: float | None = None) -> bool:
    """Check a peer reservation without creating or migrating shared state."""
    room_id, target_profile, now = _room_id(room_id), _actor_id(target_profile, "target_profile"), _now(now)
    return store.hosted_room_peers.probe_peer_room_reservation(
        placement=placement, room_id=room_id, target_profile=target_profile, now=now)


def room_state(
    store: Persistence, *, placement: HostedPlacement, room_id: Any, include_disbanded: bool = False
) -> dict[str, Any]:
    """Return durable replay and authority state for one room."""
    room_id = _room_id(room_id)
    return store.hosted_rooms.room_state(placement=placement, room_id=room_id, include_disbanded=include_disbanded)


def request_room_stop(
    store: Persistence, *, placement: HostedPlacement, room_id: Any, cancel_id: Any, expected_gateway_id: Any,
    expected_epoch: Any) -> dict[str, Any]:
    """Append an idempotent fence that supersedes earlier user turns."""
    cancel_id = _validate_identifier(cancel_id, label="cancel_id", max_chars=MAX_EVENT_ID_CHARS)
    return append_event(
        store, placement=placement, room_id=room_id,
        event_id=f"room-stop:{hashlib.sha256(cancel_id.encode()).hexdigest()[:32]}",
        kind="room.stop_requested", actor={"kind": "gateway", "id": expected_gateway_id},
        payload={"cancel_id": cancel_id}, authority_gateway_id=expected_gateway_id, authority_epoch=expected_epoch)


def claim_authority(
    store: Persistence, *, placement: HostedPlacement, room_id: Any, expected_gateway_id: Any, expected_epoch: Any,
    new_gateway_id: Any, event_id: Any, now: float | None = None) -> dict[str, Any]:
    """Fence a verified authority transfer with a compare-and-swap epoch; does not decide *when* takeover is
    safe (a replicated driver calls it only after its lease/quorum policy established that the previous
    owner can no longer commit)."""
    room_id = _room_id(room_id)
    expected_gateway_id = _actor_id(expected_gateway_id, "expected_gateway_id")
    new_gateway_id = _actor_id(new_gateway_id, "new_gateway_id")
    event_id = _event_id(event_id)
    expected_epoch = _require_positive_int(expected_epoch, "expected_epoch")
    now = _now(now)
    return store.hosted_rooms.claim_authority(
        placement=placement, room_id=room_id, expected_gateway_id=expected_gateway_id, expected_epoch=expected_epoch,
        new_gateway_id=new_gateway_id, event_id=event_id, now=now)


def disband_room(
    store: Persistence, *, placement: HostedPlacement, room_id: Any, expected_gateway_id: Any, expected_epoch: Any,
    now: float | None = None
) -> dict[str, Any]:
    """Tombstone a room id permanently and idempotently."""
    room_id = _room_id(room_id)
    expected_gateway_id = _actor_id(expected_gateway_id, "expected_gateway_id")
    _require_positive_int(expected_epoch, "expected_epoch")
    now = _now(now)
    return store.hosted_rooms.disband_room(
        placement=placement, room_id=room_id, expected_gateway_id=expected_gateway_id, expected_epoch=expected_epoch,
        now=now)


def read_events(
    store: Persistence, *, placement: HostedPlacement, room_id: Any, since_seq: Any = 0, limit: Any = 100,
    include_disbanded: bool = False
) -> dict[str, Any]:
    """Read a monotonic room-log delta after ``since_seq``."""
    room_id = _room_id(room_id)
    since_seq = _non_negative(since_seq, "since_seq")
    limit = _bounded_limit(limit, MAX_LOG_LIMIT)
    return store.hosted_rooms.read_events(
        placement=placement, room_id=room_id, since_seq=since_seq, limit=limit, include_disbanded=include_disbanded)
