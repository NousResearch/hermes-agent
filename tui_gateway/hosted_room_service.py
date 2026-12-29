"""Production coordinator for same-gateway hosted Discussion rooms."""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import threading
import time
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from itertools import zip_longest
from pathlib import Path
from types import ModuleType
from typing import Any

from gateway import hosted_room_discussion as discussion
from gateway import hosted_room_driver as driver
from gateway import hosted_room_links
from gateway import hosted_rooms
from gateway import hosted_room_router as router
from gateway.hosted_room_context import ROUTING_MODES, room_context
from gateway.hosted_room_policy_checkpoint import HostedRoomPolicyCheckpoint
from gateway.hosted_room_peer import (
    GatewayRoomCatalog, HostedMemberDispatch, PROTOCOL_VERSION, room_grant_hard_expiry,
    room_grant_needs_dispatch_refresh, saved_machine_target)
from tui_gateway import hosted_room_parallel_results as parallel_results
from tui_gateway import hosted_room_prepare_stall as prepare_stall
from tui_gateway import hosted_room_router_call as router_call
from tui_gateway.hosted_room_driver import HostedRoomBinding, HostedRoomRuntime
from tui_gateway.hosted_room_children import RoomChildActivity
from tui_gateway.hosted_room_member_activity import (
    forget_task_progress, record_task_progress, task_is_active, task_progress)
from tui_gateway.hosted_room_outage import MemberOutages
from tui_gateway.hosted_room_server_rpc import HostedRoomServerRPC
from tui_gateway.hosted_room_peer_http import (
    PeerRunsHTTPClient, PeerRunsHTTPError, digest_reauthorization_error)
from tui_gateway.hosted_room_peer_transport import (
    HostedRoomPeerClient, PeerHostedRoomTransport, PeerMemberRoute, build_member_dispatch)
from tui_gateway.hosted_room_saved_routes import SavedRouteClient, SavedRoutes
from persistence.gateway.hosted_rooms import (
    AuthorityConflictError, EventCursorConflictError, HostedPlacement, HostedTaskIdentity,
    InvalidTaskTransitionError, OwedRevokesFullError, PolicySnapshot, RoomConflictError, RoomStopPendingError, StaleTaskError,
    grant_digest)
from persistence_assembly import Persistence, store_location

_HOSTED_ROOM_IDLE_FALLBACK_SECONDS = 5.0
_HOSTED_ROOM_ACTIVE_POLL_SECONDS = 0.25
_HOSTED_ROOM_TERMINAL_GRACE_SECONDS = 30.0
# An unchanged idle room is still prepared this often: retention pruning runs on the clock, not on a change.
_IDLE_ROOM_RECHECK_SECONDS = 300.0
# What a preparation acts on: the room's log position, roster revision and unfinished attempts, and its authority.
_RoomSignal = tuple[driver.RoomChangeRows | None, HostedRoomBinding]

_TERMINAL_STATUSES = ("deferred", "settled", "failed", "cancelled")
_LIVE_STATUSES = ("queued", "running", "stopping")
_STOPPABLE_STATUSES = ("queued", "running", "indeterminate", "deferred", "stopping")
_RETRYABLE_STATUSES = ("indeterminate", "deferred")
# Continue and the router answer re-read the log when an event lands between their read and their write.
_FENCED_APPEND_ATTEMPTS = 3
_APPROVABLE_STATUSES = ("running", "indeterminate", "deferred")
_PEER_RUN_ENDED = frozenset({"completed", "failed", "interrupted", "cancelled"})
# Owed grant revokes run on the room supervisor's cycle, so one short attempt per cycle, then backoff
# up to an hour: a member gateway that accepts and never answers holds the supervisor only briefly.
_OWED_REVOKES_PER_CYCLE = 1
_OWED_REVOKE_TIMEOUT_SECONDS = 3.0
_OWED_REVOKE_FIRST_RETRY_SECONDS = 5.0
_OWED_REVOKE_MAX_RETRY_SECONDS = 3600.0
# A saved-machine route's statuses and the older words its stored row keeps, which any Hermes can read
# (``connecting`` is never stored).
_STORED_ROUTE_STATUS = {"offline": "unavailable", "needs_attention": "needs_reauthorization"}
_LOADED_ROUTE_STATUS = {stored: status for status, stored in _STORED_ROUTE_STATUS.items()}
logger = logging.getLogger(__name__)


class RoomDisbandRefusedError(hosted_rooms.HostedRoomError, RuntimeError):
    """An expected Disband refusal shared by both RPC surfaces."""

    def __init__(self, reason: str, message: str):
        self.reason = reason
        super().__init__(message)


def task_member_id(task: Mapping[str, Any]) -> str:
    return str(task["payload"].get("target_member_id") or task["payload"]["target_profile"])


def _approvable_attempts(tasks) -> set[tuple[str, str, int]]:
    return {(task_member_id(task), task["identity"].task_id, task["execution_generation"])
            for task in tasks if task["status"] in _APPROVABLE_STATUSES}


def attempt_action(kind: str, task: Mapping[str, Any]) -> dict[str, Any]:
    """A pending action naming the exact attempt ``groups.retry``/``discard`` fence on."""
    return {"kind": kind, "member_id": task_member_id(task), "task_id": task["identity"].task_id,
            "execution_generation": task["execution_generation"]}


def _member_activity(task: Mapping[str, Any], owner: str) -> dict[str, Any]:
    identity = task["identity"]
    # The thread and round let a client scope outcomes and the round strip to the discussion that owns the task.
    row = {"member_id": task_member_id(task), "status": str(task["status"]), "thread_id": identity.thread_id}
    if (round_index := discussion.turn_round(identity.turn_id)) is not None:
        row["round_index"] = round_index
    if task.get("started_at") is not None:
        row["started_at"] = task["started_at"]
    return {**row, **task_progress(identity.room_id, identity.task_id, int(task["execution_generation"]),
                                   owner=owner)}


def _discussion_limits(root: Path) -> discussion.DiscussionLimits:
    """Read the room owner's config, never the current member's profile scope. A malformed value
    keeps today's defaults (logged) rather than taking every room on this store offline."""
    from hermes_cli.config_effective import load_user_config_effective
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    token = set_hermes_home_override(str(root))
    try:
        config = load_user_config_effective(root / "config.yaml")
    finally:
        reset_hermes_home_override(token)
    try:
        rooms = config.get("hosted_rooms", {})
        if not isinstance(rooms, Mapping):
            raise discussion.DiscussionValidationError("hosted_rooms must be a mapping")
        settings = rooms.get("discussion", {})
        if not isinstance(settings, Mapping):
            raise discussion.DiscussionValidationError("hosted_rooms.discussion must be a mapping")
        return discussion.DiscussionLimits(
            max_rounds=settings.get("max_rounds", discussion.MAX_DISCUSSION_ROUNDS),
            max_messages=settings.get("max_messages", discussion.MAX_DISCUSSION_MESSAGES))
    except discussion.DiscussionValidationError as exc:
        logger.warning("ignoring hosted_rooms.discussion in %s/config.yaml: %s", root, exc)
        return discussion.DiscussionLimits()


def _hosted_room_turn_timeout_seconds() -> float:
    try:
        agent_timeout = float(os.getenv("HERMES_AGENT_TIMEOUT", "1800"))
    except (TypeError, ValueError):
        agent_timeout = 0.0
    return (agent_timeout if agent_timeout > 0 else 1800.0) + _HOSTED_ROOM_TERMINAL_GRACE_SECONDS


def _grant_revoke_is_terminal(exc: PeerRunsHTTPError) -> bool:
    """Return whether the peer proves the scoped grant is already unusable."""
    return exc.status_code in {401, 403} and exc.error_code in {
        "invalid_room_grant", "room_reauthorization_required"}


def disband_fence(service: Any, room_id: str):
    """The service's Disband fence on new peer routes; a duck-typed service without one has none."""
    fence = getattr(service, "disbanding", None)
    return fence(room_id) if callable(fence) else contextlib.nullcontext()


def route_publication_lock(service: Any):
    """The lock that orders peer-route publication with Disband, when the service has one."""
    lock = getattr(service, "peer_route_lock", None)
    return lock if lock is not None else contextlib.nullcontext()


def _member_of(task: Mapping[str, Any]) -> str:
    payload = task.get("payload") or {}
    return str(payload.get("target_member_id") or payload.get("target_profile") or "")


def _hook(obj: Any, name: str):
    """Optional callable attribute of a duck-typed peer client, or None."""
    value = getattr(obj, name, None)
    return value if callable(value) else None


def _authority(room: Mapping[str, Any]) -> tuple[str, int]:
    return str(room["authority_gateway_id"]), int(room["authority_epoch"])


# Every room service this process built (the standalone one and each gateway authority's): the change
# watcher reads their live status from here instead of knowing how runners hold authorities.
_live_services: weakref.WeakSet = weakref.WeakSet()


_live_services_lock = threading.Lock()


def live_room_services() -> list:
    # A WeakSet changes size when a service is built (another thread hot-serving a profile) or collected;
    # copying under the lock that guards add() is safe against the first, and WeakSet defers removals
    # while it is being iterated, which covers the second.
    with _live_services_lock:
        return list(_live_services)


class HostedRoomService:
    """Own the hosted Discussion policy and its transport-free worker."""

    def __init__(
        self, server: ModuleType, *, store: Persistence, placement: HostedPlacement = "shared",
        peer_routes: Mapping[tuple[str, str], PeerMemberRoute] | None = None,
        peer_clients: Mapping[Any, HostedRoomPeerClient] | None = None) -> None:
        self.server, self.store, self.placement = server, store, placement
        home = store.scope.profile_dir
        # The room file the in-process route resolves event-bound files from; None for a store with no file.
        self.db_path = store_location(store.scope) if placement == "profile" else hosted_rooms.default_db_path(home)
        self._root = home if self.db_path is None else self.db_path.parent
        # Which store's tasks this service's member progress belongs to (``hosted_room_member_activity``).
        self.progress_owner = str(self.db_path) if self.db_path is not None else f"store:{id(self)}"
        self.discussion_limits = _discussion_limits(self.root)
        hosted_rooms.prune_disbanded_rooms(self.store, placement=self.placement)
        self._policy_lock = threading.RLock()
        # Orders each room's Stop with its approval's live check and dispatch, which can wait on another
        # computer: an Allow either reaches the member before Stop marks its attempt stopping, or sees
        # the stop and is refused. Taken before ``_policy_lock``, never inside it. A room's lock lives
        # only while someone holds or waits on it.
        self._approval_stop_locks: weakref.WeakValueDictionary[str, Any] = weakref.WeakValueDictionary()
        # A service-wide override of the per-room locks (``None`` here): set, it orders every room's
        # Stop and approvals under that one lock, as before rooms had their own.
        self._approval_stop_lock: Any = None
        self._pending_actions: dict[tuple[str, str], dict[str, Any]] = {}
        # Guards the two maps a status read projects (pending actions, peer-route status). A leaf
        # lock: nothing is called while holding it, so Desktop's room status never waits behind a
        # room's preparation, which holds ``_policy_lock`` across its log and checkpoint work.
        self._state_lock = threading.Lock()
        self._children = RoomChildActivity(self._child_attempts, self._observe_children)
        self.policy_checkpoint = HostedRoomPolicyCheckpoint(
            self.store, placement=self.placement,
            # One native turn can commit a public reply, a handoff, a read receipt and its
            # terminal. Reporting turns share the visible message cap, even after a Continue.
            max_active_events=(4 * discussion.MAX_DISCUSSION_MEMBERS * self.discussion_limits.max_rounds
                               + 3 * self.discussion_limits.max_messages + 5)
            * (router.MAX_DISCUSSION_CONTINUES + 1))
        self.rpc = self._make_rpc(server)
        self._link_load_error = None
        self._peer_route_status: dict[tuple[str, str], str] = {}
        self._peer_route_reasons: dict[tuple[str, str], str] = {}  # why a saved machine's route is not ready
        self.saved_routes = SavedRoutes(self)
        self.peer_routes: dict[tuple[str, str], PeerMemberRoute] = {}
        self.peer_clients: dict[tuple[str, str], Any] = {}
        # Duck-typed transports of dropped routes, by grant digest, for this process's owed revokes;
        # an HTTP RoomLink revoke always goes through a fresh short-timeout client.
        self._revoke_clients: dict[str, Any] = {}
        # Lock order: peer_route_lock -> _policy_lock. Route sections only compare/persist/publish;
        # never call Stop, recovery or the network while holding either lock.
        self.peer_route_lock = threading.Lock()
        self._disbanding_rooms: set[str] = set()
        self._prepare_stalls = prepare_stall.PrepareStallTracker()
        # Rooms whose last preparation had nothing to do and changed nothing: the state it read and when that
        # expires. While it still reads the same, the worker leaves the room alone (``due_rooms``, #175524).
        self._idle_rooms: dict[str, tuple[_RoomSignal, float]] = {}
        self._due_lead, self._due_turns = 0, [0, 0]  # whose turn it is to lead a pass, and each kind's rotation
        self._router_calls = router_call.RouterCalls(self.store, self.placement)
        try:
            self._load_stored_links()
        except Exception as exc:
            self._link_load_error = str(exc)
        # Set by anything that can record an owed revoke (a peer route, a grant handed in); a revoke
        # owed by an earlier process is found once here.
        self._may_owe_revokes = True
        supplied_clients = dict(peer_clients or {})
        for key, route in dict(peer_routes or {}).items():
            self.peer_routes[key] = route
            client = supplied_clients.get(key, supplied_clients.get(route.target_install_id))
            if client is not None:
                self.peer_clients[key] = client
        self.runtime = HostedRoomRuntime(
            store=self.store, placement=self.placement, rooms=self.bindings, rpc=self.rpc,
            transport_resolver=self._resolve_member_transport, turn_lock=self._turn_lock,
            prepare_room=self._prepare_tracked, publish_terminal=self.publish_terminal,
            pending_action=self._set_pending_action,
            task_progress=functools.partial(record_task_progress, owner=self.progress_owner),
            retire_task_progress=functools.partial(forget_task_progress, owner=self.progress_owner),
            remote_member=self._member_is_peer, confirm_deferred_stop=self._stop_deferred_peer,
            maintain=self._maintain, due_rooms=self.due_rooms,
            poll_interval_seconds=_HOSTED_ROOM_IDLE_FALLBACK_SECONDS,
            active_poll_interval_seconds=_HOSTED_ROOM_ACTIVE_POLL_SECONDS,
            turn_timeout_seconds=_hosted_room_turn_timeout_seconds())
        self.outages = self.runtime.outages = MemberOutages(self)
        with _live_services_lock:
            _live_services.add(self)

    def _make_rpc(self, server):
        return HostedRoomServerRPC(server, db_path=self.db_path, root=self._root, placement=self.placement,
                                   progress_owner=self.progress_owner)

    def _load_stored_links(self) -> None:
        """Rehydrate persisted peer routes; collect per-link errors into one string."""
        stored_links, load_errors = hosted_room_links.load_room_links_tolerant(self.store, placement=self.placement)
        errors = list(load_errors)
        for stored in stored_links:
            key, catalog = (stored.room_id, stored.member_id), stored.catalog
            if PROTOCOL_VERSION not in catalog.protocol_versions:
                errors.append(f"{stored.room_id}:{stored.member_id}:protocol-upgrade-required")
                continue
            self.peer_routes[key] = PeerMemberRoute(
                home_install_id=hosted_rooms.local_authority_gateway_id(),
                member_id=stored.member_id, target_install_id=catalog.installation_id,
                target_profile=stored.target_profile, capability_digest=catalog.catalog_digest,
                execution_policy_digest=catalog.execution_policy.policy_digest,
                cancellation_scope_id=stored.cancellation_scope_id, trace_id=stored.trace_id,
                grant=stored.grant)
            self.peer_clients[key] = PeerRunsHTTPClient(
                base_url=stored.target_url, api_key="", receipt_store=self.store,
                receipt_placement=self.placement)
            self._peer_route_status[key] = (
                _LOADED_ROUTE_STATUS.get(stored.status, stored.status) if stored.connection_id else stored.status)
        if errors:
            self._link_load_error = ",".join(errors)

    @property
    def root(self) -> Path:
        return self._root

    def local_profiles(self) -> tuple[str, ...]:
        from hermes_constants import named_profile_has_identity, named_profile_is_deleted

        profiles, profiles_dir = {"default"}, self.root / "profiles"
        if profiles_dir.is_dir():
            # ``profiles/.deleted/`` is the tombstone dir `hermes profile delete` leaves behind, not a
            # profile: feeding it to validate_roster failed plan_next_task on every cycle (#106847).
            # Marker-less dirs (cron/log side-effect shells) are not profiles either.
            profiles.update(
                path.name for path in profiles_dir.iterdir()
                if path.is_dir() and not path.name.startswith(".")
                and named_profile_has_identity(path) and not named_profile_is_deleted(path))
        return tuple(sorted(profiles))

    def room_profiles(self, room: Mapping[str, Any]) -> tuple[str, ...]:
        """Profiles a SAVED room's roster is checked against. New groups use ``local_profiles``;
        a subclass may keep a seated member valid after it stops being eligible for new groups."""
        return self.local_profiles()

    def bindings(self) -> tuple[HostedRoomBinding, ...]:
        local_gateway_id = hosted_rooms.local_authority_gateway_id()
        return tuple(
            HostedRoomBinding(str(room["room_id"]), *_authority(room))
            for room in hosted_rooms.list_rooms(self.store, placement=self.placement)
            if str(room["authority_gateway_id"]) == local_gateway_id)

    def _room(self, room_id: str) -> dict[str, Any]:
        return hosted_rooms.room_state(self.store, placement=self.placement, room_id=room_id)

    def _owned_authority(self, room_id: str) -> tuple[str, int]:
        """(gateway_id, epoch) of a room this gateway owns; conflict error otherwise."""
        gateway_id, epoch = _authority(self._room(room_id))
        if gateway_id != hosted_rooms.local_authority_gateway_id():
            raise AuthorityConflictError(
                "This Group Chat is managed by another gateway.")
        return gateway_id, epoch

    def _turn_lock(self, profile: str) -> contextlib.AbstractContextManager[Path]:
        from bots.relay import acquire_turn_lock
        return acquire_turn_lock(self.root, profile)

    def start(self) -> None:
        self.runtime.start()

    def stop(self, *, timeout: float = 5.0) -> bool:
        self._children.clear()
        return self.runtime.stop(timeout=timeout)

    def wakeup(self) -> None:
        self.runtime.wakeup()

    def _list_tasks(self, room_id: str, statuses) -> Iterator[Mapping[str, Any]]:
        for status in statuses:
            yield from driver.list_tasks(self.store, placement=self.placement, room_id=room_id, status=status)

    def _save_link(self, *, repin_member: bool = False, **link: Any) -> None:
        """Persist one stored link (``make_stored_link`` keyword fields)."""
        hosted_room_links.save_room_link(
            self.store, hosted_room_links.make_stored_link(**link), placement=self.placement, repin_member=repin_member)

    def register_peer_route(
        self, *, room_id: str, member_id: str, route: PeerMemberRoute,
        client: HostedRoomPeerClient, target_url: str | None = None,
        catalog: GatewayRoomCatalog | None = None, repin_member: bool = False) -> None:
        """Register one verified route and optionally persist its scoped grant. ``repin_member`` moves the
        room's pinned capability digest in the same write."""
        bind_store = _hook(client, "bind_receipt_store")
        if bind_store is not None:
            bind_store(self.store, placement=self.placement)
        if catalog is not None:
            if not route.execution_policy_digest:
                route = replace(
                    route, execution_policy_digest=catalog.execution_policy.policy_digest)
            if (
                route.capability_digest != catalog.catalog_digest
                or route.execution_policy_digest != catalog.execution_policy.policy_digest):
                raise ValueError("peer route does not match its target catalog")
            if target_url is not None:
                self._save_link(
                    room_id=room_id, member_id=member_id, target_url=target_url,
                    target_profile=route.target_profile, grant=route.grant, catalog=catalog,
                    cancellation_scope_id=route.cancellation_scope_id, trace_id=route.trace_id,
                    repin_member=repin_member)
        # Persistence is the publication boundary: a failed disk write must never
        # leave a process-local route that disappears after restart.
        self._publish_route((room_id, member_id), route, client)
        self.runtime.wakeup()

    def _publish_route(self, key: tuple[str, str], route: PeerMemberRoute, client=None) -> None:
        """Make a persisted route live as ``ready`` (and bind its client when given)."""
        with self._policy_lock:
            previous, current = self.peer_routes.get(key), self.peer_clients.get(key)
            # Digests move with a re-seat over a saved machine; the target and the turn's identity do not.
            if (previous is not None and replace(
                    previous, grant=route.grant, capability_digest=route.capability_digest,
                    execution_policy_digest=route.execution_policy_digest) == route
                    and isinstance(current, PeerRunsHTTPClient) and isinstance(client, PeerRunsHTTPClient)
                    and current.base_url == client.base_url):
                # The active worker still polls this client; keep its observed approval identities.
                client = current
            self.peer_routes[key] = route
            with self._state_lock:
                self._peer_route_status[key] = "ready"
                self._peer_route_reasons.pop(key, None)
            self._may_owe_revokes = True
            if client is not None:
                self.peer_clients[key] = client

    def revoke_room_routes(self, room_id: str) -> int:
        """Revoke and forget every scoped peer route for one room; an unreachable target
        leaves the room intact for retry rather than a false disband with a live grant.
        Retained grants are revoked individually: an expired route proves nothing about them."""
        revoked, removed = self._revoke_retained_room_grants(room_id)
        with self._policy_lock:
            routes = [(key, route) for key, route in self.peer_routes.items() if key[0] == room_id]
        for key, route in routes:
            revoke = _hook(self.peer_clients.get(key), "revoke_grant")
            if revoke is None:
                raise RoomDisbandRefusedError(
                    "peer_revoke_unsupported", "The member cannot revoke its group chat grant; retry after upgrading it.")
            try:
                revoke(grant=route.grant)
            except PeerRunsHTTPError as exc:
                if exc.link_reason == "machine_removed":
                    removed = True
                elif not _grant_revoke_is_terminal(exc):
                    raise
        with self.peer_route_lock, self._policy_lock:
            if dict(routes) != {key: route for key, route in self.peer_routes.items() if key[0] == room_id}:
                raise RoomConflictError("Group chat peer routes changed during Disband; retry.")
            revoked.update(grant_digest(route.grant) for _key, route in routes)
            # No retry can reach a machine taken off the saved list: its grants stay owed until they expire
            # (paid if it is saved again) instead of keeping the room undeletable.
            hosted_rooms.retire_room_link_records(
                self.store, placement=self.placement, room_id=room_id, owe_routes=removed,
                revoked_digests=None if removed else revoked)
            for key, _route in routes:
                for table in (self.peer_routes, self.peer_clients):
                    table.pop(key, None)
                with self._state_lock:
                    self._peer_route_status.pop(key, None)
                    self._peer_route_reasons.pop(key, None)
        self.runtime.wakeup()
        return len(routes)

    def _revoke_retained_room_grants(self, room_id: str) -> tuple[set[str], bool]:
        """The held grants' digests once revoked, and whether one is for a machine no longer saved."""
        revoked, removed = set(), False
        for held in hosted_rooms.held_room_grant_revokes(
                self.store, placement=self.placement, room_id=room_id, now=self.runtime.clock()):
            client = PeerRunsHTTPClient(base_url=held["target_url"], api_key="")
            try:
                client.revoke_grant(grant=held["grant"])
            except PeerRunsHTTPError as exc:
                if exc.link_reason == "machine_removed":
                    removed = True
                elif not _grant_revoke_is_terminal(exc):
                    raise
            revoked.add(grant_digest(held["grant"]))
        return revoked, removed

    def hold_grant_revoke(self, *, room_id: str, member_id: str, target_url: str, grant: str) -> None:
        """Hold until the tombstone; a full live hold is refused, never revoked prematurely."""
        try:
            hosted_rooms.hold_room_grant_revoke(
                self.store, placement=self.placement, room_id=room_id, member_id=member_id, target_url=target_url, grant=grant,
                expires_at=room_grant_hard_expiry(grant))
        except OwedRevokesFullError:  # already tombstoned: no live hold to protect
            self._revoke_unowed(room_id=room_id, member_id=member_id, target_url=target_url,
                                grant=grant, client=None)
            return
        with self._policy_lock:
            self._may_owe_revokes = True
        self.runtime.wakeup()

    def owe_grant_revoke(
        self, *, room_id: str, member_id: str, target_url: str, grant: str, client: Any = None) -> None:
        """Record that this home owes a revoke for a grant it was handed (``retry_owed_revokes``).
        With no room left to record it, the grant is revoked at its member's gateway now, and an
        error is raised if that gateway does not confirm it: a live grant is never dropped quietly."""
        try:
            hosted_rooms.owe_room_grant_revoke(
                self.store, placement=self.placement, room_id=room_id, member_id=member_id, target_url=target_url, grant=grant,
                expires_at=room_grant_hard_expiry(grant))
        except OwedRevokesFullError:
            self._revoke_unowed(room_id=room_id, member_id=member_id, target_url=target_url,
                                grant=grant, client=client)
            return
        with self._policy_lock:
            self._may_owe_revokes = True
        self._keep_revoke_client(grant, client)
        self.runtime.wakeup()

    def _revoke_unowed(self, *, room_id: str, member_id: str, target_url: str, grant: str, client: Any) -> None:
        revoke = _hook(client, "revoke_grant") or PeerRunsHTTPClient(
            base_url=target_url, api_key="", timeout_seconds=_OWED_REVOKE_TIMEOUT_SECONDS,
            total_deadline=True).revoke_grant
        try:
            revoke(grant=grant)
        except PeerRunsHTTPError as exc:
            if not _grant_revoke_is_terminal(exc):
                message = (f"revoke for member {member_id} of room {room_id} could not be recorded "
                           f"(too many owed revokes) or sent: {exc}")
                self.runtime._record_error(message)
                raise OwedRevokesFullError(message) from exc

    def _keep_revoke_client(self, grant: str, client: Any) -> None:
        if client is not None and not isinstance(client, PeerRunsHTTPClient):
            self._revoke_clients[grant_digest(grant)] = client

    def ended_room(self, room_id: str) -> dict[str, Any] | None:
        """The kept tombstone of a room this gateway owned and disbanded, else None (live, moved,
        purged or unknown): a grant handed in for it is owed its revoke."""
        try:
            room = hosted_rooms.room_state(self.store, placement=self.placement, room_id=room_id, include_disbanded=True)
        except hosted_rooms.RoomNotFoundError:
            return None
        if room.get("disbanded_at") is None or str(
                room.get("authority_gateway_id")) != hosted_rooms.local_authority_gateway_id():
            return None
        return room

    def _maintain(self) -> bool:
        """The runtime's per-cycle maintenance: True while revokes may still be owed, so their retries
        keep the base poll cadence on a profile whose last room just went."""
        self._children.maintain()
        self.retry_owed_revokes()
        self.saved_routes.maintain()
        return self._may_owe_revokes

    def retry_owed_revokes(self) -> int:
        """Pay one due owed grant revoke per worker cycle, with backoff timed from when the attempt
        ended; returns how many settled. Only the member gateway's answer that the grant is unknown
        or already revoked settles it (a fault there, a 5xx or no answer keeps it owed); an owed
        revoke whose grant has expired is dropped. Nothing here names the grant. A gateway that
        never seated a peer member owes nothing, so its cycles do not touch the store."""
        if not self._may_owe_revokes:
            return 0
        settled = 0
        for owed in hosted_rooms.due_room_grant_revokes(
                self.store, placement=self.placement, limit=_OWED_REVOKES_PER_CYCLE, now=self.runtime.clock()):
            if any(saved_machine_target(owed["target_url"])):
                # Reaching the machine can take a minute: off this thread, the next try already scheduled.
                self._reschedule_owed_revoke(owed)
                self.saved_routes.pay_revoke(functools.partial(self._pay_owed_revoke, owed, reschedule=False))
            else:
                settled += self._pay_owed_revoke(owed)
        with self._policy_lock:  # owe_grant_revoke sets the flag under it after its write
            self._may_owe_revokes = bool(self.peer_routes) or hosted_rooms.owes_room_grant_revokes(self.store, placement=self.placement)
        return settled

    def _reschedule_owed_revoke(self, owed: Mapping[str, Any]) -> None:
        delay = min(_OWED_REVOKE_MAX_RETRY_SECONDS,
                    _OWED_REVOKE_FIRST_RETRY_SECONDS * 2 ** min(int(owed["attempts"]), 20))
        hosted_rooms.settle_room_grant_revoke(
            self.store, placement=self.placement, room_id=str(owed["room_id"]), member_id=str(owed["member_id"]),
            grant_digest=str(owed["grant_digest"]), retry_at=self.runtime.clock() + delay)

    def _pay_owed_revoke(self, owed: Mapping[str, Any], *, reschedule: bool = True) -> bool:
        key = {k: str(owed[k]) for k in ("room_id", "member_id", "grant_digest")}
        try:
            client = self._revoke_clients.get(key["grant_digest"]) or PeerRunsHTTPClient(
                base_url=str(owed["target_url"]), api_key="", timeout_seconds=_OWED_REVOKE_TIMEOUT_SECONDS,
                total_deadline=True)
            client.revoke_grant(grant=str(owed["grant"]))
        except Exception as exc:  # health: allow BLE001 -- every transport fault retains debt with backoff and records an error
            if not (isinstance(exc, PeerRunsHTTPError) and _grant_revoke_is_terminal(exc)):
                if reschedule:
                    self._reschedule_owed_revoke(owed)
                self.runtime._record_error(
                    f"revoke owed for member {key['member_id']} of room {key['room_id']} is pending: {exc}")
                return False
        hosted_rooms.settle_room_grant_revoke(self.store, placement=self.placement, **key)
        self._revoke_clients.pop(key["grant_digest"], None)
        return True

    def _resolve_member_transport(self, binding: HostedRoomBinding, task: Mapping[str, Any], *, observe_only=False):
        payload = task.get("payload", {})
        member_id = str(payload.get("target_member_id") or payload.get("target_profile") or "")
        key = (binding.room_id, member_id)
        route = self.peer_routes.get(key)
        if route is None:
            if self._member_is_peer(binding.room_id, member_id):
                raise RuntimeError("peer room route is unavailable")
            return self.rpc
        client = self.peer_clients.get(key)
        if client is None:
            raise RuntimeError("peer room client is unavailable")
        identity = task.get("identity")
        execution_generation = int(task.get("execution_generation") or 0)
        if observe_only:
            # A status read may only observe an already-admitted run. It never performs admission
            # recovery, changes the shared client's current observation, or upgrades route status.
            if not isinstance(identity, HostedTaskIdentity) or identity.room_id != binding.room_id or execution_generation < 1:
                raise ValueError("peer observation requires an exact room attempt")
            return PeerHostedRoomTransport(binding=binding, route=route, client=client,
                                           source_event_seq=int(payload["source_event_seq"]), task_id=identity.task_id,
                                           execution_generation=execution_generation)
        bind_observation = _hook(client, "bind_observation")
        if (
            bind_observation is not None and isinstance(identity, HostedTaskIdentity)
            and execution_generation > 0):
            bind_observation(task_id=identity.task_id, execution_generation=execution_generation)

        tracked_client = self._tracked_client(key, client)
        if self.saved_routes.owns(key) and task.get("status") == "queued":
            self.saved_routes.warm(key)
        self._recover_peer_admission(binding, task, route, tracked_client)
        return PeerHostedRoomTransport(
            binding=binding, route=route, client=tracked_client,
            source_event_seq=int(payload.get("source_event_seq") or 0),
            task_id=getattr(identity, "task_id", None), execution_generation=execution_generation)

    def _tracked_client(self, key: tuple[str, str], client: Any) -> Any:
        if self.saved_routes.owns(key):
            return SavedRouteClient(self.saved_routes, key, client)

        def set_status(status: str):
            return lambda: self._set_route_status(*key, status)
        return _RouteStatusPeerClient(
            client, live=lambda: key in self.peer_routes, on_ready=set_status("ready"),
            on_reauthorization=set_status("needs_reauthorization"),
            on_unavailable=set_status("unavailable"),
            on_refreshed=lambda grant, catalog=None, previous=None: self._rotate_route_grant(
                *key, grant, catalog, previous=previous))

    def _recover_peer_admission(
        self, binding: HostedRoomBinding, task: Mapping[str, Any], route: PeerMemberRoute,
        client: Any) -> None:
        """Rediscover an admitted peer run without advancing its generation."""
        recover = _hook(client, "recover_dispatch")
        identity, payload = task.get("identity"), task.get("payload")
        execution_generation = int(task.get("execution_generation") or 0)
        if (
            recover is None or not isinstance(identity, HostedTaskIdentity)
            or not isinstance(payload, Mapping) or execution_generation < 1
            or task.get("status") not in {"indeterminate", "stopping", "deferred"}):
            return
        prompt = payload.get("prompt")
        source_event_seq = int(payload.get("source_event_seq") or 0)
        if not isinstance(prompt, str) or source_event_seq < 1 or not route.trace_id:
            raise RuntimeError("peer room admission identity is unavailable for recovery")
        dispatch = build_member_dispatch(
            binding=binding, route=route, room_id=identity.room_id, task_id=identity.task_id,
            target_profile=route.target_profile, execution_generation=execution_generation,
            source_event_seq=source_event_seq, prompt=prompt, trace_id=route.trace_id,
            thread_id=identity.thread_id, turn_id=identity.turn_id, room_followup=payload.get("room_followup"))
        refresh = _hook(client, "refresh_receipt")
        if task.get("status") == "deferred" and refresh is not None:
            refresh(dispatch=dispatch.as_mapping(), grant=route.grant)
        recover(dispatch=dispatch.as_mapping(), grant=route.grant)

    def close_peer_admission(self, binding: HostedRoomBinding, task: Mapping[str, Any]) -> bool:
        """Whether a deferred peer turn's admission key is closed on its member's gateway, which
        then never had the run and never will. False: that gateway has the run, and its receipt is
        now saved for Stop. Never sends the admission, so it never starts the turn. A missing route
        raises RuntimeError; an unreachable or too-old member gateway raises PeerRunsHTTPError."""
        key = (binding.room_id, _member_of(task))
        route, client = self.peer_routes.get(key), self.peer_clients.get(key)
        close = _hook(client, "close_admission")
        if route is None or close is None:
            raise RuntimeError("peer room route is unavailable")
        identity, payload = task["identity"], task["payload"]
        if not route.trace_id:
            raise RuntimeError("peer room admission identity is unavailable for recovery")
        dispatch = build_member_dispatch(
            binding=binding, route=route, room_id=identity.room_id, task_id=identity.task_id,
            target_profile=route.target_profile, execution_generation=int(task["execution_generation"]),
            source_event_seq=int(payload["source_event_seq"]), prompt=str(payload["prompt"]),
            trace_id=route.trace_id, thread_id=identity.thread_id, turn_id=identity.turn_id, room_followup=payload.get("room_followup"))
        result = close(dispatch=dispatch.as_mapping(), grant=route.grant)
        return isinstance(result, Mapping) and result.get("closed") is True

    def _member_is_peer(self, room_id: str, member_id: str) -> bool:
        for m in self._room(room_id).get("members") or []:
            if isinstance(m, Mapping) and str(
                    m.get("member_id") or m.get("profile") or "") == member_id:
                target = m.get("target")
                return isinstance(target, Mapping) and target.get("kind") == "peer"
        return False

    def route_status(self, key: tuple[str, str]) -> str:
        with self._state_lock:
            return self._peer_route_status.get(key, "")

    def _set_route_status(self, room_id: str, member_id: str, status: str, reason: str = "") -> None:
        key = (room_id, member_id)
        with self._policy_lock, self._state_lock:
            previous = self._peer_route_status.get(key)
            if (previous, self._peer_route_reasons.get(key, "")) == (status, reason):
                return
            self._peer_route_status[key], self._peer_route_reasons[key] = status, reason
        if status in (previous, "connecting"):  # only the reason moved, or nothing the store keeps
            return
        hosted_room_links.mark_room_link_status(
            self.store, placement=self.placement, room_id=room_id, member_id=member_id,
            status=_STORED_ROUTE_STATUS.get(status, status))

    def _set_pending_action(
        self, room_id: str, member_id: str, action: Mapping[str, Any] | None) -> None:
        with self._policy_lock, self._state_lock:
            if action is None:
                self._pending_actions.pop((room_id, member_id), None)
            else:
                self._pending_actions[(room_id, member_id)] = {**action, "member_id": member_id}

    @contextlib.contextmanager
    def disbanding(self, room_id: str):
        """Fence new routes while Stop runs outside the publication and policy locks."""
        with self.peer_route_lock:
            if room_id in self._disbanding_rooms:
                raise RoomDisbandRefusedError(
                    "room_disbanding_retry", "The group chat is already disbanding; retry deletion.")
            self._disbanding_rooms.add(room_id)
        try:
            yield
        finally:
            with self.peer_route_lock:
                self._disbanding_rooms.remove(room_id)

    def route_authority(self, room_id: str) -> tuple[str, int]:
        """Check publication authority under peer_route_lock, including an in-progress Disband."""
        if room_id in self._disbanding_rooms:
            from persistence.core.errors import AuthorityRefusal
            # Stop can still fail: this temporary refusal must not owe a surviving route's revoke.
            raise AuthorityRefusal("room_disbanding_retry")
        return self._owned_authority(room_id)

    def _rotate_route_grant(
        self, room_id: str, member_id: str, grant: str, catalog: GatewayRoomCatalog | None = None,
        previous: str | None = None) -> None:
        """Persist a target-refreshed scoped grant before publishing it live. A renewal of
        ``previous`` is published only while the route still holds that grant: a re-seat that
        landed meanwhile stays the route's, and the renewal serves only the turn that asked."""
        with self.peer_route_lock:
            self.route_authority(room_id)
            self._rotate_live_route_grant(room_id, member_id, grant, catalog, previous)

    def _rotate_live_route_grant(
        self, room_id: str, member_id: str, grant: str, catalog: GatewayRoomCatalog | None,
        previous: str | None) -> None:
        """Compare, persist and publish while registration and Disband are excluded."""
        key = (room_id, member_id)
        route = self.peer_routes.get(key)
        if route is None:
            raise RuntimeError("peer room route is unavailable")
        if previous is not None and route.grant != previous:
            return
        stored = next((
            l for l in hosted_room_links.load_room_links(self.store, placement=self.placement)
            if (l.room_id, l.member_id) == key), None)
        if stored is None:
            raise RuntimeError("peer room route cannot be renewed before persistence")
        digests = {}
        if catalog is not None:
            if (
                catalog.installation_id != route.target_install_id
                or catalog.execution_policy.target_profile != route.target_profile
                or PROTOCOL_VERSION not in catalog.protocol_versions
                or not stored.connection_id and "direct" not in catalog.link_modes or not catalog.text
                or catalog.execution_policy.policy_digest != route.execution_policy_digest):
                self._set_route_status(room_id, member_id, "needs_reauthorization")
                raise RuntimeError(
                    "peer room execution policy changed; reauthorization is required")
            digests = {
                "capability_digest": catalog.catalog_digest,
                "execution_policy_digest": catalog.execution_policy.policy_digest}
        self._save_link(
            room_id=room_id, member_id=member_id, target_url=stored.target_url,
            target_profile=stored.target_profile, grant=grant, catalog=catalog or stored.catalog,
            cancellation_scope_id=stored.cancellation_scope_id, trace_id=stored.trace_id)
        self._publish_route(key, replace(route, grant=grant, **digests))

    def _saved_machine(self, key: tuple[str, str]) -> str:
        """The saved machine this member is reached over; empty for a RoomLink address."""
        return saved_machine_target(str(getattr(self.peer_clients.get(key), "base_url", "")))[0]

    def _route_statuses(self, room_id: str | None = None) -> list[dict[str, Any]]:
        with self._state_lock:
            rows = [(key, status, self._peer_route_reasons.get(key))
                    for key, status in sorted(self._peer_route_status.items())]
        return [
            self.outages.overlay({
                "room_id": key[0], "member_id": key[1], "status": status, **({"reason": reason} if reason else {}),
                **({"connection_id": machine} if (machine := self._saved_machine(key)) else {})})
            for key, status, reason in rows if room_id is None or key[0] == room_id]

    def _events(self, room_id: str) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        cursor = 0
        while True:
            page = hosted_rooms.read_events(
                self.store, placement=self.placement, room_id=room_id, since_seq=cursor,
                limit=hosted_rooms.MAX_LOG_LIMIT)
            rows = page.get("events")
            if isinstance(rows, list):
                events.extend(row for row in rows if isinstance(row, dict))
            next_cursor = int(page.get("cursor") or cursor)
            if not page.get("has_more"):
                return events
            if next_cursor <= cursor:
                raise RuntimeError("hosted room replay cursor did not advance")
            cursor = next_cursor

    def _policy_snapshot(self, room: Mapping[str, Any]) -> PolicySnapshot:
        return self.policy_checkpoint.snapshot(
            room_id=str(room["room_id"]), latest_seq=int(room["latest_seq"]))

    def _publish_terminal_tasks(self, room: Mapping[str, Any], snapshot=None, *, waiting_sources=None) -> bool:
        changed, room_id, local_profiles = False, str(room["room_id"]), self.room_profiles(room)
        cursor = int(room["latest_seq"])
        pending = driver.unpublished_tasks(self.store, placement=self.placement, room_id=room_id)
        # Preserve status priority and admission order, then let each cohort publish in roster order.
        pending.sort(key=lambda task: _TERMINAL_STATUSES.index(task["status"]))
        for task, mode in parallel_results.publishable(
                self, room, pending, snapshot, waiting_sources=waiting_sources):
            status, execution_generation = task["status"], int(task["execution_generation"])
            task_events = self.policy_checkpoint.events_for_task(
                room_id=room_id, source_event_seq=int(task["payload"]["source_event_seq"]),
                input_context=task["payload"].get("input_context"), task_id=task["identity"].task_id)
            plan = discussion.reconstruct_task_plan(
                room, task_events, task, local_profiles=local_profiles)
            message_id = f"dmessage:{task['identity'].task_id.removeprefix('dtask:')}"
            if any(event.get("event_id") == message_id and event["kind"] == "message.member" for event in task_events):
                # Finish an already visible immutable reply even if a later request arrived.
                mode = "normal"  # finish an already published final reply across a concurrent Stop
                if not task["payload"].get("room_followup"):
                    task_events = [event for event in task_events if event["kind"] != "message.user"
                                   or int(event["seq"]) <= int(task["payload"]["source_event_seq"])]
            result = task.get("result")
            if mode == "cancel":
                status, result = "cancelled", {"reason": "The room task was stopped or superseded."}
            elif mode == "lost":
                status, result = "failed", {"error": "The delegated result for this member is unavailable."}
            publication = discussion.plan_publication(
                room, task_events, plan, status=status, result=result, suppress_reply=(mode == "silent"),
                execution_generation=execution_generation if status == "deferred" else None,
                local_profiles=local_profiles, room_context=room_context(
                    self.store, placement=self.placement, room_id=room_id,
                    before_seq=task["payload"]["source_event_seq"]))
            for event in publication.events:
                appended = hosted_rooms.append_event(
                    self.store, placement=self.placement, **event.append_kwargs(room_id),
                    expected_latest_seq=cursor)
                cursor = max(cursor, int(appended["seq"]))
            changed = True
            if publication.record is not None:
                cursor = self._append_tool_record(room_id, publication.record, cursor)
        return changed

    def _append_tool_record(self, room_id: str, record: discussion.EventPlan, cursor: int) -> int:
        """Append a settled reply's optional tool record after its settlement. The reply and settlement
        already took exactly main's capacity; a record the room has no space for (or any other refusal)
        is left out, never an error of the turn."""
        try:
            appended = hosted_rooms.append_event(self.store, placement=self.placement, **record.append_kwargs(room_id))
        except Exception:
            logger.debug("room %s: tool record %s not appended", room_id, record.event_id, exc_info=True)
            return cursor
        return max(cursor, int(appended["seq"]))

    def _append_room_status(
        self, room: Mapping[str, Any], decision: discussion.DiscussionDecision, *, expected_latest_seq=None) -> None:
        if decision.discussion_event_id is None:
            return
        gateway_id, epoch = _authority(room)
        # A continued discussion completes again under a new id; the first completion keeps the legacy one.
        suffix = f":c{decision.continues}" if decision.continues else ""
        if decision.handoff_seq is not None:
            suffix += f":h{decision.handoff_seq}"
        hosted_rooms.append_event(
            self.store, placement=self.placement, room_id=str(room["room_id"]),
            event_id=f"dactivity:{decision.discussion_event_id}:{decision.reason}{suffix}",
            kind="room.activity", actor={"kind": "gateway", "id": gateway_id},
            payload={
                "status": decision.status, "reason_code": decision.reason,
                "thread_id": decision.thread_id,
                "discussion_event_id": decision.discussion_event_id},
            authority_gateway_id=gateway_id, authority_epoch=epoch, expected_latest_seq=expected_latest_seq)

    def due_rooms(self, bindings: Sequence[HostedRoomBinding]) -> list[HostedRoomBinding]:
        """The rooms a worker pass has to visit, from one read of the store: every room but the unchanged idle
        ones. Slots are few, so rooms with a turn waiting to start alternate with the others: quiet rooms do not
        hold up a message, and turns that keep retrying an offline gateway do not hold up another room."""
        rows = driver.room_change_rows(self.store, placement=self.placement)
        blocked, now = set(self.runtime.status()["blocked_rooms"]), time.monotonic()
        waiting, others = [], []
        for binding in bindings:
            row = rows.get(binding.room_id)
            at_rest_as, expires_at = self._idle_rooms.get(binding.room_id, (None, 0.0))
            if row is not None and any(task[1] == "queued" for task in row.tasks):
                waiting.append(binding)
            elif binding.room_id in blocked or (row, binding) != at_rest_as or now >= expires_at:
                others.append(binding)
        # The two kinds lead in turn, pass by pass, each with a rotation of its own that moves when it leads: with
        # a single free slot every room still gets it within two passes per room of its kind.
        kinds = [sorted(kind, key=lambda binding: binding.room_id) for kind in (waiting, others)]
        lead = self._due_lead if kinds[self._due_lead] else 1 - self._due_lead
        self._due_lead = 1 - lead
        self._due_turns[lead] += 1
        for i, kind in enumerate(kinds):
            at = self._due_turns[i] % max(1, len(kind))
            kinds[i] = kind[at:] + kind[:at]
        return [binding for pair in zip_longest(kinds[lead], kinds[1 - lead]) for binding in pair if binding is not None]

    def _room_signal(self, binding: HostedRoomBinding) -> _RoomSignal:
        return driver.room_change_rows(
            self.store, placement=self.placement, room_id=binding.room_id).get(binding.room_id), binding

    def prepare_room(self, binding: HostedRoomBinding) -> None:
        with self._policy_lock:
            signal, now = self._room_signal(binding), time.monotonic()
            self._idle_rooms.pop(binding.room_id, None)
            decided = self._prepare_changed_room(binding, self._room(binding.room_id))
        # Observing an admitted run may involve peer I/O. Only an outstanding report that can
        # advance without a room write needs another poll before the idle recheck.
        if decided in {"settled", "idle", "bounded"} and parallel_results.prepare_followups(self, binding):
            return
        with self._policy_lock:
            # Only a pass that found nothing to do is remembered, and only if the room still reads as it did
            # before the pass: a write that landed meanwhile, the pass's own included, gets the next pass.
            # An unresolved attempt needs the worker even in a room with nothing to plan.
            if (decided == "idle" and signal[0] is not None
                    and all(task[1] == "deferred" for task in signal[0].tasks)
                    and self._room_signal(binding) == signal):
                # A turn waiting for an offline member brings the room back when its next try is due.
                retry = self.runtime.retry_wait(binding.room_id) if signal[0].tasks else None
                self._idle_rooms[binding.room_id] = signal, now + min(
                    _IDLE_ROOM_RECHECK_SECONDS, _IDLE_ROOM_RECHECK_SECONDS if retry is None else retry)

    def _prepare_changed_room(
            self, binding: HostedRoomBinding, room: Mapping[str, Any]) -> discussion.DecisionStatus | None:
        """Publish finished turns and admit the next one; the planner's decision, or None when it did not run."""
        with self._policy_lock:
            snapshot = self._policy_snapshot(room)  # sync() side effect feeds the publish below
            waiting_sources = set()
            try:
                changed = self._publish_terminal_tasks(room, snapshot, waiting_sources=waiting_sources)
            except EventCursorConflictError:
                # Rebuild publication next poll; the settled task is never readmitted.
                return None
            if changed or waiting_sources:
                room = self._room(binding.room_id)
                # Results stay held for this batch. Its waiting children must not own a different
                # thread's foreground slot; select another pending source before polling them.
                snapshot = self.policy_checkpoint.snapshot(room_id=binding.room_id,
                    latest_seq=int(room["latest_seq"]), defer_sources=frozenset(waiting_sources))
            self.policy_checkpoint.compact_completed(room_id=binding.room_id)
            driver.prune_published_terminal_tasks(
                self.store, placement=self.placement, room_id=binding.room_id, clock=self.runtime.clock)
            if live := list(self._list_tasks(binding.room_id, _LIVE_STATUSES)):
                parallel_results.cancel_superseded_work(self, binding, live, snapshot)
                return None
            # The snapshot holds one active discussion; its latest user message opened it.
            source_seq = max(
                (int(event["seq"]) for event in snapshot.events if event.get("kind") == "message.user"), default=None)
            decision = discussion.plan_next_task(
                room, list(snapshot.events), local_profiles=self.room_profiles(room),
                initial_watermarks=snapshot.watermarks, freeze_input_context=True, limits=self.discussion_limits,
                room_context=None if source_seq is None else room_context(
                    self.store, placement=self.placement, room_id=binding.room_id, before_seq=source_seq))
            if decision.tasks:
                if decision.source_event_seq not in waiting_sources:
                    parallel_results.admit_assignment(self, decision.tasks, cursor=snapshot.through_seq)
                    return decision.status
                # The whole batch is already durable and waiting for a child's report to publish.
                decision = replace(decision, status="idle", task=None, tasks=())
            if decision.status == "task" and decision.task is not None:
                # By task id second: a peer seat pinned anew mid-turn plans the same task under another turn id.
                existing = driver.get_task_for_turn(
                    self.store, decision.task.identity, placement=self.placement) or next((
                        task for task in self._list_tasks(binding.room_id, _RETRYABLE_STATUSES)
                        if task["identity"].task_id == decision.task.identity.task_id), None)
                legacy_payload = dict(decision.task.payload)
                legacy_payload.pop("input_context", None)
                if existing is not None and "input_context" in existing["payload"]:
                    # A rebuilt cache may add older committed context. The slot
                    # already belongs to its original, frozen admission.
                    prior_events = self.policy_checkpoint.events_for_task(
                        room_id=binding.room_id, source_event_seq=existing["payload"]["source_event_seq"],
                        input_context=existing["payload"]["input_context"], task_id=existing["identity"].task_id)
                    discussion.reconstruct_task_plan(room, prior_events, existing, local_profiles=self.room_profiles(room))
                    admitted = existing
                elif existing is not None and existing["payload"] == legacy_payload:
                    discussion.reconstruct_task_plan(room, list(snapshot.events), existing,
                                                     local_profiles=self.room_profiles(room))
                    admitted = existing
                elif decision.reason == "peer_handoff" or decision.task.payload.get("host_assignment"):
                    try:
                        admitted = self.store.hosted_room_driver.admit_task(
                            decision.task.identity, placement=self.placement, payload=decision.task.payload,
                            now=self.runtime.clock(), expected_latest_seq=snapshot.through_seq)
                    except StaleTaskError:
                        return None
                else:
                    admitted = driver.admit_task(
                        self.store, decision.task.identity, placement=self.placement,
                        payload=decision.task.payload, clock=time.time)
                # A stop can race the policy read from another process: re-read after admission
                # and cancel a task whose source event is now behind the room stop fence.
                fence = self._policy_snapshot(self._room(binding.room_id)).stopped_through_seq
                if decision.source_event_seq is not None and decision.source_event_seq < fence:
                    self.runtime.cancel(
                        admitted["identity"], cancel_id=f"stop-fence:{fence}", acknowledge=False)
                if ((decision.source_event_seq is None or decision.source_event_seq >= fence)
                        and self.runtime.deferred_retry_due(admitted, claim=True)):
                    # No live task holds this room: wake the worker so it retries the
                    # deferred turn now instead of waiting for an explicit Retry. The claim
                    # keeps a pass that returns early from waking again until a delay passes.
                    self.runtime.wakeup()
            elif decision.status in {"settled", "bounded"}:
                self._append_room_status(room, decision, expected_latest_seq=(snapshot.through_seq if decision.handoff_seq is not None else None))
            elif decision.status == "route":
                self._start_router(binding, room, snapshot, decision)
            return decision.status

    def profile_homes(self) -> Mapping[str, Path]:
        """Profile name -> home, for the router's member roles (``profile.yaml`` descriptions)."""
        return {name: self.root if name == "default" else self.root / "profiles" / name
                for name in self.local_profiles()}

    def _start_router(self, binding: HostedRoomBinding, room: Mapping[str, Any], snapshot: PolicySnapshot,
                      decision: discussion.DiscussionDecision) -> None:
        """Ask the router on its own thread; the Send RPC and the policy lock never wait on a model."""
        source = next(event for event in snapshot.events if event.get("event_id") == decision.discussion_event_id)
        context = room_context(self.store, placement=self.placement, room_id=binding.room_id, before_seq=int(source["seq"]))
        key = (binding.room_id, str(decision.discussion_event_id))
        self._router_calls.start(
            key, lambda: router_call.ask_router(root=self.root, store=self.store, placement=self.placement, room=room, discussion=source,
                                                context=context, homes=self.profile_homes()),
            lambda picked: self._record_route(binding, decision, picked))

    def _record_route(self, binding: HostedRoomBinding, asked: discussion.DiscussionDecision,
                      picked: tuple[str, ...] | None) -> None:
        """Write the router's answer only when the room still waits for exactly this message's route: a
        Stop or a newer message in the thread while the call ran makes the answer moot. Stop and Send append
        without the policy lock, so the write carries the log position the plan was read at and a changed
        log re-plans instead of recording a route over a Stop."""
        for _attempt in range(_FENCED_APPEND_ATTEMPTS):
            with self._policy_lock:
                room = self._room(binding.room_id)
                snapshot = self._policy_snapshot(room)
                current = discussion.plan_next_task(
                    room, list(snapshot.events), local_profiles=self.room_profiles(room),
                    initial_watermarks=snapshot.watermarks, freeze_input_context=True, limits=self.discussion_limits,
                    room_context=room_context(self.store, placement=self.placement, room_id=binding.room_id,
                                              before_seq=asked.source_event_seq))
                if (current.status, current.discussion_event_id) != ("route", asked.discussion_event_id):
                    return
                gateway_id, epoch = _authority(room)
                try:
                    hosted_rooms.append_event(
                        self.store, placement=self.placement, room_id=binding.room_id,
                        event_id=router.routed_event_id(str(asked.discussion_event_id)),
                        kind=router.ROUTED_EVENT_KIND, actor={"kind": "gateway", "id": gateway_id},
                        payload=router.routed_payload(discussion_event_id=str(asked.discussion_event_id),
                                                      thread_id=str(asked.thread_id), member_ids=picked),
                        authority_gateway_id=gateway_id, authority_epoch=epoch,
                        expected_latest_seq=int(room["latest_seq"]))
                except EventCursorConflictError:
                    continue
            break
        self.runtime.wakeup()

    def continue_room(self, room_id: str, *, discussion_event_id: str) -> dict[str, Any]:
        """The user's Continue on a discussion paused at its cap: one more budget of rounds and messages."""
        gateway_id, epoch = self._owned_authority(room_id)
        with self._policy_lock:
            event = self._append_continue(room_id, discussion_event_id, gateway_id, epoch)
        self._prepare_stalls.clear(room_id)
        binding = next((b for b in self.bindings() if b.room_id == room_id), None)
        if binding is not None:
            with contextlib.suppress(Exception):
                self._prepare_tracked(binding)
        self.runtime.wakeup()
        return event

    def _append_continue(self, room_id: str, discussion_event_id: str, gateway_id: str, epoch: int) -> dict[str, Any]:
        """Append ``room.continued`` only onto the exact log the pause was read from. Stop and Send append
        without the policy lock, so a Stop or a newer message landing between the read and the write must
        refuse the Continue (re-read once more), never reopen the discussion over them."""
        for _attempt in range(_FENCED_APPEND_ATTEMPTS):
            events = self._events(room_id)
            paused = router.paused_discussion(events, discussion_event_id)
            if paused is None:
                raise hosted_rooms.HostedRoomError("This discussion is not paused.")
            if paused["grant"] > router.MAX_DISCUSSION_CONTINUES:
                raise hosted_rooms.HostedRoomError("This discussion already used every Continue.")
            try:
                return hosted_rooms.append_event(
                    self.store, placement=self.placement, room_id=room_id, event_id=f"dcontinue:{discussion_event_id}:{paused['grant']}",
                    kind=router.CONTINUED_EVENT_KIND, actor={"kind": "gateway", "id": gateway_id},
                    payload={"discussion_event_id": discussion_event_id, "thread_id": paused["thread_id"],
                             "grant": paused["grant"]},
                    authority_gateway_id=gateway_id, authority_epoch=epoch,
                    expected_latest_seq=max((int(event["seq"]) for event in events), default=0))
            except EventCursorConflictError:
                continue
        raise hosted_rooms.HostedRoomError("The room kept changing; try Continue again.")

    def _prepare_tracked(self, binding: HostedRoomBinding, *, retry_stalled: bool = False) -> None:
        """``prepare_room`` with its failures counted per room: a stalled room is skipped (not retried)
        until the next Send or Retry, and is reported once in the room (hosted_room_prepare_stall)."""
        stalls = self._prepare_stalls
        if stalls.stalled(binding.room_id) and not retry_stalled:
            return
        try:
            self.prepare_room(binding)
        except Exception as exc:
            if stalls.failed(binding.room_id, exc):
                prepare_stall.report_stall(self.store, binding.room_id, exc, placement=self.placement)
            raise
        stalls.clear(binding.room_id)

    def publish_terminal(self, binding: HostedRoomBinding, task: Mapping[str, Any]) -> None:
        # A deferred peer still owns this generation; Retry resumes its existing run.
        if task["status"] != "deferred" or not self._member_is_peer(binding.room_id, task_member_id(task)):
            forget_task_progress(binding.room_id, task["identity"].task_id, int(task["execution_generation"]),
                                 owner=self.progress_owner)
        self._prepare_tracked(binding)
        self.runtime.wakeup()

    def create_room(self, *, room_id: str, name: str, members: Any) -> dict[str, Any]:
        normalized = discussion.validate_roster(members, local_profiles=self.local_profiles())
        room = hosted_rooms.create_room(
            self.store, placement=self.placement, room_id=room_id, name=name,
            members=[
                {
                    "member_id": member.member_id, "profile": member.profile,
                    "handle": member.handle, "target": dict(member.target or {}),
                    **({"display_name": member.display_name} if member.display_name else {})}
                for member in normalized],
            authority_gateway_id=hosted_rooms.local_authority_gateway_id())
        self.runtime.wakeup()
        return room

    def replace_members(self, *, room_id: str, event_id: str, expected_revision: int, members: Any,
                        eligible_profiles=None, refused_profiles=None) -> dict[str, Any]:
        from gateway.session_hosted_members import refuse_unseatable
        from session_rules.hosted_rooms import _event_id
        room_id = hosted_rooms._room_id(room_id)
        event_id = f"members:{_event_id(event_id)}"
        # Check the wrapped id too: the membership operation owns its event namespace.
        _event_id(event_id)
        expected_revision = hosted_rooms._non_negative(expected_revision, "expected_revision")
        with self._policy_lock:
            room = self._room(room_id)
            gateway_id, epoch = _authority(room)
            if gateway_id != hosted_rooms.local_authority_gateway_id():
                raise AuthorityConflictError("This Group Chat is managed by another gateway.")
            previous_edit = self.store.hosted_rooms.event_by_id(
                placement=self.placement, room_id=room_id, event_id=event_id)
            recorded_members = (previous_edit["payload"]["members"]
                                if previous_edit is not None and previous_edit["kind"] == "room.members_changed" else [])
            known_local_profiles = {member["profile"] for member in (*room["members"], *recorded_members)
                                    if (member.get("target") or {}).get("kind") != "peer"}
            # The authenticated caller's roster applies to new seats. Existing seats can be kept
            # when their profile is offline. An exact replay can also name a since-retired Bot.
            eligible = set(self.local_profiles() if eligible_profiles is None else eligible_profiles)
            normalized = discussion.validate_roster(members, local_profiles=eligible | known_local_profiles)
            roster = [{"member_id": m.member_id, "profile": m.profile, "handle": m.handle, "target": dict(m.target or {}),
                       **({"display_name": m.display_name} if m.display_name else {})} for m in normalized]
            ready = False
            if previous_edit is None:
                old_ids = {member["member_id"] for member in room["members"]}
                additions = [seat for m, seat in zip(normalized, roster)
                             if (m.target or {}).get("kind") == "local" and m.member_id not in old_ids]
                refuse_unseatable(additions, refused_profiles or {})
                if any(member["profile"] not in eligible for member in additions):
                    raise discussion.DiscussionValidationError("A new Bot must be eligible on this gateway.")
                ready = not self._policy_snapshot(room).events and self._room_outcomes_published(room_id)
            return self.store.hosted_rooms.replace_members(
                placement=self.placement, room_id=room_id, event_id=event_id, members=roster,
                expected_revision=expected_revision, expected_latest_seq=int(room["latest_seq"]),
                authority_gateway_id=gateway_id, authority_epoch=epoch, ready=ready)

    def _room_outcomes_published(self, room_id: str) -> bool:
        # A terminal task's reply may still be waiting to publish. Treat that interval as busy.
        tasks = driver.list_tasks(self.store, placement=self.placement, room_id=room_id)
        return all(task["status"] in {"settled", "failed", "cancelled"} and self.policy_checkpoint.publication_exists(
            room_id=room_id, task_id=task["identity"].task_id, status=task["status"],
            execution_generation=task["execution_generation"]) for task in tasks)

    def send(self, *, room_id: str, event_id: str, payload: Any) -> dict[str, Any]:
        from gateway.session_hosted_attachments import append_user_event
        try:
            normalized = discussion.validate_user_payload(payload)
            gateway_id, epoch = self._owned_authority(room_id)
            event = append_user_event(
                self, room_id=room_id, event_id=event_id, payload=normalized,
                gateway_id=gateway_id, epoch=epoch)
        except hosted_rooms.EventConflictError:
            raise  # this event id is already in the room
        except ValueError as exc:
            # Refused before the user event committed: nothing of this request is in the room.
            # Both groups.send dispatchers say so (``admitted: false``), so a client may hand the
            # words back; any later failure leaves the message posted and stays unmarked.
            exc.admitted = False
            raise
        # The committed event is the Send's result: a failure from here on is the room driver's,
        # which runs the same preparation on its next passes and, if it keeps failing, says so in
        # the room once. Raising would tell the client a message it can already see in the room was
        # not sent (#143239). A new message starts a fresh attempt streak for a stalled room.
        self._prepare_stalls.clear(room_id)
        try:
            binding = next((b for b in self.bindings() if b.room_id == room_id), None)
            if binding is not None:
                self._prepare_tracked(binding)
        except Exception:
            logger.warning("hosted room %s: preparing the room after a stored Send failed; "
                           "the room driver retries it", room_id, exc_info=True)
        self.runtime.wakeup()
        return event

    def _room_approval_stop_lock(self, room_id: str):
        if self._approval_stop_lock is not None:
            return self._approval_stop_lock
        with self._policy_lock:
            lock = self._approval_stop_locks.get(room_id)
            if lock is None:
                lock = self._approval_stop_locks[room_id] = threading.RLock()
            return lock

    def stop_room(
        self, room_id: str, *, cancel_id: str, require_acknowledged: bool = False) -> int:
        """Stop the room's work; the count leaves out a deferred turn on another gateway that its
        gateway has not confirmed stopped (``_stop_deferred_peer``): it stays deferred."""
        # Every accepted spelling of a room shares its lock and its cached approvals.
        room_id = hosted_rooms._room_id(room_id)
        with self._room_approval_stop_lock(room_id):
            return self._stop_room(room_id, cancel_id=cancel_id, require_acknowledged=require_acknowledged)

    def _stop_room(self, room_id: str, *, cancel_id: str, require_acknowledged: bool) -> int:
        gateway_id, epoch = self._owned_authority(room_id)
        fence = hosted_rooms.request_room_stop(
            self.store, placement=self.placement, room_id=room_id, cancel_id=cancel_id, expected_gateway_id=gateway_id,
            expected_epoch=epoch)
        pending, unconfirmed = 0, []
        with self._policy_lock:
            tasks = {
                (task["identity"].room_id, task["identity"].task_id): task
                for task in self._list_tasks(room_id, _STOPPABLE_STATUSES)
                # A replay retains its original fence; work admitted afterward belongs to the
                # next message. Disband must drain all work before deleting the room.
                if require_acknowledged or int(task["payload"]["source_event_seq"]) < int(fence["seq"])}
            # A stopped attempt's approval is spent: a concurrent Allow waiting on the lock finds nothing.
            stopped = {(task["identity"].task_id, task.get("execution_generation")) for task in tasks.values()}
            with self._state_lock:
                for key in [key for key, action in self._pending_actions.items() if key[0] == room_id
                            and (action.get("task_id"), action.get("execution_generation")) in stopped]:
                    self._pending_actions.pop(key, None)
        # Stopping a member on another gateway waits on the network: never under the policy lock.
        # The snapshot only picks the tasks: the worker can defer a stopping turn at any point, so
        # cancel decides on its own read (``confirm_deferred_stop``), the count on the state it left.
        for task in tasks.values():
            own_cancel_id = (
                task.get("status") == "stopping" and str(task.get("cancel_id") or ""))
            result = self.runtime.cancel(task["identity"], cancel_id=own_cancel_id or cancel_id)
            if result["status"] == "stopping":
                pending += 1
            elif result["status"] == "deferred":
                unconfirmed.append(result)
        # Disband waits for every member's Stop, a member on another gateway included: a deferred
        # turn its gateway has not confirmed stopped holds it until confirmed or Discarded.
        if require_acknowledged and (pending or unconfirmed):
            raise self._stop_pending_refusal(room_id, unconfirmed) or RoomStopPendingError(
                f"{task_member_id(unconfirmed[0])}'s turn is still stopping; press Stop again, "
                "then delete." if unconfirmed else
                "Group chat work is still stopping; retry deletion after Stop completes.")
        self.runtime.wakeup()
        return len(tasks) - len(unconfirmed)

    def _stop_pending_refusal(
            self, room_id: str, deferred: list[dict[str, Any]]) -> RoomStopPendingError | None:
        """A more specific refusal for Disband held by *deferred* turns (None: the generic one)."""
        return None

    def peer_admission_receipt(self, room_id: str, task: Mapping[str, Any]) -> dict[str, Any] | None:
        """The durable run handle this home holds for a peer attempt, or None when its admission
        was never confirmed (the member's gateway may or may not have the run)."""
        route = self.peer_routes.get((room_id, _member_of(task)))
        if route is None:
            return None
        room = self._room(room_id)
        return hosted_rooms.remote_run_receipt(self.store, placement=self.placement, record={
            "room_id": room_id, "home_install_id": route.home_install_id,
            "authority_gateway_id": str(room["authority_gateway_id"]),
            "authority_epoch": int(room["authority_epoch"]), "member_id": route.member_id,
            "target_install_id": route.target_install_id, "target_profile": route.target_profile,
            "task_id": task["identity"].task_id, "execution_generation": int(task["execution_generation"])})

    def _stop_deferred_peer(self, room_id: str, task: Mapping[str, Any]) -> bool:
        """Whether a deferred task may be cancelled here: for a member on this gateway, once the
        process serving it confirms (``deferred_stop_confirmed``). For a member on another
        gateway, only once that gateway answers that the exact run this home holds a receipt for
        has ended. Without a receipt nothing is sent: the admission is uncertain, and replaying it
        to find the run could start it. Deferral freed the room, so it is not held."""
        member = _member_of(task)
        if not self._member_is_peer(room_id, member):
            return self.runtime.deferred_stop_confirmed(room_id, task)
        route, client = self.peer_routes.get((room_id, member)), self.peer_clients.get((room_id, member))
        stop, bind_scope = _hook(client, "stop_receipt"), _hook(client, "bind_room_scope")
        if route is None or stop is None:
            return False
        room = self._room(room_id)
        try:
            if bind_scope is not None:
                bind_scope(
                    room_id=room_id, home_install_id=route.home_install_id,
                    authority_gateway_id=str(room["authority_gateway_id"]),
                    authority_epoch=int(room["authority_epoch"]), member_id=route.member_id,
                    target_install_id=route.target_install_id, target_profile=route.target_profile)
            result = stop(task_id=task["identity"].task_id,
                          execution_generation=int(task["execution_generation"]), grant=route.grant)
        except PeerRunsHTTPError as exc:
            if exc.error_code == "run_not_found" and self._close_missing_peer_run(room_id, task, client):
                return True
            self.runtime._record_error(f"stop of deferred task {task['identity'].task_id} is unconfirmed: {exc}")
            return False
        return result is not None and str(result.get("status") or "") in _PEER_RUN_ENDED

    def _close_missing_peer_run(self, room_id: str, task: Mapping[str, Any], client: Any) -> bool:
        """The member gateway holds no run under this home's receipt: its admission was refused
        after Discard found the reservation. Drop that receipt and ask by key again, which closes
        the key when nothing ran under it (``close_peer_admission``), never replaying the turn."""
        receipt, forget = self.peer_admission_receipt(room_id, task), _hook(client, "forget_receipt")
        if receipt is None or forget is None:
            return False
        forget(task_id=task["identity"].task_id, execution_generation=int(task["execution_generation"]),
               run_id=str(receipt["run_id"]))
        try:
            return self.close_peer_admission(HostedRoomBinding(room_id, *self._owned_authority(room_id)), task)
        except (PeerRunsHTTPError, RuntimeError) as exc:
            self.runtime._record_error(f"close of deferred task {task['identity'].task_id} is unconfirmed: {exc}")
            return False

    def retry_room_task(
        self, room_id: str, *, task_id: str, member_id: str | None = None,
        execution_generation: int | None = None) -> dict[str, Any]:
        """Retry one uncertain or deferred task only after explicit user action."""
        if task_id.startswith(prepare_stall.RETRY_TASK_PREFIX):
            return self._retry_preparation(room_id, task_id)
        candidates = self._list_tasks(room_id, _RETRYABLE_STATUSES)
        task = next((c for c in candidates if c["identity"].task_id == task_id
                     and member_id in (None, task_member_id(c))
                     and execution_generation in (None, c["execution_generation"])), None)
        if task is None:
            raise InvalidTaskTransitionError("no retryable room task matches task_id")
        return self.runtime.retry_indeterminate(
            task["identity"], execution_generation=task["execution_generation"])

    def _retry_preparation(self, room_id: str, task_id: str) -> dict[str, Any]:
        """The stalled room's Retry: prepare once now; a failure stays stalled and is the RPC's error."""
        binding = next((b for b in self.bindings() if b.room_id == room_id), None)
        if (binding is None or task_id != f"{prepare_stall.RETRY_TASK_PREFIX}{room_id}"
                or not self._prepare_stalls.stalled(room_id)):
            raise InvalidTaskTransitionError("no retryable room task matches task_id")
        try:
            self._prepare_tracked(binding, retry_stalled=True)
        except Exception as exc:
            self._prepare_stalls.stall(room_id, exc)
            raise
        self.runtime.wakeup()
        return {"identity": HostedTaskIdentity(room_id=room_id, task_id=task_id, thread_id=task_id, turn_id=task_id),
                "status": "prepared", "execution_generation": 1, "cancel_generation": 0}

    def approve_room_task(
        self, room_id: str, *, member_id: str, task_id: str, execution_generation: int,
        choice: str, request_id: str | None = None) -> Mapping[str, Any]:
        """Resolve one exact local or peer approval and wake room observation."""
        room_id = hosted_rooms._room_id(room_id)
        key = (room_id, member_id)
        route, client = self.peer_routes.get(key), self.peer_clients.get(key)
        requested_approval_id = str(request_id or "")

        def matches(pending: Mapping[str, Any] | None) -> bool:
            return pending is not None and (
                str(pending.get("request_id") or ""), pending.get("task_id"),
                int(pending.get("execution_generation") or 0),
            ) == (requested_approval_id, task_id, execution_generation)
        # The live check and the dispatch hold the Stop lock, so a Stop either lands first (and this
        # Allow is refused) or after the member already has its answer.
        with self._room_approval_stop_lock(room_id):
            live = _approvable_attempts(driver.list_tasks(self.store, placement=self.placement, room_id=room_id))
            with self._policy_lock, self._state_lock:
                action = self._pending_actions.get(key)
                if not requested_approval_id or not matches(action):
                    raise RuntimeError("room approval is no longer pending")
                if (member_id, task_id, execution_generation) not in live:
                    self._pending_actions.pop(key, None)
                    raise RuntimeError("room approval is no longer pending")
            if choice not in {"once", "deny"}:
                raise RuntimeError("room approval choice must be once or deny")
            result = self._dispatch_approval(
                route, client, action, task_id=task_id, execution_generation=execution_generation,
                request_id=requested_approval_id, choice=choice)
            with self._policy_lock, self._state_lock:
                if matches(self._pending_actions.get(key)):
                    self._pending_actions.pop(key, None)
        self.runtime.wakeup()
        return result

    def _dispatch_approval(
        self, route, client, action: Mapping[str, Any], *, task_id: str, execution_generation: int,
        request_id: str, choice: str) -> Mapping[str, Any]:
        approve = _hook(client, "approve_receipt")
        if route is not None and approve is not None:
            result = approve(
                task_id=task_id, execution_generation=execution_generation,
                request_id=request_id, choice=choice, grant=route.grant)
        else:
            session_id = str(action.get("session_id") or "")
            if not session_id:
                raise RuntimeError("local room approval identity is unavailable")
            result = self.rpc.approve(
                session_id=session_id, request_id=request_id, choice=choice)
        if result is None:
            raise RuntimeError("room approval target is unavailable")
        return result

    def _attempt_actions(self, room_id: str, tasks_shown: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The per-attempt actions ``status`` offers for the rows it already read, after the stall and approval
        cards: Retry each retryable one."""
        return [attempt_action("retry", task) for task in tasks_shown if task["status"] in _RETRYABLE_STATUSES]

    def _child_scope(self, room):
        members = tuple((m["member_id"], m["profile"], id(self.peer_routes.get((room["room_id"], m["member_id"]))))
                        for m in room["members"])
        return (*_authority(room), room["revision"], members)

    def child_activity(self, room):
        return self._children.read(room["room_id"], self._child_scope(room))

    def _child_attempts(self, room_id, scope):
        room = self._room(room_id)
        if (self._child_scope(room) != scope or room.get("disbanded_at") is not None or
                room["authority_gateway_id"] != hosted_rooms.local_authority_gateway_id()):
            return {}
        attempts = {}
        for member, profile, _ in scope[3]:
            for task in self.store.hosted_room_driver.delegation_activity_attempts(
                    placement=self.placement, room_id=room_id, member_id=member):
                identity = task["identity"]
                if identity.room_id == room_id and task["payload"].get("target_profile") == profile:
                    attempts[(member, identity.task_id, task["execution_generation"], identity.thread_id)] = task
        return attempts

    def _observe_children(self, room_id, scope, task):
        binding = HostedRoomBinding(room_id, scope[0], scope[1])
        transport = self._resolve_member_transport(binding, task, observe_only=True)
        observe = getattr(transport, "room_observe", None)
        if callable(observe):
            identity = task["identity"]
            try:
                obs = observe(task_id=identity.task_id, execution_generation=task["execution_generation"],
                              thread_id=identity.thread_id, turn_id=identity.turn_id)
            except PeerRunsHTTPError as exc:
                if exc.status_code in (403, 404):
                    return None
                raise
            return obs.get("children") if isinstance(obs, Mapping) else None
        return None

    def live_status_sig(self) -> dict[str, tuple]:
        """Per room, the parts of ``status(room_id)`` that only this service holds (no store write follows
        them): pending approvals, peer route states, a preparation's stall and last error, a blocked room;
        key ``""`` is whether the worker runs. Member progress is process-wide (``live_progress``), signed
        once by the watcher. Memory only."""
        runtime = self.runtime.status()
        rooms: dict[str, list] = {}
        # _state_lock is the leaf lock status() reads these maps under; never _policy_lock, which
        # prepare_room/stop_room hold across store writes and peer calls (this runs on the watcher thread).
        with self._state_lock:
            actions = list(self._pending_actions.items())
        for (room_id, member_id), action in actions:
            rooms.setdefault(room_id, []).append(("action", member_id, repr(sorted(action.items()))))
        for route in self._route_statuses():
            rooms.setdefault(route["room_id"], []).append(("route", route["member_id"], route["status"], route.get("reason", "")))
        for room_id in runtime["blocked_rooms"]:
            rooms.setdefault(room_id, []).append(("blocked",))
        for room_id, (stalled, error) in self._prepare_stalls.states().items():
            rooms.setdefault(room_id, []).append(("prepare", stalled, error or ""))
        for room_id, version in self._children.signatures().items():
            rooms.setdefault(room_id, []).append(("children", version))
        running = bool(runtime["running"]) and not runtime["stopping"]
        return {room_id: tuple(sorted(rows)) for room_id, rows in rooms.items()} | {"": (running,)}

    def status(self, room_id: str | None = None) -> dict[str, Any]:
        routes = self._route_statuses(room_id)
        runtime = {**self.runtime.status(), "peer_routes": routes}
        if self._link_load_error:
            runtime["link_load_error"] = self._link_load_error
        if room_id is None:
            return runtime
        # Retained terminal tasks (up to thousands) are only counted; only the rows shown here are decoded.
        counts, tasks = driver.room_task_summary(
            self.store, placement=self.placement, room_id=room_id, statuses=driver.SHOWN_TASK_STATUSES)
        for route in routes:
            if route["status"] == "offline":
                route["queued"] = self.outages.waiting(room_id, route["member_id"], tasks)
        pending_actions = []
        if self._prepare_stalls.stalled(room_id):
            pending_actions.append(prepare_stall.retry_action(room_id, self._room(room_id)))
        # Stop can end the attempt without another info poll clearing its cached approval.
        # A late poll from an older generation must not offer that approval on the next attempt.
        approvable = _approvable_attempts(tasks)
        with self._state_lock:
            pending_actions.extend(
                dict(action) for (action_room_id, member_id), action in self._pending_actions.items()
                if action_room_id == room_id
                and (member_id, action.get("task_id"), action.get("execution_generation")) in approvable)
        pending_actions.extend(self._attempt_actions(room_id, tasks))
        # Who is answering right now, since when, and (when this process runs the turn) in which tool.
        member_activity = []
        for task in tasks:
            # Recovery keeps its durable uncertainty until a receipt arrives, even while the
            # peer confirms the same attempt is running. Project that observation as live work.
            recovered_active = (task["status"] == "indeterminate"
                and self._member_is_peer(room_id, task_member_id(task))
                and task_is_active(room_id, task["identity"].task_id, int(task["execution_generation"]),
                                   owner=self.progress_owner))
            if task["status"] in _LIVE_STATUSES or recovered_active:
                member_activity.append(_member_activity(
                    {**task, "status": "running"} if recovered_active else task, self.progress_owner))
        return {
            "running": runtime["running"], "working": bool(member_activity),
            "blocked": room_id in runtime["blocked_rooms"]
            or bool(counts.get("indeterminate") or counts.get("stopping")),
            "counts": dict(counts), "pending_actions": pending_actions,
            "member_activity": member_activity,
            "last_error": self._prepare_stalls.last_error(room_id),
            "max_rounds": self.discussion_limits.max_rounds,
            "max_continues": router.MAX_DISCUSSION_CONTINUES,
            "routing_modes": list(ROUTING_MODES),
            "peer_routes": routes}


class _RouteStatusPeerClient:
    """Classify scoped-auth failures without exposing route credentials. Once its route is dropped
    (Disband), a transport still holding it sends nothing more under it."""

    def __init__(
        self, client, *, on_ready, on_reauthorization, on_unavailable, on_refreshed,
        live: Callable[[], bool] = lambda: True) -> None:
        self._client, self._live, self._on_ready, self._on_refreshed = client, live, on_ready, on_refreshed
        self._on_reauthorization, self._on_unavailable = on_reauthorization, on_unavailable

    def _refresh_grant(self, kwargs: dict) -> dict:
        """Rotate an expiring grant before dispatch; return the kwargs to send. Refresh
        failures escalate to reauthorization only when the peer says so or the grant is
        past its hard expiry; otherwise the original grant is tried as-is. A refreshed
        catalog whose digests drift from the dispatch is a policy change: refused."""
        grant = kwargs["grant"]
        if not room_grant_needs_dispatch_refresh(grant):
            return kwargs
        checked = HostedMemberDispatch.from_mapping(kwargs["dispatch"])
        refresh = _hook(self._client, "refresh_grant")
        if refresh is None:
            return kwargs
        try:
            refreshed = refresh(
                grant=grant, capability_digest=checked.capability_digest,
                execution_policy_digest=checked.execution_policy_digest)
        except Exception as exc:
            if getattr(exc, "needs_reauthorization", False) or (
                room_grant_needs_dispatch_refresh(grant, leeway_seconds=0)):
                self._on_reauthorization()
                raise
            return kwargs
        replacement = str(refreshed.get("grant") or "")
        if not replacement:
            raise RuntimeError("peer returned no refreshed room grant")
        refreshed_catalog = None
        if refreshed.get("catalog") is not None:
            refreshed_catalog = GatewayRoomCatalog.from_mapping(refreshed.get("catalog"))
            drift = digest_reauthorization_error(
                refreshed_catalog, capability_digest=checked.capability_digest,
                execution_policy_digest=checked.execution_policy_digest)
            if drift is not None:
                self._on_reauthorization()
                raise drift
        self._on_refreshed(replacement, refreshed_catalog, previous=grant)
        return {**kwargs, "grant": replacement}

    def __getattr__(self, name):
        value = getattr(self._client, name)
        if not callable(value):
            return value

        def tracked(*args, **kwargs):
            if not self._live():
                raise PeerRunsHTTPError("peer room route was dropped", not_admitted=True)
            if name in {"dispatch", "recover_dispatch"} and "grant" in kwargs:
                kwargs = self._refresh_grant(kwargs)
            try:
                result = value(*args, **kwargs)
            except Exception as exc:
                if getattr(exc, "needs_reauthorization", False):
                    self._on_reauthorization()
                elif getattr(exc, "not_admitted", False):
                    self._on_unavailable()
                raise
            if name != "prepare":
                self._on_ready()
            return result
        return tracked
