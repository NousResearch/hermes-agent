"""Peer routes over saved machines: the home seats a remote member, and seats it again, by itself.

The home is signed in to the member's machine as its operator, so it can ask that machine for a new room
grant (``groups.peer.invite``) whenever the old one ran out or the bot's tools changed, and resend the same
task and generation.

What may be healed, and what a person decided. The member's gateway answers the STORED grant on its scoped
capabilities route:

- 200: the room's access still stands. The grant's dispatch life ran out, or the bot's tools or policy
  changed (that route reports the new catalog). The home seats the member again.
- 403 ``room_reauthorization_required``: that gateway holds a revocation, or a newer reservation, for this
  exact room scope: someone ran ``groups.peer.revoke`` there. The home stops at needs_attention.
- 401 ``invalid_room_grant``: the grant is past its 30-day horizon, or that gateway cannot read it any more.
  A revocation is only remembered until that same horizon, so nothing proves there was none: it stops too.

The question is asked again after the new grant is minted. A revocation covers every grant issued before it,
so one that landed in between still refuses the old grant, and the new one is revoked at once. A machine
removed from this home's saved list cannot be resolved, so no invitation can be asked of it. Only a person's
``groups.peer.seat`` skips the question.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from gateway.hosted_room_peer import (
    GatewayRoomCatalog, HostedRoomPeerError, MAX_DISPATCH_GRANT_TTL_SECONDS, MAX_STATUS_GRANT_TTL_SECONDS,
    PROTOCOL_VERSION, room_grant_hard_expiry, room_grant_needs_dispatch_refresh, saved_machine_url)
from persistence.core.errors import AuthorityRefusal
from persistence.gateway.hosted_rooms import HostedRoomError
from tui_gateway import hosted_room_machine_link as machine_link
from tui_gateway.hosted_room_peer_http import PeerRunsHTTPClient, PeerRunsHTTPError
from tui_gateway.hosted_room_peer_transport import PeerMemberRoute

logger = logging.getLogger(__name__)

FEATURE = "saved_machine_link"
_ADMITS = frozenset({"dispatch", "recover_dispatch"})
#: A member that answered keeps the next automatic re-seat waiting this long, doubling, until a turn is
#: admitted: a machine whose policy never settles is asked rarely, not on every retry.
_RESEAT_RETRY_SECONDS, _RESEAT_RETRY_MAX_SECONDS = 30.0, 3600.0
#: Idle routes are renewed this long before their dispatch life or their horizon ends.
_RENEW_DISPATCH_SECONDS, _RENEW_HORIZON_SECONDS = 6 * 3600.0, 7 * 86400.0
_KEEP_INTERVAL_SECONDS, _RECHECK_MAX_SECONDS = 15.0, 600.0
_SEAT_REACH_SECONDS = 90.0
MAX_REACHABLE = 32

Key = tuple[str, str]


class LinkRefused(RuntimeError):
    """The member was not seated. ``answered``: its gateway was reached and said no."""

    def __init__(self, reason: str, *, answered: bool = True):
        super().__init__(f"the member could not be seated: {reason}")
        self.reason, self.answered = reason, answered


def _call(connection_id: str, method: str, params: dict[str, Any], **options: Any) -> dict[str, Any]:
    try:
        return machine_link.rpc(connection_id, method, params, **options)
    except machine_link.MachineUnreachable as exc:
        raise LinkRefused(exc.reason, answered=False) from exc
    except machine_link.MachineRefused as exc:
        raise LinkRefused(exc.reason) from exc


def live_catalog(connection_id: str, profile: str, **options: Any) -> GatewayRoomCatalog:
    """What the machine's gateway lends as *profile* right now; :class:`LinkRefused` when it cannot."""
    capabilities = _call(connection_id, "groups.capabilities", {"profile": profile}, **options)
    if FEATURE not in (capabilities.get("features") or ()):
        raise LinkRefused("member_update_required")
    link = capabilities.get("room_link") or {}
    if not link.get("enabled"):
        raise LinkRefused(str(link.get("reason") or "room_link_unavailable"))
    try:
        catalog = GatewayRoomCatalog.from_mapping(link["catalog"])
    except (HostedRoomPeerError, KeyError, TypeError) as exc:
        raise LinkRefused("peer_target_mismatch") from exc
    if catalog.execution_policy.target_profile != profile:
        raise LinkRefused("peer_target_mismatch")
    if not catalog.text or catalog.attachments or PROTOCOL_VERSION not in catalog.protocol_versions:
        raise LinkRefused("peer_target_unsupported")
    return catalog


def reachable(params: Mapping[str, Any]) -> dict[str, Any]:
    """``groups.peer.reachable``: which saved machines this home can seat a member from, now."""
    ids, profiles = params.get("connection_ids"), params.get("profiles") or {}
    if (not isinstance(ids, list) or not 0 < len(ids) <= MAX_REACHABLE
            or not all(isinstance(i, str) and i for i in ids) or not isinstance(profiles, dict)
            or not all(isinstance(names, list) and len(names) <= MAX_REACHABLE
                       and all(isinstance(name, str) and name for name in names) for names in profiles.values())):
        raise AuthorityRefusal("invalid_params")

    def probe(connection_id: str) -> dict[str, Any]:
        row: dict[str, Any] = {"ready": False, "reason": None, "installation_id": None, "catalogs": {}}
        for profile in profiles.get(connection_id) or ["default"]:
            try:
                catalog = live_catalog(connection_id, profile)
            except LinkRefused as exc:
                row["reason"] = row["reason"] or exc.reason
                if not exc.answered:
                    break
                continue
            row["installation_id"] = catalog.installation_id
            row["catalogs"][profile] = catalog.as_mapping()
        row["ready"] = row["reason"] is None
        return row
    unique = list(dict.fromkeys(ids))
    with ThreadPoolExecutor(max_workers=min(8, len(unique)), thread_name_prefix="room-reachable") as pool:
        return dict(zip(unique, pool.map(_in_context(probe), unique)))


def _in_context(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
    from contextvars import copy_context
    context = copy_context()
    return lambda value: context.copy().run(fn, value)


class SavedRouteClient:
    """A room turn's view of one saved-machine member: every grant-bearing call uses the route's live
    grant, and a refused one is healed once (:meth:`SavedRoutes.call`)."""

    def __init__(self, routes: SavedRoutes, key: Key, client: Any):
        self._routes, self._key, self._client = routes, key, client

    def __getattr__(self, name: str):
        value = getattr(self._client, name)
        if not callable(value):
            return value

        def call(*args: Any, **kwargs: Any):
            if "grant" not in kwargs or name == "prepare":  # sends nothing
                return value(*args, **kwargs)
            return self._routes.call(self._key, name, self._client, kwargs)
        return call


class SavedRoutes:
    """One room service's saved-machine routes: seating, self-heal and idle renewal. Network calls run
    under a per-route lock only, never ``peer_route_lock`` or ``_policy_lock``."""

    def __init__(self, service: Any):
        self.service = service
        self._guard = threading.Lock()
        self._route_locks: dict[Key, threading.Lock] = {}
        self._reseats: dict[Key, tuple[int, float]] = {}  # answered attempts since an admission, next allowed
        self._checks: dict[Key, tuple[float, float]] = {}  # idle recheck: delay, next at
        self._next_keep, self._keeping = 0.0, False

    # -- turns ---------------------------------------------------------------------------------

    def owns(self, key: Key) -> bool:
        return bool(getattr(self.service.peer_clients.get(key), "connection_id", ""))

    def warm(self, key: Key) -> None:
        """Reach the machine before the turn takes its profile's lock, so a machine that hangs while
        connecting does not hold that profile's turns in other rooms. A failure is left to the submit,
        which queues the turn."""
        connection_id = self.service.peer_clients[key].connection_id
        if self.service.route_status(key) != "ready":
            self.service._set_route_status(*key, "connecting")
        with contextlib.suppress(machine_link.MachineUnreachable):
            machine_link.resolve(connection_id)

    def call(self, key: Key, name: str, client: Any, kwargs: dict[str, Any]) -> Any:
        """Send one grant-bearing call; a refusal a new grant can clear re-seats the member once and
        resends. A resend after an uncertain first try stays uncertain."""
        route = self._route(key)
        reseated = uncertain = False
        if name in _ADMITS and room_grant_needs_dispatch_refresh(route.grant):
            reseated = True
            try:
                route = self.reseat(key, route.grant)
            except LinkRefused as exc:
                self._note(key, exc.reason)
                if room_grant_needs_dispatch_refresh(route.grant, leeway_seconds=0):
                    raise PeerRunsHTTPError(str(exc), retryable=True, not_admitted=True,
                                            link_reason=exc.reason) from exc
        while True:
            try:
                result = getattr(client, name)(**self._current(route, kwargs))
                break
            except PeerRunsHTTPError as exc:
                if uncertain:
                    exc.ambiguous, exc.not_admitted = True, False
                if name in _ADMITS and exc.error_code == "idempotency_key_conflict":
                    result = self._adopt(client, self._current(route, kwargs), exc)
                    break
                if reseated or not exc.needs_reauthorization:
                    self._note_error(key, exc)
                    raise
                reseated, uncertain = True, exc.ambiguous
                try:
                    route = self.reseat(key, route.grant)
                    client.forget_refusals()
                except LinkRefused as why:
                    self._note(key, why.reason)
                    raise exc from why
        if name in _ADMITS:
            self._reseats.pop(key, None)
        if name != "recover_dispatch":  # a saved receipt answers that one without reaching the machine
            self._note(key, "")
        return result

    def _route(self, key: Key) -> PeerMemberRoute:
        route = self.service.peer_routes.get(key)
        if route is None:
            raise PeerRunsHTTPError("peer room route was dropped", not_admitted=True)
        return route

    @staticmethod
    def _current(route: PeerMemberRoute, kwargs: Mapping[str, Any]) -> dict[str, Any]:
        """The call under the live route: its grant, and the digests the member now checks."""
        current = {**kwargs, "grant": route.grant}
        if "dispatch" in kwargs:
            current["dispatch"] = {**kwargs["dispatch"], "capability_digest": route.capability_digest,
                                   "execution_policy_digest": route.execution_policy_digest}
        return current

    @staticmethod
    def _adopt(client: Any, call: Mapping[str, Any], conflict: PeerRunsHTTPError) -> Any:
        """The turn's key already has a run: it was admitted under the digests pinned before the re-seat,
        and only its reply was lost. Ask the member for that run instead of sending the turn again."""
        found = client.close_admission(dispatch=call["dispatch"], grant=call["grant"])
        if found.get("closed") is True:
            raise conflict
        return found

    def _note_error(self, key: Key, exc: PeerRunsHTTPError) -> None:
        if exc.link_reason:
            self._note(key, exc.link_reason)
        elif exc.needs_reauthorization:
            self._note(key, "access_unverified")

    def _note(self, key: Key, reason: str) -> None:
        if reason == "reseat_backoff":  # the refusal that started the wait already says why
            return
        status = "ready" if not reason else (
            "needs_attention" if reason in machine_link.ATTENTION_REASONS else "offline")
        self.service._set_route_status(*key, status, reason)

    # -- seating -------------------------------------------------------------------------------

    @contextlib.contextmanager
    def _seating(self, key: Key):
        with self._guard:
            lock = self._route_locks.setdefault(key, threading.Lock())
        with lock:
            yield

    def seat(self, *, room_id: str, member_id: str, connection_id: str) -> dict[str, Any]:
        """``groups.peer.seat``: a person seats (or re-seats) the member from this saved machine."""
        from gateway.hosted_rooms import room_state
        key, service = (room_id, member_id), self.service
        with service.peer_route_lock:
            authority = service.route_authority(room_id)
        room = room_state(service.store, placement=service.placement, room_id=room_id)
        target = next((m for m in room["members"] if m["member_id"] == member_id), {}).get("target") or {}
        if target.get("kind") != "peer":
            raise AuthorityRefusal("peer_target_mismatch")
        try:
            with self._seating(key):
                client = PeerRunsHTTPClient(base_url=saved_machine_url(connection_id, target["profile"]), api_key="",
                                            receipt_store=service.store, receipt_placement=service.placement)
                route = self._invite(key, client, authority, target["installation_id"], target["profile"],
                                     timeout=_SEAT_REACH_SECONDS, reach_timeout=_SEAT_REACH_SECONDS)
        except LinkRefused as exc:
            raise AuthorityRefusal(exc.reason) from exc
        except HostedRoomPeerError as exc:
            raise AuthorityRefusal("invalid_params") from exc
        self._reseats.pop(key, None)
        self._note(key, "")
        return {"registered": True, "mode": "relay", "transport_security": "saved_machine",
                "target_install_id": route.target_install_id, "target_profile": route.target_profile}

    def reseat(self, key: Key, refused_grant: str) -> PeerMemberRoute:
        """A new grant for the route holding *refused_grant*; another caller's newer one when it has been
        replaced meanwhile. :class:`LinkRefused` when only a person may, or it is too soon to ask again."""
        service = self.service
        with self._seating(key):
            route = self._route(key)
            if route.grant != refused_grant:
                return route
            attempts, allowed_at = self._reseats.get(key, (0, 0.0))
            if time.monotonic() < allowed_at:
                raise LinkRefused("reseat_backoff")
            client, answered = service.peer_clients[key], True
            try:
                with service.peer_route_lock:
                    authority = service.route_authority(key[0])
                self._require_standing(client, route)
                return self._invite(key, client, authority, route.target_install_id, route.target_profile,
                                    previous=route)
            except LinkRefused as exc:
                answered = exc.answered
                raise
            except (AuthorityRefusal, HostedRoomError, HostedRoomPeerError) as exc:
                raise LinkRefused(getattr(exc, "reason", "peer_target_mismatch")) from exc
            finally:
                if answered:
                    delay = min(_RESEAT_RETRY_MAX_SECONDS, _RESEAT_RETRY_SECONDS * 2 ** min(attempts, 10))
                    self._reseats[key] = (attempts + 1, time.monotonic() + delay)

    def _require_standing(self, client: Any, route: PeerMemberRoute) -> dict[str, Any]:
        """The member's answer to the stored grant, or why the home may not replace it (module docstring)."""
        try:
            return client.probe(grant=route.grant)
        except PeerRunsHTTPError as exc:
            if exc.link_reason:
                raise LinkRefused(exc.link_reason, answered=False) from exc
            if not exc.needs_reauthorization:
                detail = f"http_probe_status_{exc.status_code}" if exc.status_code else "http_probe_failed"
                raise LinkRefused(f"unreachable:{detail}", answered=False) from exc
            if exc.status_code == 403:
                raise LinkRefused("access_revoked") from exc
            live_catalog(client.connection_id, route.target_profile)  # that gateway's own fault, if it has one
            lapsed = room_grant_hard_expiry(route.grant) <= time.time()
            raise LinkRefused("access_lapsed" if lapsed else "access_unverified") from exc

    def _invite(
        self, key: Key, client: Any, authority: tuple[str, int], installation_id: str, profile: str,
        previous: PeerMemberRoute | None = None, **options: Any) -> PeerMemberRoute:
        """Ask the machine's gateway for a grant, prove it over the link, then store it, publish it and move
        the room's pinned digest in one write."""
        from gateway.session_group_peers import probe_grant, publish_route
        (room_id, member_id), (gateway_id, epoch), service = key, authority, self.service
        if live_catalog(client.connection_id, profile, **options).installation_id != installation_id:
            raise LinkRefused("peer_target_mismatch")  # the saved entry now names another machine
        scope = {"room_id": room_id, "home_install_id": gateway_id, "authority_gateway_id": gateway_id,
                 "authority_epoch": epoch, "member_id": member_id}
        invitation = _call(client.connection_id, "groups.peer.invite", {
            **scope, "profile": profile, "ttl_seconds": MAX_DISPATCH_GRANT_TTL_SECONDS,
            "status_ttl_seconds": MAX_STATUS_GRANT_TTL_SECONDS}, **options)
        grant = str(invitation.get("grant") or "")
        catalog = GatewayRoomCatalog.from_mapping(invitation.get("catalog") or {})
        if not grant or (catalog.installation_id, catalog.execution_policy.target_profile) != (installation_id, profile):
            raise LinkRefused("peer_target_mismatch")
        if previous is not None:
            try:
                self._require_standing(client, previous)
            except LinkRefused as exc:
                if exc.reason == "access_revoked":
                    try:
                        client.revoke_grant(grant=grant)
                    except PeerRunsHTTPError:
                        service.owe_grant_revoke(room_id=room_id, member_id=member_id, target_url=client.base_url, grant=grant)
                raise
        probe_grant(client, grant, catalog, {**scope, "target_profile": profile})
        return publish_route(service, authority, room_id=room_id, member_id=member_id, profile=profile, grant=grant,
                             client=client, catalog=catalog, repin_member=True)

    # -- idle upkeep ---------------------------------------------------------------------------

    def maintain(self) -> None:
        """Called every worker cycle; the work runs on one thread of its own, so a machine that hangs
        never holds the supervisor every room shares."""
        now = time.monotonic()
        with self._guard:
            if self._keeping or now < self._next_keep or not any(map(self.owns, tuple(self.service.peer_routes))):
                return
            self._keeping, self._next_keep = True, now + _KEEP_INTERVAL_SECONDS
        self._spawn(self._keep, "room-link-keeper")

    @staticmethod
    def _spawn(target: Callable[[], None], name: str) -> None:
        from agent.memory_provider import spawn_context_thread
        spawn_context_thread(target, name=name).start()

    def _keep(self) -> None:
        try:
            for key in filter(self.owns, tuple(self.service.peer_routes)):
                try:
                    with machine_link.upkeep():
                        self._keep_route(key)
                except Exception as exc:  # health: allow BLE001 -- recorded; one route's fault must not stop the others' renewal
                    self.service.runtime._record_error(f"saved-machine route {key[0]}:{key[1]}: {exc}")
        finally:
            with self._guard:
                self._keeping = False

    def _keep_route(self, key: Key) -> None:
        """Renew a route before it lapses, and look again at one that was not reachable, so an idle room
        recovers before its next message. Runs as upkeep: never wakes a sleeping Cloud machine."""
        route = self.service.peer_routes.get(key)
        if route is None:
            return
        due = (room_grant_needs_dispatch_refresh(route.grant, leeway_seconds=_RENEW_DISPATCH_SECONDS)
               or room_grant_hard_expiry(route.grant) - time.time() < _RENEW_HORIZON_SECONDS)
        if not due and self.service.route_status(key) == "ready":
            self._checks.pop(key, None)
            return
        delay, next_at = self._checks.get(key, (_KEEP_INTERVAL_SECONDS, 0.0))
        if time.monotonic() < next_at:
            return
        self._checks[key] = (min(_RECHECK_MAX_SECONDS, delay * 2), time.monotonic() + delay)
        try:
            if not due:
                standing = self._require_standing(self.service.peer_clients[key], route)
                due = (standing.get("catalog") or {}).get("catalog_digest") != route.capability_digest
            if due:
                self.reseat(key, route.grant)
                self._reseats.pop(key, None)  # the member seated it: the wait is for one that keeps refusing
        except LinkRefused as exc:
            self._note(key, exc.reason)
        else:
            self._note(key, "")
            self.service.runtime.wakeup()

    def pay_revoke(self, pay: Callable[[], Any]) -> None:
        """An owed revoke for a saved machine, off the supervisor thread."""
        def upkeep() -> None:
            with machine_link.upkeep():
                pay()
        self._spawn(upkeep, "room-link-revoke")
