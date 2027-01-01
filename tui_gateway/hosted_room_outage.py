"""Which member machines are offline, and what the room is told about it.

Before a turn is sent to a member on another gateway, that gateway is asked for its capabilities (a read
under the turn's own grant). No answer proves the turn was never sent, so it can wait and be sent later
without a risk of running twice; a send that gets no answer proves nothing. An outage belongs to the machine:
its rooms share one check and one backoff, so a dead machine holds one worker for a few seconds at most.
"""

from __future__ import annotations

import copy
import hashlib
import logging
import threading
from collections.abc import Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

from gateway import hosted_rooms
from tui_gateway.hosted_room_driver import HostedRoomBinding
from tui_gateway.hosted_room_machine_link import ATTENTION_REASONS
from tui_gateway.hosted_room_peer_http import PeerRunsHTTPError

logger = logging.getLogger(__name__)

PROBE_TIMEOUT_SECONDS = 5.0
RETRY_MIN_SECONDS, RETRY_MAX_SECONDS = 1.0, 10.0
# A restarting gateway is back within this: until then the turn keeps its place in the room.
HOLD_SECONDS = 15.0
OFFLINE_REASON, BACK_REASON = "member_offline", "member_back"
_NOTICE_KIND = "member.unavailable"  # already in the closed event vocabulary: older gateways replay it

_WAITING_STATUSES = frozenset({"queued", "indeterminate", "deferred"})

# A dispatch was refused and could not be healed (saved machine; RoomLink address).
_NEEDS_PERSON = frozenset({"needs_attention", "needs_reauthorization"})

Member = tuple[str, str]  # (room_id, member_id)


@dataclass
class _Outage:
    since: float
    delay: float = 0.0
    next_check_at: float = 0.0
    checking: bool = False
    members: set[Member] = field(default_factory=set)
    told: set[Member] = field(default_factory=set)
    #: Only a person can bring it back (the machine was removed, its access was taken away).
    attention: bool = False


def _answered(exc: Exception) -> bool:
    """The member's gateway answered, if only to refuse. A 5xx can come from a proxy in front of it."""
    status = getattr(exc, "status_code", None)
    return isinstance(status, int) and status < 500


class MemberOutages:
    """Thread-safe. *service* supplies the live routes, clients, clock and store."""

    def __init__(self, service: Any) -> None:
        self._service, self._lock = service, threading.Lock()
        self._outages: dict[tuple[str, str], _Outage] = {}

    def _machine(self, member: Member) -> tuple[tuple[str, str], Any, Any]:
        route, client = self._service.peer_routes.get(member), self._service.peer_clients.get(member)
        machine = str(getattr(route, "target_install_id", "")), str(getattr(client, "base_url", ""))
        return (member if member in self._outages else machine), route, client

    def offline(self, room_id: str, member_id: str) -> bool:
        """Whether the member's machine does not answer now. Asks it, unless a check is running or not due."""
        member = (room_id, member_id)
        machine, route, client = self._machine(member)
        if route is None or not callable(getattr(client, "probe", None)):
            return False
        now = self._service.runtime.clock()
        with self._lock:
            outage = self._outages.get(machine)
            if outage is not None:
                outage.members.add(member)
                if outage.checking or now < outage.next_check_at:
                    return True
                outage.checking = True
        try:
            probe = copy.copy(client)
            with suppress(AttributeError):
                probe.timeout_seconds = min(probe.timeout_seconds, PROBE_TIMEOUT_SECONDS)
            probe.probe(grant=route.grant)
        except Exception as exc:  # health: allow BLE001 -- anything but an answer means the machine was not reached
            reason = str(getattr(exc, "link_reason", "") or "")
            if not reason and getattr(exc, "needs_reauthorization", False) and self._service.route_status(member) in _NEEDS_PERSON:
                if machine != member:
                    self._came_back(machine, but=member)
                self._went_offline(member, member, now, refused=True)  # this seat's own: its machine is fine
                return True
            # A saved machine can answer without its gateway being reached: it wants a sign-in, or an update.
            if reason or not _answered(exc):
                self._went_offline(machine, member, now, reason)
                return True
        self._came_back(machine)
        return False

    def _went_offline(
        self, machine: tuple[str, str], member: Member, now: float, reason: str = "", *, refused: bool = False) -> None:
        attention = refused or reason in ATTENTION_REASONS
        with self._lock:
            outage = self._outages.setdefault(machine, _Outage(since=now))
            outage.members.add(member)
            outage.attention = attention
            outage.delay = min(RETRY_MAX_SECONDS, max(RETRY_MIN_SECONDS, outage.delay * 2))
            outage.next_check_at, outage.checking = self._service.runtime.clock() + outage.delay, False
        if refused:
            return
        if reason:  # a saved machine: its route says why
            self._service._set_route_status(*member, "needs_attention" if attention else "offline", reason)
        else:
            self._service._set_route_status(*member, "unavailable")  # the stored vocabulary; ``overlay`` says offline

    def _came_back(self, machine: tuple[str, str], *, but: Member | None = None) -> None:
        with self._lock:
            outage = self._outages.pop(machine, None)
        if outage is None:
            return
        for member in outage.members - {but}:
            self._service._set_route_status(*member, "ready")
        for member in outage.told - {but}:
            self._tell(member, back=True)

    def held(self, room_id: str, member_id: str) -> bool:
        """Whether the member has been offline long enough that the room goes on without it."""
        since = self.since(room_id, member_id)
        return since is not None and self._service.runtime.clock() - since >= HOLD_SECONDS

    def since(self, room_id: str, member_id: str) -> float | None:
        machine = self._machine((room_id, member_id))[0]
        with self._lock:
            outage = self._outages.get(machine)
            return None if outage is None else outage.since

    def tell(self, room_id: str, member_id: str) -> None:
        """A turn waits for this offline member: say so in the room, once per outage."""
        member = (room_id, member_id)
        with self._lock:
            outage = self._outages.get(self._machine(member)[0])
            if outage is None or outage.attention or member in outage.told:
                return  # "it continues when it is back" would be untrue of one that needs a person
            outage.told.add(member)
        opened = self._open_notice(member)
        if opened is None:
            self._tell(member, back=False)
        else:  # this gateway restarted during the outage: the room already knows
            with self._lock:
                outage.since = min(outage.since, opened)

    def back_after_restart(self, room_id: str, member_id: str) -> None:
        """The machine answers and turns waited for it: close a notice an earlier process left open."""
        if self.since(room_id, member_id) is None and self._open_notice((room_id, member_id)) is not None:
            self._tell((room_id, member_id), back=True)

    def _open_notice(self, member: Member) -> float | None:
        """When the room's last word on this member is that it is offline, the time it was said."""
        opened = None
        for event in self._service._events(member[0]):
            payload = event.get("payload") or {}
            if event["kind"] == _NOTICE_KIND and payload.get("member_id") == member[1]:
                opened = float(event["created_at"]) if payload.get("reason_code") == OFFLINE_REASON else None
        return opened

    def _tell(self, member: Member, *, back: bool) -> None:
        room_id, member_id = member
        try:
            room = self._service._room(room_id)
            seat: Mapping[str, Any] = next((m for m in room["members"] if m["member_id"] == member_id), {})
            name = str(seat.get("display_name") or seat.get("handle") or member_id)
            gateway_id, epoch = str(room["authority_gateway_id"]), int(room["authority_epoch"])
            digest = hashlib.sha256(member_id.encode()).hexdigest()[:16]
            hosted_rooms.append_event(
                self._service.store, placement=self._service.placement, room_id=room_id,
                event_id=f"{'back' if back else 'offline'}:{digest}:{room['latest_seq']}", kind=_NOTICE_KIND,
                actor={"kind": "gateway", "id": gateway_id}, authority_gateway_id=gateway_id, authority_epoch=epoch,
                payload={"member_id": member_id, "reason_code": BACK_REASON if back else OFFLINE_REASON, "error": (
                    f"{name}'s computer is back. Its waiting turns continue." if back
                    else f"{name}'s computer is offline. Its turns wait and continue when it is back.")},
                control_reserve=True)
        except Exception:  # health: allow BLE001 -- the room's status still shows the member offline
            logger.warning("hosted room %s: recording a member outage failed", room_id, exc_info=True)

    def overlay(self, route: dict[str, Any]) -> dict[str, Any]:
        """A peer route's status row, ``offline`` with ``since`` while its machine does not answer."""
        with self._lock:
            outage = self._outages.get(self._machine((route["room_id"], route["member_id"]))[0])
        if outage is None or outage.attention:  # its route already says what a person must do
            return route
        return {**route, "status": "offline", "since": outage.since}

    def waiting(self, room_id: str, member_id: str, tasks: Iterable[Mapping[str, Any]]) -> int:
        """How many of *tasks* wait for this member; a turn the user stopped waits for nothing."""
        fence = self._service.runtime._stopped_through_seq(room_id)
        return sum(task["status"] in _WAITING_STATUSES and int(task["payload"]["source_event_seq"]) > fence
                   and str(task["payload"].get("target_member_id") or task["payload"]["target_profile"]) == member_id
                   for task in tasks)

    def require_online(self, room_id: str, member_id: str) -> None:
        if self.offline(room_id, member_id):
            raise PeerRunsHTTPError("the member's computer is offline", retryable=True, not_admitted=True)


    def close_unused(self, binding: HostedRoomBinding, task: Mapping[str, Any]) -> bool | None:
        """``close_peer_admission``; None when that gateway is too old to say what the key started."""
        try:
            return self._service.close_peer_admission(binding, task)
        except PeerRunsHTTPError as exc:
            if exc.status_code in {404, 405}:
                return None
            raise
