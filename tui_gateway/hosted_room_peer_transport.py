"""Peer-backed session transport for one hosted-room member task: implements
:class:`InternalSessionRPC` without canonical Bot Chat. The remote client must resolve a hidden
``Group: <room_id>`` session with ``source=bot_room`` and verify the scoped grant at admission."""

from __future__ import annotations

import hashlib
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from gateway.hosted_room_peer import HostedMemberDispatch, PROTOCOL_VERSION
from tui_gateway.hosted_room_driver import (
    ROOM_SESSION_SOURCE, HostedRoomBinding, InternalSessionRPC, room_session_title)
from persistence.gateway.hosted_rooms import HostedPlacement, HostedTaskIdentity

if TYPE_CHECKING:
    from persistence_assembly import Persistence


class HostedRoomPeerClient(Protocol):
    """Authenticated client for a target gateway's narrow room-member API."""

    def bind_room_scope(self, **scope: Any) -> None: ...
    def prepare(self, *, room_id: str, profile: str, source: str, grant: str, create: bool,
                expected_session_id: str | None = None) -> Mapping[str, Any] | None: ...
    def dispatch(self, *, dispatch: Mapping[str, Any], grant: str) -> Mapping[str, Any]: ...
    def room_children(self, *, task_id: str, execution_generation: int, thread_id: str, turn_id: str,
                      grant: str) -> list[dict] | None: ...
    def room_followup_status(self, *, task_id: str, execution_generation: int,
                             thread_id: str, turn_id: str, delegation_ids: list[str], grant: str) -> bool | None: ...
    def history(self, *, room_id: str, profile: str, session_id: str, grant: str,
                task_id: str | None = None, execution_generation: int | None = None,
                ) -> Sequence[Mapping[str, Any]]: ...
    def status(self, *, room_id: str, profile: str, session_id: str, grant: str,
               task_id: str | None = None, execution_generation: int | None = None,
               ) -> Mapping[str, Any]: ...
    def stop(self, *, dispatch: Mapping[str, Any], grant: str) -> Mapping[str, Any] | None: ...
    def stop_receipt(self, *, task_id: str, execution_generation: int, grant: str
                     ) -> Mapping[str, Any] | None: ...


@dataclass(frozen=True)
class RoomLinkCandidate:
    """One address/provider for the same authenticated target gateway."""

    name: str
    mode: str
    target_install_id: str
    client: HostedRoomPeerClient


class FailoverHostedRoomPeerClient:
    """Try alternate links without changing target or logical task identity."""

    def __init__(
        self, candidates: Sequence[RoomLinkCandidate], *, reprobe_interval_seconds: float = 60,
        clock: Callable[[], float] = time.monotonic) -> None:
        if not candidates:
            raise ValueError("at least one RoomLink candidate is required")
        if len({candidate.target_install_id for candidate in candidates}) != 1:
            raise ValueError("RoomLink candidates must target one installation")
        if reprobe_interval_seconds <= 0:
            raise ValueError("reprobe_interval_seconds must be positive")
        self.candidates, self._active, self.clock = tuple(candidates), 0, clock
        self.reprobe_interval_seconds = float(reprobe_interval_seconds)
        self._last_primary_probe = 0.0

    @property
    def active_link(self) -> RoomLinkCandidate:
        return self.candidates[self._active]

    def _call(self, method: str, **kwargs):
        """Try the active link (re-probing the primary after a cooldown), then the rest. Ambiguous
        or non-retryable failures propagate: failing over after an ambiguous dispatch could run
        the same task twice."""
        now = self.clock()
        order = [self._active]
        if self._active != 0 and now - self._last_primary_probe >= self.reprobe_interval_seconds:
            self._last_primary_probe = now
            order = [0, self._active]
        order.extend(index for index in range(len(self.candidates)) if index not in order)
        last_error = None
        for index in order:
            try:
                result = getattr(self.candidates[index].client, method)(**kwargs)
            except Exception as exc:
                if getattr(exc, "ambiguous", False) or not getattr(exc, "retryable", False):
                    raise
                last_error = exc
                continue
            self._active = index
            return result
        raise last_error if last_error is not None else RuntimeError("no RoomLink candidate was attempted")

    def _delegate(method: str):
        def call(self, **kwargs):
            return self._call(method, **kwargs)
        call.__name__ = method
        return call

    prepare, dispatch, history, status, stop = map(_delegate, ("prepare", "dispatch", "history", "status", "stop"))
    room_followup_status = _delegate("room_followup_status")
    room_children = _delegate("room_children")
    del _delegate

    def bind_room_scope(self, **kwargs):
        for candidate in self.candidates:
            if callable(bind := getattr(candidate.client, "bind_room_scope", None)):
                bind(**kwargs)


@dataclass(frozen=True)
class PeerMemberRoute:
    """Secret-free target coordinates plus a separately stored room grant."""

    home_install_id: str
    member_id: str
    target_install_id: str
    target_profile: str
    capability_digest: str
    cancellation_scope_id: str
    trace_id: str
    grant: str
    execution_policy_digest: str = ""


def route_identity(
    *, store: Persistence, placement: HostedPlacement, home_install_id: str, room_id: str, member_id: str,
) -> tuple[str, str]:
    """``(cancellation_scope_id, trace_id)`` for one member route. Both are in every dispatch body,
    and the target fingerprints that body under its idempotency key, so a route re-registered with
    a fresh grant must replay an accepted dispatch byte for byte: it keeps the pair already stored
    for that room and member (a route registered before the pair was derived keeps its random
    trace). A new route derives it: the trace from home, room and member, and the cancellation
    scope from the room, as ``hermes serve`` has always named it."""
    from gateway import hosted_rooms
    stored = next((row for row in hosted_rooms.list_room_link_records(store, placement=placement)
                   if (row["room_id"], row["member_id"]) == (room_id, member_id)), None)
    if stored is not None and stored["cancellation_scope_id"] and stored["trace_id"]:
        return str(stored["cancellation_scope_id"]), str(stored["trace_id"])
    seed = "\0".join((home_install_id, room_id, member_id)).encode("utf-8")
    return f"cancel-{room_id}", "trace-" + hashlib.sha256(seed).hexdigest()[:32]


def build_member_dispatch(
    *, binding: HostedRoomBinding, route: PeerMemberRoute, room_id: str, task_id: str,
    target_profile: str, execution_generation: int, source_event_seq: int, prompt: str,
    trace_id: str, thread_id: str | None = None, turn_id: str | None = None,
    room_followup: Mapping[str, Any] | None = None) -> HostedMemberDispatch:
    """Build the fully fenced member dispatch shared by submit and recovery."""
    return HostedMemberDispatch.from_mapping({
        "protocol_version": PROTOCOL_VERSION, "room_id": room_id,
        **({"thread_id": thread_id} if thread_id else {}),
        **({"turn_id": turn_id} if turn_id else {}),
        **({"room_followup": room_followup} if room_followup is not None else {}),
        "home_install_id": route.home_install_id, "authority_gateway_id": binding.gateway_id,
        "authority_epoch": binding.authority_epoch, "member_id": route.member_id,
        "target_install_id": route.target_install_id, "target_profile": target_profile,
        "task_id": task_id, "execution_generation": execution_generation,
        "source_event_seq": source_event_seq, "cancellation_scope_id": route.cancellation_scope_id,
        "prompt": prompt, "prompt_digest": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "capability_digest": route.capability_digest,
        "execution_policy_digest": route.execution_policy_digest, "trace_id": trace_id})


class PeerHostedRoomTransport(InternalSessionRPC):
    """Translate runtime session operations into recipient-validated peer RPC."""

    accepts_attachments = False  # a member dispatch has no field for files

    def __init__(
        self, *, binding: HostedRoomBinding, route: PeerMemberRoute,
        client: HostedRoomPeerClient, source_event_seq: int = 1, task_id: str | None = None,
        execution_generation: int | None = None) -> None:
        self.binding = binding
        self.route = route
        self.client = client
        if isinstance(source_event_seq, bool) or source_event_seq < 1:
            raise ValueError("peer room source_event_seq must be positive")
        self.source_event_seq = int(source_event_seq)
        self.task_id = task_id
        self.execution_generation = execution_generation
        self._session_id: str | None = None
        self._dispatch: HostedMemberDispatch | None = None
        if callable(bind_scope := getattr(self.client, "bind_room_scope", None)):
            bind_scope(
                room_id=binding.room_id, home_install_id=route.home_install_id,
                authority_gateway_id=binding.gateway_id, authority_epoch=binding.authority_epoch,
                member_id=route.member_id, target_install_id=route.target_install_id,
                target_profile=route.target_profile)

    def _validate_coordinates(self, *, profile: str, source: str, title: str | None = None) -> None:
        if source != ROOM_SESSION_SOURCE:
            raise ValueError("peer room transport requires source=bot_room")
        if profile != self.route.target_profile:
            raise ValueError("peer room transport profile does not match its grant")
        if title is not None and title != room_session_title(self.binding.room_id):
            raise ValueError("peer room transport title does not match room identity")

    def _scoped(self, **extra: Any) -> dict[str, Any]:
        """Room id + grant keyword arguments shared by every scoped client call."""
        return {"room_id": self.binding.room_id, "grant": self.route.grant, **extra}

    def _prepare(self, *, profile: str, source: str, create: bool, title: str | None = None, **extra):
        """Validate coordinates, then the scoped ``prepare`` call."""
        self._validate_coordinates(profile=profile, source=source, title=title)
        return self.client.prepare(**self._scoped(profile=profile, source=source, create=create, **extra))

    def resolve_exact(self, *, profile: str, title: str, source: str) -> Mapping[str, Any] | None:
        return self._prepare(profile=profile, source=source, create=False, title=title)

    def create(self, *, profile: str, title: str, source: str) -> Mapping[str, Any]:
        session = self._prepare(profile=profile, source=source, create=True, title=title)
        if session is None:
            raise RuntimeError("peer did not create the room session")
        self._session_id = str(session.get("session_id") or session.get("id") or "")
        return session

    def resume(self, *, profile: str, session_id: str, source: str) -> Mapping[str, Any]:
        session = self._prepare(profile=profile, source=source, create=False, expected_session_id=session_id)
        if session is None:
            raise RuntimeError("peer room session is unavailable")
        self._session_id = session_id
        return session

    def submit(
        self, *, profile: str, session_id: str, prompt: str, source: str, task: HostedTaskIdentity,
        execution_generation: int, on_terminal: Callable[[Mapping[str, Any]], None],
        member_id: str | None = None, attachments: Sequence[Mapping[str, Any]] | None = None,
        room_followup: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        if attachments:  # the driver refuses files before submit on this route
            raise ValueError("attachments_unsupported_on_route: peer route cannot carry files")
        # The signed route names one member: a task for another member reached the wrong route.
        if member_id is not None and member_id != self.route.member_id:
            raise ValueError("peer room transport member does not match its grant")
        self._validate_coordinates(profile=profile, source=source)
        if self._session_id not in {None, session_id}:
            raise ValueError("peer room session changed during admission")
        dispatch = build_member_dispatch(
            binding=self.binding, route=self.route, room_id=task.room_id, task_id=task.task_id,
            target_profile=profile, execution_generation=execution_generation,
            source_event_seq=self.source_event_seq, prompt=prompt,
            thread_id=task.thread_id, turn_id=task.turn_id, room_followup=room_followup,
            trace_id=self.route.trace_id or f"trace-{uuid.uuid4().hex}")
        self._dispatch = dispatch
        self.task_id, self.execution_generation = task.task_id, execution_generation
        self._session_id = session_id
        result = self.client.dispatch(dispatch=dispatch.as_mapping(), grant=self.route.grant)
        if result.get("status") in {"settled", "failed", "cancelled"}:
            on_terminal(result)
        return result

    def room_children(self, *, task_id, execution_generation, thread_id, turn_id):
        # The home producer is constructed for this exact admitted task. RoomLink's
        # durable scoped receipt plus run grant binds the peer to the same attempt.
        if self.task_id is not None and (self.task_id,self.execution_generation) != (task_id,execution_generation):
            return None
        return self.client.room_children(task_id=task_id, execution_generation=execution_generation,
                                         thread_id=thread_id, turn_id=turn_id, grant=self.route.grant)

    def room_followup_status(self, *, task_id: str, execution_generation: int,
                             thread_id: str, turn_id: str, delegation_ids: list[str]) -> bool | None:
        if self.task_id is not None and (self.task_id, self.execution_generation) != (task_id, execution_generation):
            return False
        return self.client.room_followup_status(task_id=task_id, execution_generation=execution_generation,
                                                thread_id=thread_id, turn_id=turn_id, delegation_ids=delegation_ids,
                                                grant=self.route.grant)

    def history(self, *, profile: str, session_id: str, source: str) -> Sequence[Mapping[str, Any]]:
        self._validate_coordinates(profile=profile, source=source)
        return self.client.history(**self._scoped(
            profile=profile, session_id=session_id,
            task_id=self.task_id, execution_generation=self.execution_generation))

    def info(self, *, profile: str, session_id: str, source: str) -> Mapping[str, Any]:
        self._validate_coordinates(profile=profile, source=source)
        return self.client.status(**self._scoped(
            profile=profile, session_id=session_id,
            task_id=self.task_id, execution_generation=self.execution_generation))

    def interrupt(
        self, *, profile: str, session_id: str, source: str, expected_task_id: str
    ) -> Mapping[str, Any] | None:
        self._validate_coordinates(profile=profile, source=source)
        dispatch = self._dispatch
        if dispatch is not None:
            if dispatch.task_id != expected_task_id:
                return None
            return self.client.stop(dispatch=dispatch.as_mapping(), grant=self.route.grant)
        if (self.task_id != expected_task_id or not self.execution_generation
                or not hasattr(self.client, "stop_receipt")):
            return None
        return self.client.stop_receipt(
            task_id=expected_task_id, execution_generation=self.execution_generation,
            grant=self.route.grant)
