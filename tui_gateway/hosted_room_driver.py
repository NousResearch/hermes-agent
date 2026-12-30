"""Runtime adapter for gateway-owned hosted room turns.

The durable state machine lives in :mod:`gateway.hosted_room_driver`; this module owns the
process-local worker and an injected session adapter, never the gateway server or agents.
One bounded supervisor schedules independent room workers: profile turn locks serialize Bots
sharing a profile while a room waiting for approval cannot stall unrelated rooms. Member
sessions reuse ``Group: <room_id>`` so a local-to-hosted migration keeps one transcript.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, ContextManager, Protocol, TypedDict, cast

from gateway import hosted_room_driver as state
from gateway import hosted_rooms
from gateway.hosted_room_discussion import addressees, turn_tool_records
from session_rules.hosted_tasks import followup_receipt
from tui_gateway import hosted_room_parallel_results as parallel
from tui_gateway.hosted_room_lease_keeper import LeaseKeeper
from persistence.gateway.hosted_rooms import (
    TERMINAL_STATUSES, DriverLease, DriverStateError, HostedPlacement, HostedTaskIdentity, InvalidTaskTransitionError,
    LeaseHeldError, RoomUnavailableError, StaleLeaseError, StaleTaskError, TaskAttempt, TerminalStatus)

if TYPE_CHECKING:
    from persistence_assembly import Persistence

logger = logging.getLogger(__name__)

_CANCEL_ROUTE_RETRIES = 8
_STOP_ACK_STATUSES = {"cancelled", "interrupted"}

ROOM_SESSION_SOURCE = "bot_room"
MAX_TERMINAL_TEXT_BYTES = 64 * 1024
_TERMINAL_TRUNCATION_NOTICE = (
    "\n\n[Reply truncated. Ask the Bot to share the full result as a file.]")
_STOP_PENDING = "stop retry remains pending: {exc}"
_STOP_FENCE_EVENT = "room.stop_requested"
_ROOM_EVENT_PAGE = 200


def _auto_retryable_deferred(task: Mapping[str, Any]) -> bool:
    """Whether *task*'s durable row alone lets the runtime retry it on its own.

    Only a turn deferred because its member was unavailable retries on its own. A row that
    carries a Stop intent (``cancel_id``) or was deferred for any other reason waits for an
    explicit Retry. Callers must also check the room's durable Stop fence: an unconfirmed
    Stop of a deferred turn is recorded there, since that row keeps its fields.
    """
    result = task.get("result")
    return (
        task.get("status") == "deferred"
        and task.get("cancel_id") is None
        and isinstance(result, Mapping) and result.get("retryable") is True
        and result.get("reason") in {"member_unavailable", state.NOT_REACHED_REASON}
    )


def _not_reached(task: Mapping[str, Any]) -> bool:
    """Whether a deferred turn was never sent: its member's machine did not answer first."""
    result = task.get("result")
    return (task["status"] == "deferred" and isinstance(result, Mapping)
            and result.get("reason") == state.NOT_REACHED_REASON)


def _input_seqs(task: Mapping[str, Any]) -> list[int]:
    return list((task["payload"].get("input_context") or {}).get("event_seqs") or ())


class MemberOutageMonitor(Protocol):
    """Reachability of members on other gateways (``hosted_room_outage.MemberOutages``)."""

    def offline(self, room_id: str, member_id: str) -> bool: ...
    def held(self, room_id: str, member_id: str) -> bool: ...
    def since(self, room_id: str, member_id: str) -> float | None: ...
    def tell(self, room_id: str, member_id: str) -> None: ...
    def back_after_restart(self, room_id: str, member_id: str) -> None: ...
    def require_online(self, room_id: str, member_id: str) -> None: ...
    def close_unused(self, binding: HostedRoomBinding, task: Mapping[str, Any]) -> bool | None: ...


class AttachmentsUnsupportedError(RuntimeError):
    """The member's route cannot carry the turn's files; refused before submit."""


class InternalSessionRPC(Protocol):
    """Normalized in-process session operations required by the room driver.

    ``submit`` durably reports one fenced turn's terminal result via ``on_terminal``;
    ``interrupt`` acts only while the current turn still matches ``expected_task_id``.
    Only a transport with ``accepts_attachments`` is handed a turn's bound files.
    """

    accepts_attachments: bool = False

    def resolve_exact(
        self, *, profile: str, title: str, source: str) -> Mapping[str, Any] | None: ...
    def create(self, *, profile: str, title: str, source: str) -> Mapping[str, Any]: ...
    def resume(self, *, profile: str, session_id: str, source: str) -> Mapping[str, Any]: ...
    def submit(
        self, *, profile: str, session_id: str, prompt: str, source: str, task: HostedTaskIdentity,
        execution_generation: int, on_terminal: Callable[[Mapping[str, Any]], None], member_id: str,
        attachments: Sequence[Mapping[str, Any]] | None = None, room_followup: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]: ...
    def history(
        self, *, profile: str, session_id: str, source: str) -> Sequence[Mapping[str, Any]]: ...
    def info(self, *, profile: str, session_id: str, source: str) -> Mapping[str, Any]: ...
    def interrupt(
        self, *, profile: str, session_id: str, source: str, expected_task_id: str,
    ) -> Mapping[str, Any] | None: ...


MemberTransportResolver = Callable[["HostedRoomBinding", Mapping[str, Any]], InternalSessionRPC]


@dataclass(frozen=True)
class HostedRoomBinding:
    """Current server-issued authority coordinate for one hosted room."""

    room_id: str
    gateway_id: str
    authority_epoch: int


@dataclass(frozen=True)
class _TerminalReceipt:
    status: TerminalStatus
    settlement_id: str
    result: dict[str, Any]


@dataclass(frozen=True)
class _RecoveryInspection:
    terminal: _TerminalReceipt | None
    active: bool
    status: str | None
    history_error: Exception | None = None  # history may hold a reply this probe could not read


_NO_INSPECTION = _RecoveryInspection(terminal=None, active=False, status=None)


_SessionKw = TypedDict("_SessionKw", {"profile": str, "session_id": str, "source": str})


def _session_kw(profile: str, session_id: str) -> _SessionKw:
    return {"profile": profile, "session_id": session_id, "source": ROOM_SESSION_SOURCE}


def _fences(task: Mapping[str, Any]) -> dict[str, int]:
    return {"expected_execution_generation": int(task["execution_generation"]),
            "expected_cancel_generation": int(task["cancel_generation"])}


class HostedRoomRuntime:
    """Run queued hosted-room tasks independently of Desktop connections."""

    def __init__(
        self, *, store: Persistence, placement: HostedPlacement,
        rooms: Iterable[HostedRoomBinding] | Callable[[], Iterable[HostedRoomBinding]],
        turn_lock: Callable[[str], ContextManager[Any]], rpc: InternalSessionRPC | None = None,
        transport_resolver: MemberTransportResolver | None = None,
        prepare_room: Callable[[HostedRoomBinding], None] | None = None,
        publish_terminal: Callable[[HostedRoomBinding, Mapping[str, Any]], None] | None = None,
        pending_action: Callable[[str, str, Mapping[str, Any] | None], None] | None = None,
        task_progress: Callable[[str, str, int, Mapping[str, Any]], None] | None = None,
        retire_task_progress: Callable[[str, str, int], None] | None = None,
        remote_member: Callable[[str, str], bool] | None = None,
        confirm_deferred_stop: Callable[[str, Mapping[str, Any]], bool] | None = None,
        maintain: Callable[[], Any] | None = None,
        due_rooms: Callable[[Sequence[HostedRoomBinding]], Sequence[HostedRoomBinding]] | None = None,
        clock: Callable[[], float] = time.time,
        lease_ttl_seconds: float = 30.0, poll_interval_seconds: float = 5.0,
        active_poll_interval_seconds: float = 0.25, turn_timeout_seconds: float = 1830.0,
        indeterminate_defer_seconds: float = 60.0, max_concurrent_rooms: int = 4,
        unavailable_retry_min_seconds: float = 1.0, unavailable_retry_max_seconds: float = 30.0,
        idle_poll_backoff_max_seconds: float = 60.0,
        process_generation: str | None = None) -> None:
        positive = dict(
            lease_ttl_seconds=lease_ttl_seconds, poll_interval_seconds=poll_interval_seconds,
            active_poll_interval_seconds=active_poll_interval_seconds,
            turn_timeout_seconds=turn_timeout_seconds,
            indeterminate_defer_seconds=indeterminate_defer_seconds,
            idle_poll_backoff_max_seconds=idle_poll_backoff_max_seconds)
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if (not isinstance(max_concurrent_rooms, int) or isinstance(max_concurrent_rooms, bool)
                or max_concurrent_rooms < 1):
            raise ValueError("max_concurrent_rooms must be a positive integer")
        if not 0 < unavailable_retry_min_seconds <= unavailable_retry_max_seconds:
            raise ValueError("unavailable retry bounds are invalid")
        if idle_poll_backoff_max_seconds < poll_interval_seconds:
            raise ValueError("idle_poll_backoff_max_seconds must be at least poll_interval_seconds")
        if rpc is None and transport_resolver is None:
            raise ValueError("rpc or transport_resolver is required")
        self.store, self.placement = store, placement
        self.rpc, self.transport_resolver, self.turn_lock = rpc, transport_resolver, turn_lock
        self.prepare_room, self.publish_terminal = prepare_room, publish_terminal
        self.pending_action, self.task_progress, self.clock = pending_action, task_progress, clock
        self.retire_task_progress = retire_task_progress
        self.remote_member, self.confirm_deferred_stop = remote_member, confirm_deferred_stop
        # Once per worker cycle, outside any room (owed grant revokes); truthy = it still owes work, so
        # an empty pass keeps the base interval instead of backing off.
        self.maintain = maintain
        # Which of the rooms a pass has to visit, most urgent first; None visits every room in turn.
        self.due_rooms = due_rooms
        for name, value in positive.items():
            setattr(self, name, float(value))
        self.max_concurrent_rooms = max_concurrent_rooms
        self.unavailable_retry_min_seconds, self.unavailable_retry_max_seconds = (
            float(unavailable_retry_min_seconds), float(unavailable_retry_max_seconds))
        self.process_generation = process_generation or uuid.uuid4().hex
        self._rooms_provider: Callable[[], Iterable[HostedRoomBinding]] = (
            cast(Callable[[], Iterable[HostedRoomBinding]], rooms) if callable(rooms)
            else (lambda bindings=tuple(rooms): bindings))
        self._stop, self._wake = threading.Event(), threading.Event()
        self._thread = self._last_error = None
        self._room_threads: dict[str, threading.Thread] = {}
        self._rooms_needing_reschedule: set[str] = set()
        self._leases: dict[str, DriverLease] = {}
        self._recovered_leases: set[tuple[str, int]] = set()
        self._inspected_indeterminate_attempts: set[tuple[str, str, int]] = set()
        self._ambiguous_rooms: dict[str, float] = {}
        self._unavailable_route_retries: dict[tuple[str, str], dict[str, float]] = {}
        self._deferred_retries: dict[tuple[str, str], dict[str, Any]] = {}
        # Deferred turns the last pass found nothing to do for until their room changes, by room.
        self._parked: dict[str, set[str]] = {}
        self.outages: MemberOutageMonitor | None = None
        self._stop_fences: dict[str, tuple[int, int, dict[tuple[str, str], int]]] = {}
        self._blocked_rooms: set[str] = set()
        self._status_lock, self._current_tasks = threading.Lock(), {}
        self._room_schedule_cursor, self._cycles = 0, 0
        self._idle_tick = False

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        """Start the bounded room-worker supervisor idempotently."""
        with self._status_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._wake.set()
            self._thread = threading.Thread(
                target=self._worker_loop, name="hosted-room-driver-supervisor", daemon=True)
            self._thread.start()

    def stop(self, *, timeout: float = 5.0) -> bool:
        """Request a bounded clean stop without interrupting accepted turns."""
        self._stop.set()
        self._wake.set()
        with self._status_lock:
            thread = self._thread
        if thread is None:
            return True
        deadline = time.monotonic() + max(0.0, timeout)
        thread.join(max(0.0, deadline - time.monotonic()))
        with self._status_lock:
            room_threads = tuple(self._room_threads.values())
        for room_thread in room_threads:
            room_thread.join(max(0.0, deadline - time.monotonic()))
        return not any(t.is_alive() for t in (thread, *room_threads))

    def wakeup(self) -> None:
        """Wake the worker after task admission or a room-state change."""
        with self._status_lock:
            # Rooms still owning a worker slot are revisited once that thread exits, closing
            # the terminal-publication/route-repair race without busy-looping idle rooms.
            self._rooms_needing_reschedule.update(self._room_threads)
        self._wake.set()

    def status(self) -> dict[str, Any]:
        """Return a transport-neutral snapshot of runtime health."""
        with self._status_lock:
            thread = self._thread
            current_tasks = tuple(self._current_tasks.values())
            return {
                "running": bool(thread and thread.is_alive()), "stopping": self._stop.is_set(),
                "process_generation": self.process_generation,
                "current_task": current_tasks[0] if current_tasks else None,
                "current_tasks": current_tasks, "leased_rooms": tuple(sorted(self._leases)),
                "blocked_rooms": tuple(sorted(self._blocked_rooms)),
                "last_error": self._last_error, "cycles": self._cycles}

    # ------------------------------------------------------------------ public ops
    def cancel(
        self, identity: HostedTaskIdentity, *, cancel_id: str, acknowledge: bool = True
    ) -> dict[str, Any]:
        """Persist a stop intent, then commit cancellation after acknowledgement.

        The worker transitions tasks concurrently, so the status read is only a routing
        hint: a fast-path fence failure re-reads and re-routes instead of surfacing it.
        Preparation defers acknowledgement to the worker: only durable state and wakeup
        are safe under its policy lock, which Discard may also hold recursively.
        A turn this read finds deferred (the worker may defer it after the caller's snapshot)
        is cancelled only once ``confirm_deferred_stop`` confirms its member's Stop; unconfirmed,
        or without acknowledgement (no peer call under the policy lock), it is returned as is
        after recording the Stop as the room's durable Stop fence, so no automatic retry may
        revive it; only an explicit Retry may. The cancel is fenced on the cancel generation
        this read saw, so a turn that moved on meanwhile is re-routed.
        """
        for _ in range(_CANCEL_ROUTE_RETRIES):
            before = state.get_task(self.store, identity, placement=self.placement)
            if before["status"] == "cancelled":
                return before
            if before["status"] in TERMINAL_STATUSES:
                raise InvalidTaskTransitionError(
                    f"cannot cancel task in state '{before['status']}'")
            if before["status"] == "stopping":
                cancel_id = before["cancel_id"]  # join the already persisted stop generation
            direct = before["status"] in {"queued", "deferred"}
            if before["status"] == "deferred" and not _not_reached(before) and self.confirm_deferred_stop is not None and (
                    not acknowledge or not self.confirm_deferred_stop(identity.room_id, before)):
                self._record_deferred_stop(identity.room_id, before, cancel_id)
                # Confirming can settle the turn (a captured answer was published): report that.
                return state.get_task(self.store, identity, placement=self.placement) if acknowledge else before
            try:
                result = (state.cancel_task if direct else state.begin_task_cancel)(
                    self.store, identity, placement=self.placement, cancel_id=cancel_id,
                    expected_cancel_generation=before["cancel_generation"], clock=self.clock)
            except (InvalidTaskTransitionError, StaleTaskError):
                continue  # lost the race with the worker (settled or re-queued); re-route
            if direct and acknowledge and before["status"] == "deferred":
                self._withdraw_cancelled(identity, before)
            if not direct and acknowledge:
                binding = self._binding_for_room(identity.room_id)
                try:
                    if binding is not None:
                        lease = self._ensure_lease(binding)
                        if self._peer_stop_acknowledged(binding, result) or (
                            not self._settle_stopping_completion(binding, result, lease)
                            and self._stop_or_settle(binding, result, lease) is True):
                            self._complete_cancel(result, cancel_id=cancel_id)
                except Exception as exc:
                    self._record_error(f"stop remains pending: {exc}")
            self.wakeup()
            return result if direct else state.get_task(self.store, identity, placement=self.placement)
        # Routing retries exhausted under contention: surface the live status honestly.
        final = state.get_task(self.store, identity, placement=self.placement)
        if final["status"] == "cancelled":
            return final
        raise InvalidTaskTransitionError(
            "cancel kept losing races with task transitions "
            f"(last observed state '{final['status']}')")

    def _withdraw_cancelled(self, identity: HostedTaskIdentity, task: Mapping[str, Any]) -> None:
        """A deferred attempt was dispatched, so its member may still hold its admission queued:
        cancel it there too (#150885). Best effort: that admission can no longer run either way
        (its claim check refuses a cancelled attempt), this only stops it lingering in the queue."""
        binding = self._binding_for_room(identity.room_id)
        if binding is None or self._remote(task):
            return  # a member on another gateway holds no queue here; never enter peer recovery for this
        try:
            transport, profile, session_id = self._open_session(binding, task)
            withdraw = getattr(transport, "withdraw", None)
            if profile is not None and session_id is not None and callable(withdraw):
                withdraw(**_session_kw(profile, session_id), expected_task_id=identity.task_id,
                         execution_generation=int(task["execution_generation"]))
        # health: allow BLE001 -- best effort after the cancel committed: the claim check refuses a cancelled attempt anyway
        except Exception as exc:
            logger.warning("Cancelled turn left queued at its member: %s", exc, exc_info=True)
            self._record_error(f"cancelled turn left queued at its member: {exc}")

    def retry_indeterminate(
        self, identity: HostedTaskIdentity, *, execution_generation: int | None = None) -> dict[str, Any]:
        """Explicitly retry one uncertain attempt under the current room lease."""
        task = state.get_task(self.store, identity, placement=self.placement)
        # The write below fences on this re-read generation, so pinning it to the
        # caller's selected attempt keeps a stale Retry off a newer attempt.
        if execution_generation not in (None, task["execution_generation"]):
            raise StaleTaskError("task attempt changed before retry")
        if task["status"] not in {"indeterminate", "deferred"}:
            raise InvalidTaskTransitionError(f"cannot retry task in state '{task['status']}'")
        binding = self._binding_for_room(identity.room_id)
        if binding is None:
            raise RoomUnavailableError("hosted room is unavailable")
        lease = self._ensure_lease(binding)
        if task["status"] == "deferred":
            return self._retry_deferred(binding, task, lease)
        # Explicit Retry may resume the exact stored session; the automatic abandoned-attempt
        # scan stays non-resuming for local sessions.
        inspection = self._inspect_recovery_session(binding, task)
        if inspection.terminal is not None:
            return self._resolve_indeterminate(binding, task, lease, inspection.terminal)
        if inspection.status == "cancelled":
            return self._fenced(
                state.resolve_indeterminate_cancellation, binding, task, lease,
                cancel_id=f"remote-cancel:{task['execution_generation']}")
        if inspection.active:
            self._set_blocked(identity.room_id, True)
            raise InvalidTaskTransitionError(
                "cannot retry while the original task attempt is still active")
        if inspection.history_error is not None:
            raise inspection.history_error  # running the turn again could answer it twice
        return self._requeue(state.requeue_indeterminate_task, task, lease, identity.room_id)

    def _room_log_state(self, room_id: str) -> tuple[int, dict[tuple[str, str], int]]:
        """Latest durable user Stop and newest user-message seq by thread and addressed member ("" for
        unknown addressees, "*" for the whole thread), read incrementally.

        The per-room cache stores (fence, scanned-through seq, those heads): a later call reads
        only the events appended since, so a room with a deferred turn pays the full scan once.
        """
        with self._status_lock:
            cached = self._stop_fences.get(room_id)
        fence, seen, heads = cached if cached is not None else (0, 0, {})
        heads, room = dict(heads), None
        while True:
            page = hosted_rooms.read_events(
                self.store, placement=self.placement, room_id=room_id, since_seq=seen,
                limit=_ROOM_EVENT_PAGE)
            for event in page["events"]:
                if event["kind"] == _STOP_FENCE_EVENT:
                    fence = max(fence, int(event["seq"]))
                elif event["kind"] == "message.user":
                    thread_id = (event.get("payload") or {}).get("thread_id")
                    if isinstance(thread_id, str):
                        heads[thread_id, "*"] = int(event["seq"])
                        room = room or hosted_rooms.room_state(self.store, placement=self.placement, room_id=room_id)
                        asked = addressees(room, event)
                        for member_id in ("",) if asked is None else asked:
                            heads[thread_id, member_id] = max(heads.get((thread_id, member_id), 0), int(event["seq"]))
            # Advance by the page's own cursor, never by latest_seq: skipping the pages in
            # between would hide a Stop recorded beyond the first page.
            cursor = int(page["cursor"])
            if cursor <= seen:
                break  # an empty page cannot advance the scan; stop instead of looping on it
            seen = cursor
            if not page["has_more"]:
                break
        with self._status_lock:
            current = self._stop_fences.get(room_id)
            if current is not None:
                fence = max(fence, int(current[0]))  # keep a Stop recorded locally meanwhile
                for head, seq in current[2].items():
                    heads[head] = max(heads.get(head, 0), int(seq))
            self._stop_fences[room_id] = (fence, seen, heads)
        return fence, heads

    def _stopped_through_seq(self, room_id: str) -> int:
        """Seq of the room's latest durable user Stop, read incrementally from its log."""
        return self._room_log_state(room_id)[0]

    def _superseded_by_newer_user_message(self, room_id: str, task: Mapping[str, Any]) -> bool:
        """Ordinary turns are superseded per addressee, host tasks per thread. Fail closed on a bad log."""
        try:
            _, heads = self._room_log_state(room_id)
        except Exception as exc:  # health: allow BLE001 -- an unreadable log retries nothing
            self._record_error(f"could not read the user messages of room {room_id}: {exc}")
            return True
        source_seq = int(task["payload"]["source_event_seq"])
        thread_id = task["identity"].thread_id
        if task["payload"].get("room_followup"):
            return False  # A report remains owed after a nudge, subject to the Stop fence.
        if task["payload"].get("host_assignment"):
            return heads.get((thread_id, "*"), 0) > source_seq
        return max(heads.get((thread_id, member_id), 0) for member_id in ("", _member_id(task))) > source_seq

    def _behind_stop_fence(self, room_id: str, task: Mapping[str, Any]) -> bool:
        """Whether the turn's source message is at or behind the room's durable Stop fence.

        An unreadable fence errs toward keeping the turn deferred: reviving work a user may
        have stopped is the costlier mistake.
        """
        try:
            fence = self._stopped_through_seq(room_id)
        except Exception as exc:  # health: allow BLE001 -- fail closed on an unreadable fence
            self._record_error(f"could not read the stop fence of room {room_id}: {exc}")
            return True
        return int(task["payload"]["source_event_seq"]) <= fence

    def _remember_local_stop_fence(self, room_id: str, source_seq: int) -> None:
        """Keep this turn out of automatic retry even if the durable Stop write failed."""
        with self._status_lock:
            fence, seen, heads = self._stop_fences.get(room_id, (0, 0, {}))
            self._stop_fences[room_id] = (max(fence, source_seq), seen, heads)

    def _record_deferred_stop(self, room_id: str, task: Mapping[str, Any], cancel_id: str) -> None:
        """Record an unconfirmed Stop of a deferred turn as the room's durable Stop fence.

        The deferred row keeps its fields (its run may still be going on the member's side),
        so the room log carries the Stop the automatic retry must respect.
        """
        source_seq = int(task["payload"]["source_event_seq"])
        try:
            fence: int | None = self._stopped_through_seq(room_id)
        except Exception as exc:  # health: allow BLE001 -- a Stop is recorded even when the fence is unreadable
            self._record_error(
                f"could not read the stop fence of room {room_id} while recording a Stop: {exc}; recording it")
            fence = None
        if fence is not None and source_seq <= fence:
            return  # already fenced by an earlier Stop; do not advance the fence past newer turns
        binding = self._binding_for_room(room_id)
        if binding is None:
            self._remember_local_stop_fence(room_id, source_seq)
            return
        try:
            hosted_rooms.request_room_stop(
                self.store, placement=self.placement, room_id=room_id, cancel_id=cancel_id,
                expected_gateway_id=binding.gateway_id, expected_epoch=binding.authority_epoch)
        except Exception as exc:  # health: allow BLE001 -- a durable fence that failed must be visible
            self._remember_local_stop_fence(room_id, source_seq)
            self._record_error(f"could not record the stop of deferred task {task['identity'].task_id}: {exc}")
            return
        with self._status_lock:
            self._stop_fences.pop(room_id, None)

    def deferred_retry_due(self, task: Mapping[str, Any], *, fence: int | None = None,
                           claim: bool = True) -> bool:
        """Arm and report whether an automatic retry of this deferred turn is due.

        The first sight of a deferred turn schedules it one minimum retry interval out;
        after that it is due when the runtime clock reaches its next attempt. A turn at or
        behind the room's durable Stop fence is never due. ``fence`` reuses a Stop fence the
        caller already read for this room.

        Reporting due claims the wake window unless the caller asks not to (``claim=False``):
        the next attempt moves one delay out and the turn stays marked wake-claimed, so a
        pass that returns before the retry path cannot re-trigger a zero-delay worker wake
        loop. A claimed turn still reports due to the retry path (which replaces the claim
        with its own backoff or clears it), and re-arms for a fresh wake once a delay passes.
        """
        if not _auto_retryable_deferred(task):
            return False
        if (self._behind_stop_fence(task["identity"].room_id, task) if fence is None
                else int(task["payload"]["source_event_seq"]) <= fence):
            return False
        if self._superseded_by_newer_user_message(task["identity"].room_id, task):
            return False
        return self._retry_window_due(task, claim=claim)

    def _retry_window_due(self, task: Mapping[str, Any], *, claim: bool) -> bool:
        key = (task["identity"].room_id, task["identity"].task_id)
        generation = int(task["execution_generation"])
        now = self.clock()
        with self._status_lock:
            retry = self._deferred_retries.get(key)
            if retry is None or retry["execution_generation"] != generation:
                delay = min(self.unavailable_retry_min_seconds, self.unavailable_retry_max_seconds)
                self._deferred_retries[key] = {
                    "execution_generation": generation, "delay": delay,
                    "next_attempt_at": now + delay, "wake_claimed": False}
                return False
            if claim:
                if now < retry["next_attempt_at"]:
                    return False
                retry["next_attempt_at"] = now + float(retry["delay"])
                retry["wake_claimed"] = True
                return True
            return now >= retry["next_attempt_at"] or bool(retry.get("wake_claimed"))

    def _retry_deferred_tasks(self, binding: HostedRoomBinding, lease: DriverLease) -> None:
        """Automatically recover one deferred turn of a member on another gateway, with a capped
        exponential backoff (``_recover_deferred``).

        A turn of a member on this gateway waits for an explicit Retry: a restart may have cut it
        off after it acted, and its Retry runs it again under a new generation. Attempts back
        off exponentially from ``unavailable_retry_min_seconds`` up to
        ``unavailable_retry_max_seconds``. Only this automatic path enforces a durable
        Stop fence on a turn reopened by the retry; an explicit Retry may revive it.
        """
        room_id = binding.room_id
        deferred = self._tasks(binding, "deferred")
        if not deferred:
            # Nothing deferred in this room: drop its caches so they cannot grow forever.
            with self._status_lock:
                self._stop_fences.pop(room_id, None)
                self._parked.pop(room_id, None)
                for key in [k for k in self._deferred_retries if k[0] == room_id]:
                    del self._deferred_retries[key]
            return
        try:
            fence = self._stopped_through_seq(room_id)
        except Exception as exc:  # health: allow BLE001 -- an unreadable fence retries nothing
            self._record_error(f"could not read the stop fence of room {room_id}: {exc}")
            return
        parked = self._parked[room_id] = {
            task["identity"].task_id for task in deferred if not self._recovers_itself(task)}
        eligible = [task for task in deferred if task["identity"].task_id not in parked]
        live = {(task["identity"].task_id, int(task["execution_generation"])) for task in eligible}
        with self._status_lock:
            for key in [k for k, v in self._deferred_retries.items()
                        if k[0] == room_id and (k[1], int(v["execution_generation"])) not in live]:
                del self._deferred_retries[key]
        # Pick the first due turn, not just the first row: one turn whose retry cannot be
        # reached must not starve the others in the same room. The retry itself consumes the
        # due window (success settles, failure advances the backoff), so this only reads it.
        task = next((t for t in eligible if self._retry_window_due(t, claim=False)), None)
        if task is None:
            return
        key = (room_id, task["identity"].task_id)
        lease = self._renew_lease_if_needed(lease)
        try:
            if not self._recover_deferred(binding, task, lease, deferred, fence=fence):
                parked.add(task["identity"].task_id)
        except StaleLeaseError:
            raise
        except StaleTaskError:
            # A concurrent explicit Retry or cancel changed the turn first.
            with self._status_lock:
                self._deferred_retries.pop(key, None)
            return
        except Exception as exc:  # health: allow BLE001 -- an unreachable member leaves the turn deferred
            with self._status_lock:
                retry = self._deferred_retries.get(key)
                previous = float(retry["delay"]) if retry is not None else self.unavailable_retry_min_seconds
            delay = min(
                self.unavailable_retry_max_seconds,
                max(self.unavailable_retry_min_seconds, previous * 2))
            with self._status_lock:
                self._deferred_retries[key] = {
                    "execution_generation": int(task["execution_generation"]), "delay": delay,
                    "next_attempt_at": self.clock() + delay}
            self._record_error(
                f"deferred task {task['identity'].task_id} retry failed: {exc}; retrying in {delay:g}s")
            return
        # Keep the backoff state while the turn is still deferred: a peer reopen that re-defers
        # the same generation advances the next attempt instead of retrying at the minimum delay.
        try:
            current = state.get_task(self.store, task["identity"], placement=self.placement)
        except Exception:  # health: allow BLE001 -- treat an unreadable row as leaving deferred
            current = {"status": "unknown"}
        with self._status_lock:
            retry = self._deferred_retries.pop(key, None)
            if retry is not None and current["status"] == "deferred":
                delay = min(
                    self.unavailable_retry_max_seconds,
                    max(self.unavailable_retry_min_seconds, float(retry["delay"]) * 2))
                self._deferred_retries[key] = {
                    "execution_generation": int(retry["execution_generation"]), "delay": delay,
                    "next_attempt_at": self.clock() + delay}

    def _recovers_itself(self, task: Mapping[str, Any]) -> bool:
        """A deferred turn of a member on another gateway: that gateway can say what became of it."""
        return self._remote(task) and _auto_retryable_deferred({**task, "cancel_id": None})

    def retry_wait(self, room_id: str) -> float | None:
        """Seconds until a deferred turn of this room is worth another look; None when none is."""
        with self._status_lock:
            parked = set(self._parked.get(room_id, ()))
        waits = []
        for task in state.list_tasks(self.store, placement=self.placement, room_id=room_id, status="deferred"):
            if task["identity"].task_id not in parked and self._recovers_itself(task):
                retry = self._deferred_retries.get((room_id, task["identity"].task_id))
                waits.append(0.0 if retry is None else max(0.0, retry["next_attempt_at"] - self.clock()))
        return min(waits, default=None)

    def _recover_deferred(
        self, binding: HostedRoomBinding, task: Mapping[str, Any], lease: DriverLease,
        deferred: Sequence[Mapping[str, Any]], *, fence: int) -> bool:
        """Resolve a deferred turn with its member's gateway, never starting one the user stopped or
        moved past. False when nothing more can be done until the room changes; raises to back off."""
        room_id, member_id = task["identity"].room_id, _member_id(task)
        if self.outages is not None:
            if self.outages.held(room_id, member_id):
                self.outages.tell(room_id, member_id)
            self.outages.require_online(room_id, member_id)
            self.outages.back_after_restart(room_id, member_id)
            lease = self._ensure_lease(binding)
        stopped = task["cancel_id"] is not None or int(task["payload"]["source_event_seq"]) <= fence
        newer = self._superseded_by_newer_user_message(room_id, task)
        if _not_reached(task):
            seqs = _input_seqs(task)
            covered = bool(seqs) and any(
                other["identity"].thread_id == task["identity"].thread_id and _member_id(other) == member_id
                and _input_seqs(other)[0:1] <= seqs[0:1] and seqs[-1] < _input_seqs(other)[-1]
                for other in deferred if _input_seqs(other))
            if not (stopped or covered):
                if newer:
                    return False  # that message's own turn, once planned, carries this one's
                self._retry_deferred(binding, task, lease)
                return True
            return self._cancel_unstarted(task, fence)
        if stopped or newer:
            return self._end_without_starting(binding, task, lease, fence, stopped=stopped)
        # A saved receipt is trusted: were its run gone from there, sending again could run it twice.
        sent = {**task, "status": "indeterminate"}
        try:
            # Asked before reopening: an uncertain turn holds the room, a deferred one does not.
            self._inspect_recovery_session(binding, sent)
        except RuntimeError as exc:
            if getattr(exc, "error_code", None) != "run_not_found":
                raise
            lease = self._ensure_lease(binding)
            self._resolve_indeterminate(
                binding, self._fenced(state.reopen_deferred_task, None, task, lease), lease, _lost_run_receipt(task))
            return True
        self._retry_deferred(binding, sent, lease, enforce_stop_fence=True)
        return True

    def _cancel_unstarted(self, task: Mapping[str, Any], fence: int) -> bool:
        state.cancel_task(
            self.store, task["identity"], placement=self.placement, clock=self.clock,
            cancel_id=task["cancel_id"] or f"stop-fence:{fence}:{task['execution_generation']}",
            expected_cancel_generation=task["cancel_generation"])
        self.wakeup()
        return True

    def _end_without_starting(
        self, binding: HostedRoomBinding, task: Mapping[str, Any], lease: DriverLease, fence: int,
        *, stopped: bool) -> bool:
        """End a stopped or superseded turn whose member may have it: its key is closed when it started
        nothing; a run it did start is stopped, or watched to its end."""
        closed = None if self.outages is None else self.outages.close_unused(binding, task)
        if closed is None:
            return False
        if closed:
            return self._cancel_unstarted(task, fence)
        if not stopped:
            self._fenced(state.reopen_deferred_task, None, task, self._ensure_lease(binding))
            self.wakeup()
        elif self.cancel(task["identity"], cancel_id=task["cancel_id"] or f"stop-fence:{fence}")["status"] == "deferred":
            raise RuntimeError("the member has not confirmed the Stop")
        return True

    def _held_for_offline_member(
        self, binding: HostedRoomBinding, task: Mapping[str, Any], lease: DriverLease) -> bool:
        """Keep a queued turn from a machine that does not answer. Past the hold the turn is deferred, so
        the other members and later messages go on; nothing was sent, so sending it later runs it once."""
        room_id, member_id = task["identity"].room_id, _member_id(task)
        if self.outages is None or not self._remote(task) or not self.outages.offline(room_id, member_id):
            return False
        if not self.outages.held(room_id, member_id):
            return True
        self.outages.tell(room_id, member_id)
        lease = self._ensure_lease(binding)
        attempt = state.start_task(
            self.store, task["identity"], lease, placement=self.placement,
            expected_cancel_generation=task["cancel_generation"], clock=self.clock)
        state.mark_attempt_indeterminate(self.store, attempt, lease, placement=self.placement, clock=self.clock)
        current = state.get_task(self.store, task["identity"], placement=self.placement)
        self._publish(binding, self._fenced(
            state.defer_indeterminate_task, None, current, lease, reason=state.NOT_REACHED_REASON))
        self.wakeup()
        return True

    def _cancel_retried_turn_behind_stop(
        self, room_id: str, task: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        """Cancel a just-reopened retry when a Stop landed while its admission replayed."""
        try:
            fence = self._stopped_through_seq(room_id)
        except Exception as exc:  # health: allow BLE001 -- an unreadable fence cannot confirm the Stop
            self._record_error(f"could not read the stop fence of room {room_id}: {exc}")
            return None
        if int(task["payload"]["source_event_seq"]) > fence:
            return None
        try:
            return self.cancel(task["identity"], cancel_id=f"stop-fence:{fence}")
        except Exception as exc:  # health: allow BLE001 -- Stop stays pending for the next pass
            self._record_error(f"could not stop retried task {task['identity'].task_id}: {exc}")
            return None

    def _retry_deferred(
        self, binding: HostedRoomBinding, task: Mapping[str, Any], lease: DriverLease,
        *, enforce_stop_fence: bool = False,
    ) -> dict[str, Any]:
        """Retry a deferred turn without minting a new generation a peer may already have run.

        ``enforce_stop_fence`` is set only by the automatic retry: a Stop pressed while its
        admission replayed must cancel the reopened turn. An explicit Retry may revive a turn
        already behind a Stop fence, so it leaves that fence unenforced.
        """
        room_id = task["identity"].room_id
        if _not_reached(task):
            if self.outages is not None:
                self.outages.require_online(room_id, _member_id(task))
            return self._requeue(state.requeue_deferred_task, task, self._ensure_lease(binding), room_id)
        if not self._remote(task):
            if (settled := self.settle_lost_attempt_for_retry(binding, task)) is not None:
                return settled
            return self._requeue(state.requeue_deferred_task, task, self._ensure_lease(binding), room_id)
        # Resolving the peer transport replays this generation under its own idempotency key and
        # raises, leaving the turn deferred, while the peer is unreachable. Once it succeeds the
        # peer owns this generation (the replay may have just started it), so the turn is reopened
        # before anything else can fail: the worker then watches that run to its end, even when the
        # status read below fails.
        self._transport_for(binding, task)
        # Admission replay can outlast the lease; recheck ownership before reopening this attempt.
        lease = self._ensure_lease(binding)
        try:
            reopened = self._fenced(state.reopen_deferred_task, None, task, lease)
        except StaleTaskError:
            # Retry and the automatic recovery can meet here: the other one reopened this same attempt.
            current = state.get_task(self.store, task["identity"], placement=self.placement)
            if (current["status"] != "indeterminate"
                    or current["execution_generation"] != task["execution_generation"]):
                raise
            return current
        # A Stop pressed while the member's admission was being replayed had no run receipt yet,
        # so stop_room could only record the room's fence. The peer now owns this generation:
        # enforce that fence on the reopened turn instead of leaving it running unattended.
        stopped = (
            self._cancel_retried_turn_behind_stop(room_id, reopened) if enforce_stop_fence else None)
        if stopped is not None:
            self.wakeup()
            return stopped
        try:
            inspection = self._inspect_recovery_session(binding, reopened)
        except (RuntimeError, ValueError, OSError) as exc:
            self._record_error(f"task {reopened['identity'].task_id} retry is being watched: {exc}")
            self.wakeup()
            return reopened
        if inspection.terminal is not None:
            return self._resolve_indeterminate(binding, reopened, lease, inspection.terminal)
        if inspection.status == "cancelled":
            return self._fenced(
                state.resolve_indeterminate_cancellation, binding, reopened, lease,
                cancel_id=f"remote-cancel:{reopened['execution_generation']}")
        self.wakeup()
        return reopened

    def _remote(self, task: Mapping[str, Any]) -> bool:
        """Whether *task*'s member admits on another gateway, which may hold an attempt this one
        lost track of: its recovery replays that exact generation, never a new one."""
        return self.remote_member is not None and bool(
            self.remote_member(task["identity"].room_id, _member_id(task)))

    def _defer_unconfirmed_stop(
        self, binding: HostedRoomBinding, task: Mapping[str, Any], lease: DriverLease) -> bool:
        """A member on another gateway that has not confirmed a Stop within the deferral window may
        stay unreachable: release the room's queue. The turn is deferred, never reported cancelled,
        since its run may still be going there."""
        if (not self._served_elsewhere(binding, task)
                or self.clock() < float(task.get("updated_at") or 0) + self.indeterminate_defer_seconds):
            return False
        # A Stop probe that timed out can outlast the lease this commits under.
        lease = self._ensure_lease(binding)
        self._publish(binding, self._fenced(
            state.defer_unconfirmed_stop, None, task, lease, reason="member_unavailable"))
        return True

    def deferred_stop_confirmed(self, room_id: str, task: Mapping[str, Any]) -> bool:
        """Whether a deferred turn of a member on this gateway may be cancelled: always when this
        process serves it. A turn deferred behind another profile's daemon's unconfirmed Stop may
        still be running there, so that daemon must confirm it is not; unreachable keeps the turn.
        Either way, a turn a restart lost still heads its member session as an unknown admission
        that blocks every later turn of that bot, so it is resolved here first (``_stop_outcome``);
        a captured answer it held is published instead of cancelling the turn."""
        binding = self._binding_for_room(room_id)
        if binding is None:
            return False
        elsewhere = self._served_elsewhere(binding, task)
        try:
            transport, profile, session_id = self._open_session(binding, task)
            if session_id is None:
                # This process: no session, nothing runs. Another daemon: it answered the same.
                return transport is not None
            outcome = self._stop_outcome(binding, task)
            if not elsewhere and not isinstance(outcome, _TerminalReceipt):
                # Nothing here runs a deferred turn, so Stop may cancel it once its exact attempt is
                # resolved: a captured answer is published, never cancelled; while the attempt still
                # heads the member session it blocks the bot's later turns.
                outcome = self.resolve_lost_attempt(binding, task)
            elif outcome is True and transport is not None and profile is not None:
                # The other daemon confirmed nothing runs, but an earlier Discard may have committed
                # the attempt's captured answer with its reply lost: publish that, never cancel it.
                outcome = self._terminal_from_history(transport, profile, session_id, task) or True
        except Exception as exc:  # health: allow BLE001 -- unresolved: the turn stays deferred and Stop retries
            self._record_error(f"stop of deferred task {task['identity'].task_id} is unconfirmed: {exc}")
            return False
        if isinstance(outcome, _TerminalReceipt):
            lease = self._ensure_lease(binding)
            self._resolve_indeterminate(
                binding, self._fenced(state.reopen_deferred_task, None, task, lease), lease, outcome)
            return False
        return outcome is True

    def _attempt_heads_session(self, binding: HostedRoomBinding, task: Mapping[str, Any]) -> bool:
        """Whether *task*'s exact attempt still heads its member session, lost or running."""
        transport, profile, session_id = self._open_session(binding, task)
        if transport is None or profile is None or session_id is None:
            return False
        info = transport.info(**_session_kw(profile, session_id))
        generation = info.get("execution_generation")
        return (info.get("task_id") == task["identity"].task_id and type(generation) is int
                and generation == int(task["execution_generation"])
                and (info.get("status") == "unknown" or _info_active(info)))

    def resolve_lost_attempt(
        self, binding: HostedRoomBinding, task: Mapping[str, Any]
    ) -> _TerminalReceipt | bool:
        """Resolve what a restart left of *task*'s exact attempt in its own member session, before
        Stop or Retry acts on the deferred turn. Returns the attempt's receipt when it has a captured
        answer (also when an earlier Discard committed it and only its reply was lost), True when
        nothing of the attempt heads the session, False while it still does. Errors raise.
        Owners without Discard (the in-process server RPC) hold no such attempt: True."""
        if not callable(getattr(self._transport_for(binding, task), "discard", None)):
            return True
        transport, profile, session_id = self._open_session(binding, task)
        if transport is None or profile is None or session_id is None:
            return True
        info = transport.info(**_session_kw(profile, session_id))
        if info.get("status") == "unknown":
            lost = self._discard_unknown_stop(transport, profile, session_id, task, info)
            if isinstance(lost, _TerminalReceipt):
                return lost
            if lost is not True and self._attempt_heads_session(binding, task):
                return False
        receipt = self._terminal_from_history(transport, profile, session_id, task)
        return receipt if receipt is not None else not self._attempt_heads_session(binding, task)

    def settle_lost_attempt_for_retry(
        self, binding: HostedRoomBinding, task: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        """Before a local deferred turn runs again: a captured answer of its lost attempt settles the
        turn (returned) instead of a second run. Raises while that attempt cannot be resolved, so
        Retry never runs an answered turn twice; None when Retry may requeue."""
        outcome = self.resolve_lost_attempt(binding, task)
        if outcome is False:
            raise InvalidTaskTransitionError("the lost attempt is still being resolved; retry shortly")
        if isinstance(outcome, _TerminalReceipt):
            lease = self._ensure_lease(binding)
            return self._resolve_indeterminate(
                binding, self._fenced(state.reopen_deferred_task, None, task, lease), lease, outcome)
        return None
        transport, profile, session_id = self._open_session(binding, task)
        if transport is None or profile is None or session_id is None:
            return None
        info = transport.info(**_session_kw(profile, session_id))
        if info.get("status") != "unknown":
            return None
        lost = self._discard_unknown_stop(transport, profile, session_id, task, info)
        if isinstance(lost, _TerminalReceipt):
            return self._resolve_indeterminate(
                binding, self._fenced(state.reopen_deferred_task, None, task, lease), lease, lost)
        if lost is not True and self._attempt_heads_session(binding, task):
            raise InvalidTaskTransitionError("the lost attempt is still being resolved; retry shortly")
        return None

    def _served_elsewhere(self, binding: HostedRoomBinding, task: Mapping[str, Any]) -> bool:
        """Whether another process serves this member, which can go away without taking this one."""
        if self._remote(task):
            return True
        try:
            return bool(getattr(self._transport_for(binding, task), "served_elsewhere", False))
        except Exception:  # health: allow BLE001 -- a member whose route is gone is not served here
            return True

    def _publish(self, binding: HostedRoomBinding, task: dict[str, Any]) -> dict[str, Any]:
        if self.publish_terminal is not None:
            self.publish_terminal(binding, task)
        return task

    def _set_blocked(self, room_id: str, blocked: bool) -> None:
        with self._status_lock:
            (self._blocked_rooms.add if blocked else self._blocked_rooms.discard)(room_id)

    def _fenced(
        self, op: Callable[..., dict[str, Any]], binding: HostedRoomBinding | None,
        task: Mapping[str, Any], lease: DriverLease, *, publish: bool = True, **extra: Any,
    ) -> dict[str, Any]:
        """Run one lease-fenced state transition on ``task``; ``extra`` may override fences."""
        kwargs = {**_fences(task), "clock": self.clock, **extra}
        result = op(self.store, task["identity"], lease, placement=self.placement, **kwargs)
        return self._publish(binding, result) if publish and binding is not None else result

    def _requeue(
        self, requeue: Callable[..., dict[str, Any]], task: Mapping[str, Any],
        lease: DriverLease, room_id: str) -> dict[str, Any]:
        retried = self._fenced(requeue, None, task, lease)
        # Only a successful requeue replaces the attempt. A refused Retry or peer recovery
        # still owns its original generation and must keep accepting that run's progress.
        if self.retire_task_progress is not None:
            self.retire_task_progress(room_id, task["identity"].task_id, int(task["execution_generation"]))
        self._set_blocked(room_id, False)
        self.wakeup()
        return retried

    def _complete_cancel(
        self, task: Mapping[str, Any], *, cancel_id: str | None = None) -> dict[str, Any]:
        return state.complete_task_cancel(
            self.store, task["identity"], placement=self.placement, clock=self.clock,
            cancel_id=task["cancel_id"] if cancel_id is None else cancel_id,
            expected_cancel_generation=task["cancel_generation"])

    def _resolve_indeterminate(
        self, binding: HostedRoomBinding, task: Mapping[str, Any], lease: DriverLease,
        terminal: _TerminalReceipt, *, publish: bool = True) -> dict[str, Any]:
        return self._fenced(
            state.resolve_indeterminate_task, binding, task, lease, publish=publish,
            **asdict(terminal))

    def _finish_stop(
        self, binding: HostedRoomBinding, task: Mapping[str, Any], lease: DriverLease
    ) -> bool:
        """Terminalize a stopping task from its receipt or an acknowledged interrupt."""
        try:
            if self._settle_stopping_completion(binding, task, lease):
                return True
        except DriverStateError:
            raise
        except Exception as exc:  # health: allow BLE001 -- a member whose history fails can still take the interrupt
            self._record_error(_STOP_PENDING.format(exc=exc))
        acknowledged = self._stop_or_settle(binding, task, lease)
        if acknowledged:
            self._complete_acknowledged_stop(binding, task, lease)
        return acknowledged is not False

    def _stop_or_settle(
        self, binding: HostedRoomBinding, task: Mapping[str, Any], lease: state.DriverLease
    ) -> bool | None:
        """True when the member acknowledged the Stop. None when resolving the lost attempt
        committed its own retained answer instead: that receipt is settled (and published)
        here, never reported cancelled. False while the Stop is unacknowledged."""
        outcome = self._stop_outcome(binding, task)
        if isinstance(outcome, _TerminalReceipt):
            self._fenced(state.settle_stopping_task, binding, task, lease, **asdict(outcome))
            return None
        return outcome

    def _resume_exact(
        self, transport: InternalSessionRPC, room_id: str, profile: str) -> str | None:
        """Resume the canonical room session and return its runtime id (None when absent).

        Probes must use the returned id, not the stored one: resume may hand back another.
        """
        session = self._resolve_or_create(transport, profile, room_id, create=False)
        return None if session is None else _session_id(session)

    def _open_session(
        self, binding: HostedRoomBinding, task: Mapping[str, Any], *, peer_only: bool = False
    ) -> tuple[InternalSessionRPC | None, str | None, str | None]:
        """Return ``(transport, profile, resumed session id)``; no id when the transport is
        missing (or local under ``peer_only``) or the session is absent."""
        transport = self._transport_for(binding, task)
        if transport is None or (peer_only and transport is self.rpc):
            return transport, None, None
        profile = task["payload"]["target_profile"]
        return transport, profile, self._resume_exact(transport, binding.room_id, profile)

    @staticmethod
    def _terminal_from_history(
        transport: InternalSessionRPC, profile: str, session_id: str, task: Mapping[str, Any]
    ) -> _TerminalReceipt | None:
        """The attempt's own receipt. A transport that keeps receipts apart from the transcript is asked for
        that one: this runs several times a second while a turn runs, and the member's history only grows. One served
        by another gateway may run an older version, which ignores the question and leaves old receipts out: it is
        asked for the history."""
        identity, generation = task["identity"], int(task["execution_generation"])
        results = getattr(transport, "results", None)
        if results is None or getattr(transport, "served_elsewhere", False):
            rows = transport.history(**_session_kw(profile, session_id))
        else:
            rows = [{**receipt, "role": "assistant", "content": receipt["text"]} for receipt in results(
                **_session_kw(profile, session_id), attempt=[asdict(identity), generation])]
        return _find_terminal_receipt(rows, identity, generation)

    def _peer_stop_acknowledged(self, binding: HostedRoomBinding, task: Mapping[str, Any]) -> bool:
        """Probe a peer's exact durable terminal Stop receipt before reading history."""
        transport, profile, session_id = self._open_session(binding, task, peer_only=True)
        if session_id is None:
            return False
        info = transport.info(**_session_kw(profile, session_id))
        return (
            not _info_active(info)
            and str(info.get("status") or "") in _STOP_ACK_STATUSES
            and str(info.get("task_id") or "") == task["identity"].task_id
            and int(info.get("execution_generation") or 0) == int(task["execution_generation"]))

    def _interrupt_stopping_task(self, binding: HostedRoomBinding, task: Mapping[str, Any]) -> bool:
        return self._stop_outcome(binding, task) is True

    def _stop_outcome(
        self, binding: HostedRoomBinding, task: Mapping[str, Any]) -> bool | _TerminalReceipt:
        transport, profile, session_id = self._open_session(binding, task)
        if transport is None or profile is None or session_id is None:
            # A local turn cannot survive without its canonical session, so an authoritative
            # absence is a safe Stop acknowledgement (errors raise); a peer stays uncertain.
            return transport is not None and transport is self.rpc
        info = transport.info(**_session_kw(profile, session_id))
        if (info.get("status") == "unknown" and task["status"] in {"stopping", "deferred"}
                and callable(getattr(transport, "discard", None))):
            return self._discard_unknown_stop(transport, profile, session_id, task, info)
        if not _info_active(info):
            # An inactive exact session cannot keep executing, and after a restart its
            # process-local task marker is absent. A Discard may have committed the attempt's
            # answer since history was last read: read it again, so that answer is settled rather
            # than cancelled (a failed read raises, and the Stop stays pending).
            return self._terminal_from_history(transport, profile, session_id, task) or True
        if not _info_is_active_for(info, task["identity"], require_exact=True):
            return self._interrupt_stale_admission(transport, binding, profile, session_id, info)
        result = transport.interrupt(
            **_session_kw(profile, session_id), expected_task_id=task["identity"].task_id)
        return result is not None and (
            result.get("interrupted") is True
            or str(result.get("status") or "") in _STOP_ACK_STATUSES)

    @staticmethod
    def _discard_unknown_stop(transport, profile, session_id, task, info) -> bool | _TerminalReceipt:
        """A persisted Stop resolves only its exact lost canonical attempt, not another head.
        Resolution commits a retained captured answer as that attempt's own receipt."""
        generation = int(task["execution_generation"])
        discard = transport.discard
        if (_info_active(info) or info.get("task_id") != task["identity"].task_id
                or type(info.get("execution_generation")) is not int
                or info["execution_generation"] != generation):
            return False
        result = discard(**_session_kw(profile, session_id),
                         expected_task_id=task["identity"].task_id, execution_generation=generation)
        if not (result and result.get("discarded") is True
                and result.get("task_id") == task["identity"].task_id
                and type(result.get("execution_generation")) is int
                and result["execution_generation"] == generation):
            return False
        return discarded_receipt(result, task) or result.get("status") == "cancelled"

    def _interrupt_stale_admission(
        self, transport: InternalSessionRPC, binding: HostedRoomBinding, profile: str,
        session_id: str, info: Mapping[str, Any]) -> bool:
        """Clear a session turn still held by a driver task with no live attempt.

        A member turn can outlive its driver task (a deferred task whose approval never
        arrived, for example), so ``info`` stays active under that stale identity and
        every exact-stop retry would refuse to act on it forever. Interrupt that stale
        turn by its own id — both sides match on the exact task id — and keep this stop
        pending; the next retry sees the exact identity (or an inactive session) and
        finishes. Turns of live attempts and unknown identities stay untouched.
        """
        stale_task_id = str(info.get("task_id") or "")
        if not stale_task_id:
            return False
        live_ids = {
            t["identity"].task_id
            for status in ("running", "indeterminate") for t in self._tasks(binding, status)}
        if stale_task_id in live_ids:
            return False
        stale = next((t for t in self._tasks(binding, None) if t["identity"].task_id == stale_task_id), None)
        # A peer member's deferred attempt is kept on purpose: its Retry recovers that same run.
        if stale is None or self._remote(stale):
            return False
        with suppress(RuntimeError, OSError, ValueError):
            transport.interrupt(
                **_session_kw(profile, session_id), expected_task_id=stale_task_id)
        return False

    def _settle_stopping_completion(
        self, binding: HostedRoomBinding, task: Mapping[str, Any], lease: DriverLease
    ) -> bool:
        """Publish a terminal receipt that arrived before Stop was acknowledged."""
        transport, profile, session_id = self._open_session(binding, task)
        if session_id is None:
            return False
        receipt = self._terminal_from_history(transport, profile, session_id, task)
        if receipt is None:
            return False
        self._fenced(state.settle_stopping_task, binding, task, lease, **asdict(receipt))
        return True

    def _report_pending_action(
        self, task: Mapping[str, Any], *, session_id: str, info: Mapping[str, Any]) -> None:
        if self.task_progress is not None:
            # The member's current tool rides the same info poll as its pending approval.
            self.task_progress(
                task["identity"].room_id, task["identity"].task_id, int(task["execution_generation"]), info)
        if self.pending_action is None:
            return
        approval, action = info.get("pending_approval") or info.get("approval"), None
        if isinstance(approval, Mapping):
            choices = [c for c in approval.get("choices") or () if c in {"once", "deny"}]
            safe_approval = {**approval, "choices": choices or ["once", "deny"]}
            action = {
                "kind": "approval", "task_id": task["identity"].task_id,
                "execution_generation": int(task["execution_generation"]),
                "run_id": info.get("run_id"), "session_id": session_id,
                "request_id": safe_approval.get("request_id"), "approval": safe_approval}
        self.pending_action(task["identity"].room_id, _member_id(task), action)

    def _retry_stopping_tasks(self, binding: HostedRoomBinding, lease: DriverLease) -> bool:
        pending = False
        for task in self._tasks(binding, "stopping"):
            try:
                lease = self._renew_lease_if_needed(lease)
                if self._peer_stop_acknowledged(binding, task):
                    self._complete_cancel(task)
                    continue
                if self._finish_stop(binding, task, lease):
                    continue
            except Exception as exc:
                self._record_error(_STOP_PENDING.format(exc=exc))
            if not self._defer_unconfirmed_stop(binding, task, lease):
                if task["payload"].get("parallel_members"):
                    pending = True
                    continue  # An unavailable peer must not postpone its siblings' requested stops.
                return True
        return pending

    # ------------------------------------------------------------------ scheduling
    def _worker_loop(self) -> None:
        try:
            delay = self.poll_interval_seconds
            while not self._stop.is_set():
                # Clear before work so a write racing the cycle forces a follow-up pass.
                self._wake.clear()
                self._idle_tick = False
                try:
                    self._run_cycle()
                except Exception as exc:  # keep independent rooms serviceable
                    self._record_error(f"worker cycle failed: {exc}")
                if self.maintain is not None:
                    try:
                        if self.maintain():  # work still owed on the base cadence: not an idle pass
                            self._idle_tick = False
                    except Exception as exc:  # health: allow BLE001 -- recorded; the next cycle retries
                        self._record_error(f"worker maintenance failed: {exc}")
                with self._status_lock:
                    self._cycles += 1
                # An empty pass owned no room, and rooms only appear through this service's
                # own writes (which wakeup()) or an out-of-process write it must eventually
                # notice: back the recheck off toward the idle ceiling instead of re-reading
                # the store every poll on profiles that host nothing (#143256).
                # A pass that found rooms (or failed) waits the base interval, whatever the idle
                # streak before it reached; a wakeup ends the streak.
                delay = delay if self._idle_tick else self.poll_interval_seconds
                woke = self._wake.wait(delay)
                delay = (min(delay * 2.0, self.idle_poll_backoff_max_seconds) if self._idle_tick and not woke
                         else self.poll_interval_seconds)
        finally:
            while True:
                with self._status_lock:
                    room_threads = tuple(t for t in self._room_threads.values() if t.is_alive())
                if not room_threads:
                    break
                for room_thread in room_threads:
                    room_thread.join(self.active_poll_interval_seconds)
            self._release_idle_leases()

    def _run_cycle(self) -> None:
        with self._status_lock:
            supervisor = self._thread
        if threading.current_thread() is not supervisor:
            for binding in tuple(self._rooms_provider()):
                if self._stop.is_set():
                    return
                self._run_room_once(binding)
            return
        with self._status_lock:
            self._room_threads = {
                room_id: t for room_id, t in self._room_threads.items() if t.is_alive()}
            available = self.max_concurrent_rooms - len(self._room_threads)
            active_rooms = set(self._room_threads)
        if available <= 0:
            return
        bindings = tuple(self._rooms_provider())
        if not bindings:
            self._idle_tick = True
            return
        start = self._room_schedule_cursor % len(bindings)
        self._room_schedule_cursor = (start + 1) % len(bindings)
        rotated: Sequence[HostedRoomBinding] = bindings[start:] + bindings[:start]
        for binding in rotated if self.due_rooms is None else self.due_rooms(rotated):
            if self._stop.is_set() or available <= 0:
                return
            if binding.room_id in active_rooms:
                continue
            room_thread = threading.Thread(
                target=self._run_room_once, args=(binding,),
                name=f"hosted-room-{binding.room_id[:24]}", daemon=True)
            with self._status_lock:
                self._room_threads[binding.room_id] = room_thread
            active_rooms.add(binding.room_id)
            available -= 1
            room_thread.start()

    def _run_room_once(self, binding: HostedRoomBinding) -> None:
        try:
            self._process_room(binding)
        except LeaseHeldError:
            pass
        except Exception as exc:
            if isinstance(exc, (RoomUnavailableError, StaleLeaseError)):
                self._drop_lease(binding.room_id)
                self._set_blocked(binding.room_id, False)
            self._record_error(f"room {binding.room_id}: {exc}")
        finally:
            with self._status_lock:
                if self._room_threads.get(binding.room_id) is threading.current_thread():
                    self._room_threads.pop(binding.room_id, None)
                should_wake = binding.room_id in self._rooms_needing_reschedule
                self._rooms_needing_reschedule.discard(binding.room_id)
            if should_wake:
                self.wakeup()

    def _process_room(self, binding: HostedRoomBinding) -> None:
        # A persisted Stop must recover before historical publication/checkpoint
        # work. Otherwise a slow preparation can indefinitely delay cancellation.
        if self._tasks(binding, "stopping"):
            lease = self._ensure_lease(binding)
            if self._retry_stopping_tasks(binding, lease):
                self._set_blocked(binding.room_id, True)
                return
            self._set_blocked(binding.room_id, False)
        if self.prepare_room is not None:
            self.prepare_room(binding)
        self._inspect_abandoned_attempts(binding)
        deferred_until = self._ambiguous_rooms.get(binding.room_id)
        if deferred_until is not None:
            if self._tasks(binding, "running") and self.clock() < deferred_until:
                return
            self._ambiguous_rooms.pop(binding.room_id, None)
        lease = self._ensure_lease(binding)
        if (lease.room_id, lease.lease_generation) not in self._recovered_leases:
            state.recover_room(self.store, lease, placement=self.placement, clock=self.clock)
            self._recovered_leases.add((lease.room_id, lease.lease_generation))
        if self._retry_stopping_tasks(binding, lease):
            self._set_blocked(binding.room_id, True)
            return
        waiting = self._reconcile_indeterminate(binding, lease)
        if not waiting:
            self._retry_deferred_tasks(binding, lease)
        queued = self._tasks(binding, "queued")
        if queued and queued[0]["payload"].get("parallel_members"):
            unresolved = self._tasks(binding, "indeterminate") if waiting else ()
            parallel.execute(self, binding, lease, queued, unresolved)
            return
        if waiting:
            return
        for task in queued:
            if task["payload"].get("parallel_members"):
                self.wakeup()
                return
            retry = self._unavailable_route_retries.get(
                (task["identity"].room_id, _member_id(task)))
            if self._stop.is_set() or (
                    retry is not None and self.clock() < retry["next_attempt_at"]):
                return
            if self._held_for_offline_member(binding, task, lease):
                return
            lease = self._renew_lease_if_needed(lease)
            attempt = state.start_task(
                self.store, task["identity"], lease, placement=self.placement,
                expected_cancel_generation=task["cancel_generation"], clock=self.clock)
            self._execute_attempt(binding, task, attempt)
            current = state.get_task(self.store, task["identity"], placement=self.placement)
            if current["status"] not in TERMINAL_STATUSES:
                return

    def _defer_unavailable_route(self, task: Mapping[str, Any]) -> float:
        key = (task["identity"].room_id, _member_id(task))
        previous = self._unavailable_route_retries.get(key)
        lo, hi = self.unavailable_retry_min_seconds, self.unavailable_retry_max_seconds
        delay = lo if previous is None else min(hi, max(lo, previous["delay"] * 2))
        self._unavailable_route_retries[key] = {
            "delay": delay, "next_attempt_at": self.clock() + delay}
        return delay

    # ------------------------------------------------------------------ leases
    def _ensure_lease(self, binding: HostedRoomBinding) -> DriverLease:
        with self._status_lock:
            current = self._leases.get(binding.room_id)
        if current is not None:
            try:
                return self._renew_lease_if_needed(current)
            except StaleLeaseError:
                self._drop_lease(binding.room_id)
        lease = state.acquire_lease(
            self.store, placement=self.placement, room_id=binding.room_id, gateway_id=binding.gateway_id,
            authority_epoch=binding.authority_epoch, process_generation=self.process_generation,
            ttl_seconds=self.lease_ttl_seconds, clock=self.clock)
        lease = self._cache_lease(lease)
        with self._status_lock:
            self._recovered_leases = {k for k in self._recovered_leases if k[0] != binding.room_id}
        return lease

    def _cache_lease(self, lease: DriverLease) -> DriverLease:
        """Cache ``lease`` unless the cache already holds a later expiry of the same generation.

        A LeaseKeeper thread and the turn's thread renew concurrently and commit in either order;
        a stale write would let ``_mark_ambiguous`` defer to an expiry the row has outlived, and
        the next scan would then renew that generation in place instead of recovering the room.
        """
        with self._status_lock:
            known = self._leases.get(lease.room_id)
            if (known is not None and (known.process_generation, known.lease_generation)
                    == (lease.process_generation, lease.lease_generation)
                    and known.expires_at >= lease.expires_at):
                return known
            self._leases[lease.room_id] = lease
            return lease

    def _renew_lease_if_needed(
        self, lease: DriverLease, *, force: bool = False) -> DriverLease:
        with self._status_lock:
            known = self._leases.get(lease.room_id)
        if (known is not None and known.lease_generation == lease.lease_generation
                and known.expires_at > lease.expires_at):
            lease = known  # a LeaseKeeper renewed this generation since the caller's copy
        if not force and self.clock() < lease.expires_at - (self.lease_ttl_seconds / 2):
            return lease
        return self._cache_lease(state.renew_lease(
            self.store, lease, placement=self.placement, ttl_seconds=self.lease_ttl_seconds, clock=self.clock))

    def _drop_lease(self, room_id: str) -> None:
        with self._status_lock:
            self._leases.pop(room_id, None)

    def _release_idle_leases(self) -> None:
        for room_id, lease in tuple(self._leases.items()):
            with suppress(DriverStateError):
                state.release_lease(self.store, lease, placement=self.placement, clock=self.clock)
                self._drop_lease(room_id)

    # ------------------------------------------------------------------ attempt execution
    def _execute_attempt(
        self, binding: HostedRoomBinding, task: Mapping[str, Any], attempt: TaskAttempt
    ) -> None:
        profile, submit_attempted = task["payload"]["target_profile"], False
        attachments = task["payload"].get("attachments")
        with self._status_lock:
            self._current_tasks[(attempt.identity, attempt.execution_generation)] = attempt.identity
        try:
            # Inside the try: a member whose destination is gone (an unserved bot) fails its own
            # turn before submit instead of leaving the task running and the room wedged.
            transport = self._transport_for(binding, task)
            if attachments and not getattr(transport, "accepts_attachments", False):
                # A route that cannot carry the files would answer without them, and a
                # retry cannot change the route: settle a proven failure before submit.
                raise AttachmentsUnsupportedError(
                    "attachments_unsupported_on_route: this member's route cannot carry "
                    "attached files")
            # The profile lock can be held by another turn for up to `turn_wait_seconds`, past the
            # lease ttl, and an expired lease cannot be renewed: keep it alive through the wait
            # and the whole turn, and fence before submit if a renewal proved it lost.
            with LeaseKeeper(
                    attempt.lease, lambda lease: self._renew_lease_if_needed(lease, force=True),
                    interval=self.lease_ttl_seconds / 3) as keeper, self.turn_lock(parallel.lock_target(profile, task, transport)):
                keeper.renew_now()
                session = self._resolve_or_create(transport, profile, binding.room_id)
                # A submit should fail before admission or return after it; an unexpected
                # exception at that boundary is ambiguous, never a proven failure.
                submit_attempted, session_id = True, _session_id(session)
                deadline_monotonic = time.monotonic() + self.turn_timeout_seconds
                transport.submit(
                    **_session_kw(profile, session_id), prompt=task["payload"]["prompt"],
                    task=attempt.identity, execution_generation=attempt.execution_generation,
                    attachments=attachments,
                    member_id=_member_id(task),
                    **({"room_followup": task["payload"]["room_followup"]} if "room_followup" in task["payload"] else {}),
                    on_terminal=lambda receipt: self._on_terminal(binding, attempt, receipt))
                self._unavailable_route_retries.pop(
                    (task["identity"].room_id, _member_id(task)), None)
                receipt = self._wait_for_terminal(
                    binding, profile=profile, session_id=session_id, attempt=attempt,
                    transport=transport, deadline_monotonic=deadline_monotonic)
                if receipt is None:
                    return
                state.settle_task(self.store, attempt, placement=self.placement, **asdict(receipt), clock=self.clock)
        except (StaleLeaseError, StaleTaskError) as exc:
            self._drop_lease(binding.room_id)
            self._record_task_error(attempt, f"fenced: {exc}")
        except Exception as exc:
            # Exceptions may contain prompt text or credentials. Persist only a fixed
            # reason, not the free-form messages retained in the in-memory status.
            reason = 'request_too_large' if getattr(exc, 'reason', None) == 'request_too_large' else 'attempt_failed'
            logger.warning('hosted room task %s: %s', attempt.identity.task_id, reason)
            if getattr(exc, "refused_before_submit", False):
                # File preparation refused work that never started; no retry can change it.
                self._settle_failure_if_current(attempt, exc)
            elif (submit_attempted and not bool(getattr(exc, "ambiguous", False))
                    and bool(getattr(exc, "not_admitted", False))):
                try:
                    state.requeue_not_admitted_task(self.store, attempt, placement=self.placement, clock=self.clock)
                except (StaleLeaseError, StaleTaskError) as fence_exc:
                    self._mark_ambiguous(binding, attempt, parallel=bool(task["payload"].get("parallel_members")))
                    self._record_task_error(
                        attempt, f"not-admitted proof lost its fence: {fence_exc}")
                else:
                    delay = self._defer_unavailable_route(task)
                    self._record_task_error(
                        attempt, f"was not admitted; queued for retry in {delay:g}s")
            elif submit_attempted:
                self._mark_ambiguous(binding, attempt, parallel=bool(task["payload"].get("parallel_members")))
                self._record_task_error(attempt, f"observation failed after submit: {exc}")
            else:
                self._settle_failure_if_current(attempt, exc)
        finally:
            with self._status_lock:
                self._current_tasks.pop((attempt.identity, attempt.execution_generation), None)
                # The task may have published a reply or exposed the next turn while this
                # thread held its slot: schedule exactly one follow-up after it leaves
                # (idle room scans never set this marker).
                self._rooms_needing_reschedule.add(binding.room_id)

    def _mark_ambiguous(self, binding: HostedRoomBinding, attempt: TaskAttempt, *, parallel=False) -> None:
        if parallel:
            # Its siblings may still need the room lease: retire only the attempt whose response was lost.
            with suppress(StaleLeaseError, StaleTaskError):
                state.mark_attempt_indeterminate(self.store, attempt, self._ensure_lease(binding),
                                                 placement=self.placement, clock=self.clock)
            return
        # Wait out the lease as last renewed (a LeaseKeeper may have extended it), so the room is
        # reclaimed under a new generation and recovery inspects the ambiguous attempt.
        with self._status_lock:
            known = self._leases.pop(binding.room_id, None)
        expires_at = attempt.lease.expires_at
        if known is not None and known.lease_generation == attempt.lease.lease_generation:
            expires_at = max(expires_at, known.expires_at)
        self._ambiguous_rooms[binding.room_id] = expires_at

    def _on_terminal(
        self, binding: HostedRoomBinding, attempt: TaskAttempt, receipt: Mapping[str, Any]
    ) -> None:
        """Durably commit one in-process terminal receipt for ``attempt``."""
        status = receipt.get("status")
        if status == "cancelled":
            self.wakeup()
            return
        terminal = _receipt_from(receipt, attempt.identity, attempt.execution_generation)
        try:
            self._publish(
                binding,
                state.settle_task(
                    self.store, attempt, placement=self.placement, **asdict(terminal), clock=self.clock,
                    allow_expired_lease=True))
        except (StaleLeaseError, StaleTaskError):
            # Cancellation, disband, or authority transfer can win the durable race, and then the
            # model result is discarded; an exact attempt in recovery still takes its reply.
            try:
                current = state.get_task(self.store, attempt.identity, placement=self.placement)
                if current["status"] == "stopping":
                    self._fenced(
                        state.settle_stopping_task, binding, current, attempt.lease,
                        **asdict(terminal),
                        expected_execution_generation=attempt.execution_generation)
                elif (current["status"] == "indeterminate"
                      and current["execution_generation"] == attempt.execution_generation
                      and current["cancel_generation"] == attempt.cancel_generation):
                    self._resolve_indeterminate(
                        binding, current, self._ensure_lease(binding), terminal)
                    self._inspected_indeterminate_attempts.discard((
                        binding.room_id, attempt.identity.task_id, attempt.execution_generation))
            except (StaleLeaseError, StaleTaskError, RoomUnavailableError):
                pass
            except Exception:
                logger.exception("task %s terminal reconciliation failed", attempt.identity.task_id)
        except DriverStateError as exc:
            # A malformed receipt must not escape the callback and hold the profile lock.
            self._settle_failure_if_current(
                attempt, RuntimeError(f"terminal result could not be committed: {exc}"))
        finally:
            self.wakeup()

    def _wait_for_terminal(
        self, binding: HostedRoomBinding, *, profile: str, session_id: str,
        attempt: TaskAttempt, transport: InternalSessionRPC, deadline_monotonic: float,
    ) -> _TerminalReceipt | None:
        lease = attempt.lease
        observation_failed_at = None
        # Sleep at most a quarter lease ttl: `_renew_lease_if_needed` must get a chance to act
        # inside its ttl/2 renewal window however the configured cadence compares to the ttl.
        wait_cap = min(self.active_poll_interval_seconds, self.lease_ttl_seconds / 4)
        while not self._stop.is_set():
            task = state.get_task(self.store, attempt.identity, placement=self.placement)
            if task["status"] in TERMINAL_STATUSES:
                return None
            if task["status"] == "stopping":
                try:
                    lease = self._renew_lease_if_needed(lease)
                    if self._finish_stop(binding, task, lease):
                        return None
                except StaleLeaseError:
                    raise  # the room's scan keeps this Stop going under a new lease
                except Exception as exc:
                    self._record_error(_STOP_PENDING.format(exc=exc))
                    if observation_failed_at is None:
                        observation_failed_at = self.clock()
                    if self.clock() - observation_failed_at >= self.lease_ttl_seconds:
                        return None  # the room's scan keeps this Stop going, without the profile lock
                if self._defer_unconfirmed_stop(binding, task, lease):
                    return None
                self._wake.wait(wait_cap)
                self._wake.clear()
                continue
            if time.monotonic() >= deadline_monotonic:
                self._expire_attempt_deadline(binding, task, lease)
                return None
            lease = self._renew_lease_if_needed(lease)
            try:
                receipt = self._terminal_from_history(transport, profile, session_id, task)
                if receipt is not None:
                    return receipt
                info = transport.info(**_session_kw(profile, session_id))
                self._report_pending_action(task, session_id=session_id, info=info)
            except DriverStateError:
                raise
            except Exception as exc:
                if getattr(exc, "not_admitted", False) or getattr(exc, "refused_before_submit", False):
                    raise
                self._record_task_error(attempt, f"observation failed after submit: {exc}")
                if observation_failed_at is None:
                    observation_failed_at = self.clock()
                if self.clock() - observation_failed_at >= self.lease_ttl_seconds:
                    state.mark_attempt_indeterminate(self.store, attempt, lease, placement=self.placement, clock=self.clock)
                    return None
            else:
                observation_failed_at = None
            remaining = max(0.0, deadline_monotonic - time.monotonic())
            self._wake.wait(min(wait_cap, remaining))
            self._wake.clear()
        return None

    def _complete_acknowledged_stop(
        self, binding: HostedRoomBinding, task: Mapping[str, Any], lease: DriverLease
    ) -> dict[str, Any]:
        """Terminalize an acknowledged Stop: deadline stops publish an explicit failure."""
        if not str(task.get("cancel_id") or "").startswith("deadline:"):
            return self._complete_cancel(task)
        return self._fenced(
            state.settle_stopping_task, binding, task, lease,
            settlement_id=f"deadline:{int(task['execution_generation'])}", status="failed",
            result={
                "error": "This Group Chat turn exceeded its configured time limit and was stopped.",
                "reason_code": "turn_deadline_exceeded",
                "timeout_seconds": self.turn_timeout_seconds})

    def _expire_attempt_deadline(
        self, binding: HostedRoomBinding, task: Mapping[str, Any], lease: DriverLease
    ) -> None:
        """Fence, stop, and terminalize one exact attempt at its deadline."""
        if task["status"] in {"running", "indeterminate"}:
            task = state.begin_task_cancel(
                self.store, task["identity"], placement=self.placement, clock=self.clock,
                cancel_id=f"deadline:{int(task['execution_generation'])}",
                expected_cancel_generation=int(task["cancel_generation"]))
        elif task["status"] != "stopping":
            return
        # A user Stop that won the race keeps its own cancellation semantics.
        if not str(task.get("cancel_id") or "").startswith("deadline:"):
            return
        lease = self._renew_lease_if_needed(lease, force=True)
        if not self._finish_stop(binding, task, lease):
            self._record_error(
                f"task {task['identity'].task_id} exceeded its deadline; stop remains pending")

    # ------------------------------------------------------------------ recovery
    def _inspect_abandoned_attempts(self, binding: HostedRoomBinding) -> None:
        for task in self._tasks(binding, "running"):
            if task["run_process_generation"] == self.process_generation:
                continue
            inspection = (
                self._inspect_local_recovery_session(task)
                if self._transport_for(binding, task) is self.rpc
                else self._inspect_recovery_session(binding, task))
            if inspection.terminal is not None:
                self._harvest_previous_attempt(binding, task, inspection.terminal)
            elif inspection.active and not task["payload"].get("parallel_members"):
                # The prior session still owns the turn: no lease contention, no duplicate prompt.
                raise LeaseHeldError("recovered session turn is still active")

    def _inspect_session(
        self, transport: InternalSessionRPC, task: Mapping[str, Any], session_id: str,
        *, read_history: bool) -> _RecoveryInspection:
        """Probe one resolved session: optional terminal receipt from history, then live info."""
        profile = task["payload"]["target_profile"]
        receipt = history_error = None
        if read_history:
            try:
                receipt = self._terminal_from_history(transport, profile, session_id, task)
            except Exception as exc:  # health: allow BLE001 -- history availability says nothing about the live turn
                # By type only: exceptions may contain prompt text. A peer repeats this every cycle.
                logger.debug("task %s recovery history read failed: %s",
                             task["identity"].task_id, type(exc).__name__)
                history_error = exc
        info = transport.info(**_session_kw(profile, session_id))
        self._report_pending_action(task, session_id=session_id, info=info)
        return _RecoveryInspection(
            terminal=receipt, active=_info_is_active_for(info, task["identity"]),
            status=str(info.get("status") or "") or None, history_error=history_error)

    def _inspect_recovery_session(
        self, binding: HostedRoomBinding, task: Mapping[str, Any]) -> _RecoveryInspection:
        inspection = _NO_INSPECTION
        try:
            profile, transport = task["payload"]["target_profile"], self._transport_for(binding, task)
            with self.turn_lock(parallel.lock_target(profile, task, transport)):
                session_id = self._resume_exact(transport, task["identity"].room_id, profile)
                if session_id is not None:
                    inspection = self._inspect_session(transport, task, session_id, read_history=True)
            return inspection
        finally:
            if inspection is _NO_INSPECTION and self.task_progress is not None:
                self.task_progress(
                    task["identity"].room_id, task["identity"].task_id, int(task["execution_generation"]), {})

    def _inspect_local_recovery_session(self, task: Mapping[str, Any]) -> _RecoveryInspection:
        """Check only live process state (no resume, no history) before explicit local recovery.

        A restart loses the in-process terminal callback identity and history cannot prove
        which attempt authored a row, so an inactive abandoned attempt stays indeterminate
        until the user retries it under a new fenced generation.
        """
        profile = task["payload"]["target_profile"]
        with self.turn_lock(profile):
            session = self.rpc.resolve_exact(
                profile=profile, title=room_session_title(task["identity"].room_id),
                source=ROOM_SESSION_SOURCE)
            if session is None:
                return _NO_INSPECTION
            return self._inspect_session(self.rpc, task, _session_id(session), read_history=False)

    def _reconcile_indeterminate(
        self, binding: HostedRoomBinding, lease: DriverLease) -> bool:
        unresolved = self._tasks(binding, "indeterminate")
        inspected = self._inspected_indeterminate_attempts
        waiting = False
        for task in unresolved:
            attempt_key = (
                binding.room_id, task["identity"].task_id, int(task["execution_generation"]))
            remote = self._remote(task)
            try:
                # Resolving a remote member's route replays its admission: do it once per cycle,
                # in the probe below, not just to learn the route is not in process.
                is_local = not remote and self._transport_for(binding, task) is self.rpc
            except Exception as exc:  # health: allow BLE001 -- a lost route must not hold the room past its deadline
                # A missing route or a failed admission replay (PeerRunsHTTPError) must not keep
                # the turn from reaching its deadline. Retry of the deferred turn recovers this
                # same generation first (_retry_deferred), so deferring never mints a new key.
                self._record_error(
                    f"task {task['identity'].task_id} recovery probe failed: {exc}")
                is_local = False
            deadline = self.indeterminate_defer_seconds + float(
                task.get("indeterminate_at") or task.get("updated_at") or task.get("created_at")
                or self.clock())
            local_status = None  # this pass's live state of a local run (no resume, no history)
            if is_local and (attempt_key not in inspected or self.clock() >= deadline):
                inspection = self._inspect_local_recovery_session(task)
                local_status = inspection.status
                inspected.add(attempt_key)
                # The probe can wait on the profile lock longer than the lease lasts.
                lease = self._ensure_lease(binding)
                if inspection.terminal is not None:
                    self._resolve_indeterminate(binding, task, lease, inspection.terminal)
                    inspected.discard(attempt_key)
                    continue
                if inspection.active:
                    # Deferring a running turn would lose its reply and its Stop.
                    if self.clock() >= float(task.get("started_at") or self.clock()) + self.turn_timeout_seconds:
                        self._expire_attempt_deadline(binding, task, lease)
                        inspected.discard(attempt_key)
                        continue
                    if task["payload"].get("parallel_members"):
                        waiting = True
                        continue
                    self._set_blocked(binding.room_id, True)
                    return True
            inspection = _NO_INSPECTION
            offline = remote and self._known_offline(task)
            if offline and self.outages is not None and self.outages.held(binding.room_id, _member_id(task)):
                self.outages.tell(binding.room_id, _member_id(task))
                deadline = self.clock()  # its recovery goes on from ``deferred``; the room need not wait
            # A remote run may finish between probes, so it is observed every cycle (its client
            # owns the HTTP backoff); an in-process session is probed once, then at the deadline.
            if not offline and (remote or attempt_key not in inspected or self.clock() >= deadline):
                try:
                    if remote or self._transport_for(binding, task) is not self.rpc:
                        inspection = self._inspect_recovery_session(binding, task)
                except Exception as exc:
                    self._record_error(
                        f"task {task['identity'].task_id} recovery probe failed: {exc}")
                    if remote and getattr(exc, "error_code", None) == "run_not_found":
                        inspection = _RecoveryInspection(_lost_run_receipt(task), active=False, status=None)
                    elif remote and self.outages is not None:
                        self.outages.offline(binding.room_id, _member_id(task))  # note it, or rule it out
                inspected.add(attempt_key)
                # A probe that timed out can outlast the lease every outcome below commits under.
                lease = self._ensure_lease(binding)
            if inspection.status == "cancelled":
                # Remote-probe resolutions are not republished here.
                self._fenced(
                    state.resolve_indeterminate_cancellation, binding, task, lease, publish=False,
                    cancel_id=f"remote-cancel:{task['execution_generation']}")
                inspected.discard(attempt_key)
                continue
            if inspection.terminal is not None:
                self._resolve_indeterminate(
                    binding, task, lease, inspection.terminal, publish=False)
                inspected.discard(attempt_key)
                continue
            if inspection.active and self._past_execution_deadline(task):
                # Recovery never outlives the turn's own time limit, counted from its start: stop
                # that exact attempt through the Stop protocol, as a live turn is stopped.
                self._expire_attempt_deadline(binding, task, lease)
                inspected.discard(attempt_key)
                continue
            if self.clock() < deadline or inspection.active:
                # A peer run that is still going keeps the room waiting, as a local one does:
                # deferring it would drop its reply.
                if task["payload"].get("parallel_members"):
                    waiting = True
                    continue
                self._set_blocked(binding.room_id, True)
                return True
            inspected.discard(attempt_key)
            if (not remote and "unknown" in (local_status, inspection.status)
                    and self._settled_lost_attempt(binding, task)):
                continue
            deferred = self._fenced(
                state.defer_indeterminate_task, None, task, self._ensure_lease(binding),
                reason="member_unavailable")
            self._publish(binding, deferred)
        self._set_blocked(binding.room_id, waiting)
        return waiting

    def _known_offline(self, task: Mapping[str, Any]) -> bool:
        """An outage already noted that still holds; a machine not known to be offline is not asked here."""
        coords = task["identity"].room_id, _member_id(task)
        return self.outages is not None and self.outages.since(*coords) is not None and self.outages.offline(*coords)

    def _settled_lost_attempt(self, binding: HostedRoomBinding, task: Mapping[str, Any]) -> bool:
        """Before a turn a restart lost is deferred, resolve its attempt where it still heads its
        member session as an unknown admission: left there, it blocks every later turn of that bot
        (and their Stop). True when the resolution committed the attempt's captured answer, which
        is then settled instead of deferred; a deferred turn keeps its Retry either way."""
        try:
            transport, profile, session_id = self._open_session(binding, task)
            if transport is None or profile is None or session_id is None or not callable(
                    getattr(transport, "discard", None)):
                return False
            info = transport.info(**_session_kw(profile, session_id))
            lost = (self._discard_unknown_stop(transport, profile, session_id, task, info)
                    if info.get("status") == "unknown" else False)
        except Exception as exc:  # health: allow BLE001 -- unresolved: Stop of the deferred turn retries it
            self._record_error(f"task {task['identity'].task_id} lost run is unresolved: {exc}")
            return False
        if not isinstance(lost, _TerminalReceipt):
            return False
        self._resolve_indeterminate(binding, task, self._ensure_lease(binding), lost)
        return True

    def _past_execution_deadline(self, task: Mapping[str, Any]) -> bool:
        """Whether the attempt has run past ``turn_timeout_seconds`` since it started. A retried
        deferred attempt counts from the retry (``reopen_deferred_task`` restarts its clock)."""
        started = task.get("started_at")
        return started is not None and self.clock() >= float(started) + self.turn_timeout_seconds

    def _harvest_previous_attempt(
        self, binding: HostedRoomBinding, task: Mapping[str, Any], receipt: _TerminalReceipt
    ) -> None:
        previous_attempt = TaskAttempt(
            identity=task["identity"], execution_generation=task["execution_generation"],
            cancel_generation=task["cancel_generation"],
            lease=DriverLease(
                room_id=binding.room_id, gateway_id=task["run_gateway_id"],
                authority_epoch=binding.authority_epoch,
                process_generation=task["run_process_generation"],
                lease_generation=task["run_lease_generation"], expires_at=0.0))
        # Once the previous proof has expired there is deliberately no "trust this historical
        # output" escape hatch; fenced recovery leaves the task indeterminate for the user.
        with suppress(StaleLeaseError, StaleTaskError):
            state.settle_task(
                self.store, previous_attempt, placement=self.placement, **asdict(receipt), clock=self.clock)

    def _tasks(self, binding: HostedRoomBinding, status: str) -> list[dict[str, Any]]:
        return state.list_tasks(self.store, placement=self.placement, room_id=binding.room_id, status=status)

    def _binding_for_room(self, room_id: str) -> HostedRoomBinding | None:
        return next((b for b in self._rooms_provider() if b.room_id == room_id), None)

    def _transport_for(
        self, binding: HostedRoomBinding, task: Mapping[str, Any]) -> InternalSessionRPC:
        if self.transport_resolver is not None:
            return self.transport_resolver(binding, task)
        if self.rpc is None:
            raise RuntimeError("hosted room transport is unavailable")
        return self.rpc

    def _resolve_or_create(
        self, transport: InternalSessionRPC, profile: str, room_id: str, *, create: bool = True
    ) -> Mapping[str, Any] | None:
        """Resolve + resume the canonical room session; create it (or return None) when absent."""
        coords = {
            "profile": profile, "title": room_session_title(room_id), "source": ROOM_SESSION_SOURCE}
        session = transport.resolve_exact(**coords)
        if session is None:
            return transport.create(**coords) if create else None
        return transport.resume(**_session_kw(profile, _session_id(session)))

    def _settle_failure_if_current(self, attempt: TaskAttempt, exc: Exception) -> None:
        with suppress(DriverStateError, RoomUnavailableError):
            state.settle_task(
                self.store, attempt, placement=self.placement,
                settlement_id=f"failure:{attempt.identity.task_id}:{attempt.execution_generation}",
                status="failed", result={"error": str(exc)}, clock=self.clock)
        self._record_task_error(attempt, f"failed: {exc}")

    def _record_task_error(self, attempt: TaskAttempt, message: str) -> None:
        self._record_error(f"task {attempt.identity.task_id} {message}")

    def _record_error(self, message: str) -> None:
        with self._status_lock:
            self._last_error = message


def room_session_title(room_id: str) -> str:
    """Return the canonical hidden session title for one hosted room."""
    return f"Group: {room_id}"


def _member_id(task: Mapping[str, Any]) -> str:
    p = task.get("payload") or {}
    return str(p.get("target_member_id") or p.get("target_profile") or "")


def _session_id(session: Mapping[str, Any]) -> str:
    value = session.get("session_id", session.get("id"))
    if not isinstance(value, str) or not value:
        raise ValueError("session adapter returned no session_id")
    return value


def _truncate_utf8(value: Any, *, max_bytes: int) -> tuple[str, bool]:
    text, encoded = str(value or ""), str(value or "").encode("utf-8")
    if len(encoded) <= max_bytes:
        return text, False
    prefix = encoded[: max(0, max_bytes - len(_TERMINAL_TRUNCATION_NOTICE.encode("utf-8")))]
    while prefix:
        try:
            return prefix.decode("utf-8") + _TERMINAL_TRUNCATION_NOTICE, True
        except UnicodeDecodeError:
            prefix = prefix[:-1]
    return _TERMINAL_TRUNCATION_NOTICE.strip(), True


def _receipt_from(
    receipt: Mapping[str, Any], identity: state.TaskIdentity, execution_generation: int) -> _TerminalReceipt:
    return _TerminalReceipt(
        status="settled" if receipt.get("status") == "settled" else "failed",
        settlement_id=receipt.get("settlement_id") or f"reply:{identity.task_id}:{execution_generation}",
        result=_bounded_terminal_result(receipt))


def _lost_run_receipt(task: Mapping[str, Any]) -> _TerminalReceipt:
    """The member's gateway admitted this run and holds no trace of it now: it may have acted, so it
    ends failed instead of being sent again."""
    generation = int(task["execution_generation"])
    return _TerminalReceipt(
        status="failed", settlement_id=f"lost:{task['identity'].task_id}:{generation}",
        result={"error": "member gateway restarted"})


def discarded_receipt(result: Mapping[str, Any], task: Mapping[str, Any]) -> _TerminalReceipt | None:
    """The lost attempt's own receipt when its Discard committed a retained answer rather than
    cancelling it (``resolve_unknown`` keeps a captured result), else None."""
    if result.get("status") not in {"settled", "failed"}:
        return None
    return _receipt_from(result, task["identity"], int(task["execution_generation"]))


def _bounded_terminal_result(receipt: Mapping[str, Any]) -> dict[str, Any]:
    text, truncated = _truncate_utf8(receipt.get("text", ""), max_bytes=MAX_TERMINAL_TEXT_BYTES)
    error, error_truncated = _truncate_utf8(receipt.get("error", ""), max_bytes=4096)
    tools = turn_tool_records(receipt.get("tools"))
    omitted = receipt.get("tools_omitted")
    followup = followup_receipt(receipt.get("room_followup"))
    return {
        "message_id": receipt.get("message_id"), "text": text,
        **({"room_followup": followup} if followup else {}),
        **({"error": error} if error else {}),
        **({"truncated": True} if truncated or error_truncated else {}),
        **({"tools": tools} if tools else {}),
        **({"tools_omitted": omitted} if tools and type(omitted) is int and omitted > 0 else {})}


def _find_terminal_receipt(
    history: Sequence[Mapping[str, Any]], identity: HostedTaskIdentity, execution_generation: int
) -> _TerminalReceipt | None:
    for message in reversed(history):
        status = message.get("status")
        if (
            message.get("task_id") != identity.task_id
            or message.get("execution_generation") != execution_generation
            or message.get("role") != "assistant" or status not in {"settled", "failed"}):
            continue
        receipt_id = message.get("message_id")
        if not isinstance(receipt_id, str) or not receipt_id:
            receipt_id = f"reply:{identity.task_id}:{execution_generation}"
        return _TerminalReceipt(
            status=cast(TerminalStatus, status), settlement_id=receipt_id,
            result=_bounded_terminal_result(
                {"message_id": receipt_id, "text": message.get("content", ""), "tools": message.get("tools"),
                 "tools_omitted": message.get("tools_omitted"), "room_followup": message.get("room_followup")}))
    return None


def _info_active(info: Mapping[str, Any]) -> bool:
    return bool(info.get("active", info.get("running", False)))


def _info_is_active_for(
    info: Mapping[str, Any], identity: HostedTaskIdentity, *, require_exact: bool = False) -> bool:
    accepted = (identity.task_id,) if require_exact else (None, identity.task_id)
    return _info_active(info) and info.get("task_id") in accepted
