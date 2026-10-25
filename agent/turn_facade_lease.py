"""Durable cross-process session turn lease for ``TurnFacadeMixin.run_conversation``.

One process at a time may load -> run -> flush a session shared through state.db (Desktop, CLI
resume, gateway, background delivery). ``admit_durable_turn_lease`` acquires the row lease (or
returns the early result the façade must hand back); ``DurableTurnLease`` owns the periodic
refresher, the turn-liveness watchdog wiring, and the lease-loss / stall interrupt plumbing. Both
timers run via the shared scheduler (``agent/periodic_scheduler.py``; timer thread orders,
bodies run on per-handle workers), not per-turn threads.
"""
import logging
import os
import sqlite3
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from agent.agent_init_session import agent_interface
from agent.quoted_memory_block import relabel_imitated_memory_block
from agent.sleep_clock import SleepWatch, awake_seconds
from persistence.core.errors import STORE_FAILURES
from process_identity import holder_namespace_token

# Same logger name as the origin module so log records / caplog filters are unchanged.
logger = logging.getLogger("run_agent")

# ``tool_reason`` for a lost session turn lease: attributes the stop to the lease, not the user (#112647).
_REASON_LEASE_LOST = "session turn lease lost"

LEASE_TTL_SECONDS = 300.0
LEASE_WAIT_SECONDS = 1800.0
STOPPED_BEFORE_START = "Stopped before this turn started. Your message was not processed."
# ``turn_exit_reason`` of such a turn: no agent wrote its user row, so its host does.
STOPPED_BEFORE_START_EXIT = "stopped_before_start"
# SessionDB's default write patience: a renewal waits this long for the write lock, never past the authority.
_REFRESH_WRITE_PATIENCE_S = 20.0
# Headroom before expiry for one BEGIN IMMEDIATE blocked in the writer's 1s busy handler, plus jitter.
_REFRESH_EXPIRY_MARGIN_S = 2.0
# The pace of a release the store refused (a full disk, a held writer): until it lands, the next turn
# on this session waits on a lease no turn holds.
_RELEASE_RETRY_S = 1.0


class DurableTurnLease:
    """An admitted session turn lease plus the periodic timers that keep it alive and watch the turn.

    ``stop`` is shared by the refresher and the liveness watchdog; ``turn_active`` gates every
    interrupt so a late refresher miss can never hard-interrupt the NEXT turn. Both are read and
    written only under ``_lock``.
    """

    def __init__(self, agent, db, session_id: str, holder: str, *, expires_at: Optional[float] = None,
                 persistence=None) -> None:
        self.agent = agent
        self.db = db
        self.persistence = persistence  # the owner's interface handle; None when ``db`` is a client store
        self.session_id = session_id  # id at admission; release always targets this row
        self.holder = holder
        # Two clocks for two questions. ``_authority_deadline`` is the row's expiry on the wall clock (its
        # committed expiry at admission, then a timestamp taken BEFORE each successful renewal, so never
        # later than the row's): past it another process can have taken the row. ``_awake_deadline`` is how
        # long this turn may run without a renewal, on the awake clock (``agent/sleep_clock.awake_seconds``):
        # a host suspend must not spend it, or the first tick after wake hard-interrupts a turn nobody took
        # the lease from (#144503). Only a successful renewal moves either.
        self._authority_deadline = time.time() + LEASE_TTL_SECONDS if expires_at is None else expires_at
        self._awake_deadline = awake_seconds() + max(0.0, self._authority_deadline - time.time())
        self.stop = threading.Event()
        self.refresh_interval = float(getattr(agent, "_session_turn_lease_refresh_interval", 60.0))
        # Wall-clock gap detector over the ticks: reports how long this process was stopped
        # between two ticks, so a suspend shows up in the log instead of passing silently.
        self._sleep_watch = SleepWatch(self.refresh_interval)
        self._lock = threading.Lock()
        self.turn_active = False
        self.interrupt_message: Optional[str] = None
        self.watchdog = None  # TurnLivenessWatchdog when configured
        self.timer_handles: list = []  # periodic_scheduler handles, cancelled in join_threads

    def _current_session_id(self) -> str:
        return getattr(self.agent, "session_id", None) or self.session_id

    def build_threads(self) -> None:
        """Create (not schedule) the liveness watchdog when configured: lease renewal is NOT
        evidence of progress; a silently stalled turn would renew forever."""
        try:
            from hermes_cli.config import load_config_readonly

            liveness_config = load_config_readonly() or {}
        except Exception:
            liveness_config = {}
        from agent import turn_liveness

        timeout_s, poll_s = turn_liveness.resolve_turn_liveness_settings(liveness_config)
        if timeout_s is not None:
            self.watchdog = turn_liveness.TurnLivenessWatchdog(
                self.agent, session_id=self._current_session_id(), timeout_s=timeout_s,
                poll_s=poll_s, stop_event=self.stop,
                activity_lock=self.agent._liveness_activity_lock(),
                is_turn_active=self.is_turn_active, commit_abort=self.commit_liveness_abort,
                deactivate_turn=self.stop_refresher,
            )

    def start(self) -> None:
        with self._lock:
            self.turn_active = True
        # Stamp the activity clock at turn entry: `_last_activity_ts` persists across turns, so
        # without this the watchdog would measure idle from the PREVIOUS turn and abort a fresh one.
        self.agent._touch_activity("starting new turn")
        from hermes_cli.observability.shared_metrics_process import arm_turn
        arm_turn(self.agent)
        from agent.periodic_scheduler import schedule

        self.timer_handles.append(schedule(self.refresh_tick, self.refresh_interval))
        if self.watchdog is not None:
            self.timer_handles.append(self.watchdog.schedule())

    def stop_refresher(self) -> None:
        """Stop renewal and deactivate the turn. Also the watchdog's deactivate callback: a wedge the
        hard interrupt cannot unwind must not keep the lease alive forever; TTL expiry lets
        stale-turn cleanup reclaim the row."""
        with self._lock:
            self.turn_active = False
            self.stop.set()

    deactivate_after_liveness_abort = stop_refresher

    def join_threads(self, timeout: float = 1.0) -> None:
        """Cancel both timers; ``wait=timeout`` mirrors the old ``thread.join(timeout)`` so an
        in-flight tick finishes before ``clear_interrupt`` runs."""
        for handle in self.timer_handles:
            handle.cancel(wait=timeout)
        # The watchdog holds this lease's bound methods: drop it so the finished turn frees by refcount.
        self.timer_handles, self.watchdog = [], None

    def _release_row(self) -> None:
        if self.persistence is not None:
            self.persistence.coordination.release_turn_lease(session_id=self.session_id, holder=self.holder)
        else:
            self.db.release_session_turn_lease(self.session_id, self.holder)

    def release(self) -> None:
        """Release the row and drop the agent's holder attrs (only if they still name this lease).
        A refused release retries on the shared scheduler (``_retry_release``)."""
        agent = self.agent
        try:
            self._release_row()
        except Exception:
            logger.error("Failed to release session turn lease (retrying every %.0fs until it lands or "
                         "expires): %s", _RELEASE_RETRY_S, self.session_id, exc_info=True)
            from agent.periodic_scheduler import schedule
            schedule(self._retry_release, _RELEASE_RETRY_S)
        if getattr(agent, "_active_session_turn_lease_holder", None) == self.holder:
            agent._active_session_turn_lease_holder = None
            agent._active_session_turn_lease_ttl_seconds = None

    def _retry_release(self) -> Optional[bool]:
        """One retry of a refused release; False stops it. The release is holder-qualified, so a late
        one never frees a successor's lease, and past the row's expiry any acquirer reclaims it."""
        if time.time() >= self._authority_deadline:
            return False
        try:
            self._release_row()
        except (OSError, sqlite3.Error, *STORE_FAILURES):
            return None  # still refused: the next tick tries again
        logger.info("Released session turn lease after a refused release: %s", self.session_id)
        return False

    def is_owned(self) -> bool:
        """Whether no other process can have taken the row yet: it is reclaimable only past its expiry, which the
        deadline never overstates. True does not mean the turn may continue; an interrupt says that."""
        return time.time() < self._authority_deadline

    def is_turn_active(self) -> bool:
        with self._lock:
            return self.turn_active

    def _interrupt_turn(self, message: str) -> None:
        """Lease-loss interrupts fire UNCONDITIONALLY (no generation claim): a lost lease means
        this process no longer owns the session. Only the watchdog's stalls can be spuriously stale."""
        with self._lock:
            if self.stop.is_set() or not self.turn_active:
                return
            self.interrupt_message = message
            try:
                self.agent.interrupt(message, hard_cancel=True, tool_reason=_REASON_LEASE_LOST)
            except Exception:
                self.agent._interrupt_requested = True
                self.agent._interrupt_message = message
                self.agent._tool_interrupt_reason = _REASON_LEASE_LOST

    def commit_liveness_abort(self, snapshot, message: str) -> bool:
        """Commit point for the watchdog's stall observation.

        Revalidates the observed ``(generation, timestamp)`` under the SAME lock ``_touch_activity``
        uses, so a turn that resumed while the stall was logged is never hard-cancelled; the
        revalidated generation is consumed by ``interrupt(require_generation=...)`` with the first
        publication in ONE critical section. If ``interrupt`` raises, the abort declines FAIL-CLOSED.
        Returns False when stale or already winding down."""
        agent = self.agent
        with agent._liveness_activity_lock():
            current_generation = getattr(agent, "_turn_liveness_activity_generation", 0)
            if (current_generation, getattr(agent, "_last_activity_ts", None)) != (
                snapshot.generation, snapshot.activity_ts
            ):
                return False
        with self._lock:
            if self.stop.is_set() or not self.turn_active:
                return False
        try:
            published = agent.interrupt(
                message, hard_cancel=True, tool_reason="turn liveness watchdog",
                require_generation=current_generation,
            )
        except Exception:
            logger.debug("Turn liveness abort interrupt raised; declining the abort", exc_info=True)
            published = False
        if published is False:
            # Claim went stale between revalidation and the hammer: real progress landed.
            return False
        with self._lock:
            self.interrupt_message = message
        return True

    def clear_interrupt(self) -> None:
        """Clear only the interrupt admitted by this lease's refresher/watchdog. Run AFTER join."""
        message = self.interrupt_message
        if not message:
            return
        agent = self.agent
        from tools.context import set_interrupt as _set_interrupt

        with getattr(agent, "_pending_redirect_lock", None) or nullcontext():
            if getattr(agent, "_interrupt_message", None) != message:
                return
            agent._interrupt_requested = False
            agent._interrupt_message = None
            getattr(agent, "_hard_interrupt_requested", threading.Event()).clear()
            agent._interrupt_thread_signal_pending = False
            if agent._execution_thread_id is not None:
                _set_interrupt(False, agent._execution_thread_id)

    def _stop_on_exhausted_authority(self) -> bool:
        """No renewal can land before the authority runs out (state.db stayed locked): stop now.

        With the authority on the awake clock, a host suspend cannot spend it, so reaching here
        still means real lock contention, not the wake-up path (#144503)."""
        logger.warning("Session turn lease refresh stayed locked through its lifetime: %s", self._current_session_id())
        self._interrupt_turn("Session turn lease could not be refreshed; stopping to protect the transcript.")
        return False

    def refresh_tick(self):
        """One periodic renewal (every ``refresh_interval`` via the shared scheduler). A real
        miss (rowcount 0) or a non-lock error interrupts the turn. A SQLite lock is a missed
        tick only while the next attempt still lands before ``_authority_deadline``. Returning
        False stops the timer.

        Acquisition reclaims a row once ``expires_at <= now``, even if the old process is
        alive. Holder-qualified release does not block that path, so a run of lock errors
        must not keep this turn active up to and past the deadline. A successful renewal
        is the only thing that moves the deadline.

        The holder-qualified UPDATE fences a late refresher from a successor lease. The façade's
        finally sets ``stop`` before releasing, so a holder-fenced miss observed after stop is not
        a loss."""
        if self.stop.is_set():
            return False
        suspended_s = self._sleep_watch.slept()
        if suspended_s:
            logger.info(
                "Host suspended for ~%.0fs mid-turn; the lease clock excludes sleep: %s",
                suspended_s, self._current_session_id(),
            )
        started, started_wall = awake_seconds(), time.time()
        # The whole renewal must finish before the authority runs out: a renewal still waiting on the
        # write lock past expiry keeps this turn running while a successor reclaims the row. The
        # margin covers one BEGIN IMMEDIATE that blocks in SQLite's busy handler past the patience.
        patience = self._awake_deadline - _REFRESH_EXPIRY_MARGIN_S - started
        if patience <= 0:
            return self._stop_on_exhausted_authority()
        patience_s = min(_REFRESH_WRITE_PATIENCE_S, patience)
        try:
            if (
                self.persistence.coordination.refresh_turn_lease(
                    session_id=self._current_session_id(), holder=self.holder,
                    ttl_seconds=LEASE_TTL_SECONDS, patience_s=patience_s,
                )
                if self.persistence is not None else
                self.db.refresh_session_turn_lease(
                    self._current_session_id(), self.holder, ttl_seconds=LEASE_TTL_SECONDS, patience_s=patience_s,
                )
            ):
                self._authority_deadline = started_wall + LEASE_TTL_SECONDS
                self._awake_deadline = started + LEASE_TTL_SECONDS
                return None
            if self.stop.is_set():
                return False
            logger.error(
                "Lost session turn lease while turn is active: %s", self._current_session_id()
            )
            self._interrupt_turn("Session turn lease lost; stopping to protect the transcript.")
        except Exception as exc:
            if self.stop.is_set():
                return False
            from storage_errors import is_lock_contention

            if is_lock_contention(exc):
                # The scheduler will not try again until one interval from now. If that attempt
                # could not finish before the row expiry, stop before a successor can claim it.
                if awake_seconds() + self.refresh_interval + _REFRESH_EXPIRY_MARGIN_S >= self._awake_deadline:
                    return self._stop_on_exhausted_authority()
                logger.warning(
                    "Session turn lease refresh hit a SQLite lock; will retry: %s",
                    self._current_session_id(),
                )
                return None
            logger.warning(
                "Failed to refresh session turn lease: %s", self._current_session_id(), exc_info=True,
            )
            self._interrupt_turn(
                "Session turn lease could not be refreshed; stopping to protect the transcript."
            )
        return False


@dataclass
class TurnLeaseAdmission:
    """Outcome of ``admit_durable_turn_lease``: exactly one of ``lease`` / ``early_result`` may be set."""

    input_already_stored: bool = False
    lease: Optional[DurableTurnLease] = None
    early_result: Optional[dict[str, Any]] = None
    conversation_history: Optional[list[dict[str, Any]]] = None


def _committed_lease_expiry(store, session_id: str, holder: str, floor: float) -> float:
    """The admitted row's committed ``expires_at``; when unreadable, ``floor + TTL`` (taken before
    acquisition, so never later than the real expiry). Overstating it lets a successor reclaim the
    row while this turn still believes it holds the lease."""
    if store is not None:
        try:
            committed = store.coordination.turn_lease_expires_at(session_id=session_id, holder=holder)
            if isinstance(committed, (int, float)):
                return float(committed)
        except Exception:
            logger.debug("Could not read the admitted turn lease expiry; using the pre-acquire floor", exc_info=True)
    return floor + LEASE_TTL_SECONDS


def _durable_session_exists(db, store, session_id: str) -> Optional[bool]:
    """True / False when the row read answered; None when it failed and the state is unknown."""
    try:
        return (store.sessions.get(session_id) if store is not None else db.get_session(session_id)) is not None
    except Exception:
        # A locked / non-WAL read proves neither presence nor absence: the read returns None (it
        # does not raise) when the row is missing. See #84234.
        logger.warning(
            "Could not check durable session after turn lease admission; row state is unknown",
            exc_info=True,
        )
        return None


def _find_matching_assistant_index(reloaded: Any, owner: Any) -> int | None:
    if not (isinstance(owner, dict) and owner.get("role") == "assistant"):
        return None
    from session_rules.turns import message_uid_or_none
    uid = message_uid_or_none(owner)
    if uid:
        hits = [i for i, m in enumerate(reloaded)
                if isinstance(m, dict) and m.get("role") == "assistant" and message_uid_or_none(m) == uid]
        return hits[0] if len(hits) == 1 else None
    rid = owner.get("_row_id")
    if isinstance(rid, int):
        hits = [i for i, m in enumerate(reloaded)
                if isinstance(m, dict) and m.get("role") == "assistant" and m.get("_row_id") == rid]
        return hits[0] if len(hits) == 1 else None
    # Fail closed when occurrence identity cannot be established uniquely.
    return None


def _trailing_projected_orphan_ids(history: Any) -> set[str]:
    from session_rules.recovery import is_projected_orphan, trailing_tool_run_start
    start = trailing_tool_run_start(history)
    return {
        msg["tool_call_id"]
        for msg in (history or ())[start:]
        if is_projected_orphan(msg) and isinstance(msg.get("tool_call_id"), str)
    }


def _refresh_resolved_tail_orphans(history: Any, reloaded: Any) -> Any:
    from copy import deepcopy
    from session_rules.recovery import is_projected_orphan, tool_run_end, trailing_tool_run_start
    from session_rules.turns import repair_message_sequence
    h_start = trailing_tool_run_start(history)
    if h_start == 0:
        return None
    owner = history[h_start - 1]
    # Run canonical store-read repair on the full authoritative reload so the matched
    # trailing batch carries exact predecessor AND successor retirement coverage (provisional
    # drafts, leading strays, and subsequently pruned read-only assistants, even when caller
    # loaded with include_row_ids=False), while splicing only [f_owner, *its tool run] onto
    # history[:h_start - 1] to preserve gateway observed-chatter isolation.
    repaired = [deepcopy(m) for m in reloaded]
    repair_message_sequence(None, repaired, store_read=True)
    f_owner_idx = _find_matching_assistant_index(repaired, owner)
    if f_owner_idx is None:
        return None
    f_tool_end = tool_run_end(repaired, f_owner_idx + 1)
    reconciled = repaired[f_owner_idx:f_tool_end]
    old_real = sum(
        1 for m in history[h_start:]
        if isinstance(m, dict) and m.get("role") == "tool" and not is_projected_orphan(m)
    )
    new_real = sum(
        1 for m in reconciled[1:]
        if isinstance(m, dict) and m.get("role") == "tool" and not is_projected_orphan(m)
    )
    if new_real <= old_real:
        return None
    return [*history[:h_start - 1], *reconciled]


def _apply_reloaded_history(
    admission: TurnLeaseAdmission, conversation_history: Any, reloaded: Any, *,
    reload_needed: bool, durable: Any, adoption: Any, stale_orphan_ids: set[str],
) -> None:
    if reload_needed:
        if durable or reloaded or adoption:
            from agent.session_persistence import _PERSIST_AFTER_ADMISSION_INTERRUPT
            reloaded.extend(
                m for m in (conversation_history or [])
                if isinstance(m, dict) and m.get(_PERSIST_AFTER_ADMISSION_INTERRUPT)
                and "_row_id" not in m
            )
            admission.conversation_history = reloaded
    elif stale_orphan_ids and reloaded and conversation_history is not None:
        if refreshed := _refresh_resolved_tail_orphans(conversation_history, reloaded):
            admission.conversation_history = refreshed


def admit_durable_turn_lease(
    agent, *, session_id: str, relay_turn_id: str, task_context: dict[str, Any],
    conversation_history: Optional[list[dict[str, Any]]],
) -> TurnLeaseAdmission:
    """Acquire the session turn lease (the row need not exist yet); build (not start) its threads.

    Mutates ``task_context["session_id"]`` and ``agent.session_id`` when the wait forced a resume-id
    reload. Returns an ``early_result`` (interrupted / timed out) instead of a lease when admission
    fails; the caller returns it verbatim."""
    db = getattr(agent, "_session_db", None)
    store = agent_interface(agent)  # None: ``db`` is a client store and takes the legacy calls
    admission = TurnLeaseAdmission(conversation_history=conversation_history)
    if db is None or not session_id:
        return admission
    # Check the concrete type: MagicMock-style shims accept any attribute without the protocol.
    if (
        getattr(agent, "_persist_disabled", False)
        or (store is None and not callable(getattr(type(db), "acquire_session_turn_lease", None)))
    ):
        return admission
    # A session id without a row still takes the lease: client-addressed ids (API server
    # X-Hermes-Session-Id, /v1/runs session_id, fingerprint-derived chat ids) are not
    # process-unique, and the first turn creates the row mid-turn, so a second writer would
    # otherwise find the row, take an unheld lease and interleave its turn into this one.
    # pidns stamp: see process_identity.holder_namespace_token.
    holder = (
        f"pid={os.getpid()}{holder_namespace_token()}:turn={relay_turn_id}"
        f":platform={task_context['platform'] or 'unknown'}"
    )
    adoption = agent._adopted_turn
    if adoption is not None:
        agent._adopted_turn = None
        if adoption[0] is agent._pending_cli_user_message:
            agent._pending_cli_user_message = None
        else:
            adoption = None
    reload_needed = adoption is not None
    stale_orphan_ids = _trailing_projected_orphan_ids(conversation_history)
    announced = False

    def _on_contended() -> None:
        # A busy state.db, not a known holder: say nothing, but still reload after admission,
        # since the busy writer may have been the previous holder's final flush (one that fits
        # inside the write patience never gets here, before or after this signal existed).
        nonlocal reload_needed
        reload_needed = True

    def _on_wait(elapsed: float) -> None:
        nonlocal reload_needed, announced
        reload_needed = announced = True
        agent._emit_status(
            "⏳ Another Hermes process is using this session; "
            "waiting for it to finish before starting your turn..."
            if elapsed < 1.0 else
            f"⏳ Still waiting for the other Hermes process on this session ({int(elapsed)}s)..."
        )

    authority_floor = time.time()  # every acquisition attempt stamps its expiry after this instant
    wait = dict(
        ttl_seconds=LEASE_TTL_SECONDS, wait_seconds=LEASE_WAIT_SECONDS,
        on_wait=_on_wait, on_contended=_on_contended,
        should_abort=lambda: getattr(agent, "_interrupt_requested", False),
    )
    if store is not None:
        from persistence.authority.coordination import acquire_turn_lease_waiting

        acquired = acquire_turn_lease_waiting(store.coordination, session_id=session_id, holder=holder, **wait)
    else:
        acquired = db.acquire_session_turn_lease(session_id, holder, **wait)
    if not acquired:
        if adoption:
            conversation_history = [*(conversation_history or []), *adoption]
            admission.input_already_stored = True
        admission.early_result = _lease_not_acquired_result(agent, session_id, conversation_history,
                                                            waited=announced)
        if adoption and admission.early_result.get("failed"):
            admission.early_result["failure_retryable"] = False
        return admission

    # Assign only after admission so the finally cannot release a holder that never owned the
    # row; persist paths read the agent attr so a late flush is fenced in the same transaction.
    lease = DurableTurnLease(
        agent, db, session_id, holder,
        expires_at=_committed_lease_expiry(store, session_id, holder, authority_floor), persistence=store,
    )
    agent._active_session_turn_lease_holder = holder
    agent._active_session_turn_lease_ttl_seconds = LEASE_TTL_SECONDS
    try:
        # Read the row only now: the previous holder may have created or deleted it while this
        # turn waited, so an answer from before admission can be stale either way.
        durable = _durable_session_exists(db, store, session_id)
        if durable and getattr(agent, "_session_db_reserved", False) is not True:
            # Row proven to exist — suppress the redundant create attempt. A missing row leaves
            # the flag alone: the flush heals a row deleted under a live agent (#123583). So does
            # an unknown one: the create is an upsert that never overwrites an existing row.
            # A child reserved only its identity for transcript readers. Its first turn must
            # still persist constructor config (including lineage) and the completed prompt.
            agent._session_db_created = True
        # Reload only a transcript that may exist: callers may seed a fresh id in memory before its
        # row is written, and reloading an absent row would erase that seed. An unknown row still
        # reads the transcript after a wait and adopts it only if it returns rows; that read
        # raising ends the turn.
        reloaded = []
        if (reload_needed or stale_orphan_ids) and durable is not False:
            if reload_needed and announced:
                agent._emit_status("Session is free; loading the latest transcript...")
            # The holder may have compressed/rotated the session while we waited: reload only
            # AFTER admission; only a retry needs to recheck its input even on immediate acquisition.
            if reload_needed:
                latest_session_id = (
                    store.lineage.resolve_resume_target(session_id) if store is not None
                    else db.resolve_resume_session_id(session_id)
                )
                if latest_session_id:
                    agent.session_id = latest_session_id
                    task_context["session_id"] = latest_session_id
            # Compare the same projection the DM dispatcher adopted. Alternation repair
            # can reorder parallel results or erase a newly parked call before validation;
            # uncontended tail-orphan refresh also reads raw so pruned read-only siblings
            # remain visible for cross-call receipt ambiguity checks.
            repair = reload_needed and adoption is None
            target_sid = agent.session_id if reload_needed else session_id
            if store is not None:
                from persistence.conversation.messages import ConversationRequest

                reloaded = [m.as_openai_message() for m in store.messages.read_conversation(
                    target_sid, ConversationRequest(repair_alternation=repair, include_row_ids=True))]
            else:
                reloaded = db.get_messages_as_conversation(
                    target_sid, repair_alternation=repair, include_row_ids=True
                )
        if adoption:
            from agent.session_persistence import adopt_unanswered_turn
            from session_rules.turns import message_uid_or_none, repair_message_sequence

            if agent.session_id != session_id or not adopt_unanswered_turn(
                reloaded, adoption[0]["content"], agent,
                expected_uids=tuple(message_uid_or_none(row) for row in adoption),
            ):
                lease.release()
                admission.early_result = {
                    "messages": reloaded, "api_calls": 0, "completed": False, "failed": True,
                    "final_response": "The conversation changed before the retry. No message was sent.",
                    "error": "stale_turn_retry", "failure_reason": "stale_turn_retry", "failure_retryable": False,
                }
                return admission
            # Raw rows were kept only to validate and pop the adopted trailing user turn; now
            # run store-read repair on the remaining durable prefix so earlier zero-receipt
            # side-effecting batches still project UNKNOWN.
            repair_message_sequence(None, reloaded, store_read=True)
        _apply_reloaded_history(
            admission, conversation_history, reloaded,
            reload_needed=reload_needed, durable=durable, adoption=adoption, stale_orphan_ids=stale_orphan_ids,
        )
        lease.build_threads()
    except BaseException:
        # The façade never saw this lease; release here so an admitted row is not leaked.
        lease.release()
        raise
    admission.lease = lease
    return admission


def carry_unadmitted_user_message(
    early_result: dict[str, Any], user_message: Any, persist_user_message: Any, *,
    timestamp: Optional[float], display_kind: Optional[str], display_metadata: Optional[dict[str, Any]],
    platform_id: Optional[str],
) -> None:
    """A follow-up that interrupted the lease wait must not consume the accepted input: append it to
    the early result's history so the follow-up turn sees it and persists it (the flush honours
    ``_PERSIST_AFTER_ADMISSION_INTERRUPT`` because this turn never owned the lease). A hard stop
    (``/stop``) cancels the input instead."""
    hard_interrupted = early_result.pop("_hard_interrupted", False)
    if hard_interrupted or not early_result.get("interrupted") or user_message in (None, ""):
        return
    from agent.message_metadata import append_message
    from agent.session_persistence import _PERSIST_AFTER_ADMISSION_INTERRUPT

    durable_content = user_message
    if persist_user_message is not None and (
        not isinstance(user_message, list) or isinstance(persist_user_message, list)
    ):
        durable_content = persist_user_message
    deferred_user: dict[str, Any] = {
        "role": "user", "content": durable_content, _PERSIST_AFTER_ADMISSION_INTERRUPT: True,
    }
    if isinstance(user_message, str) and (sent := relabel_imitated_memory_block(user_message)) != durable_content:
        deferred_user["api_content"] = sent
    if display_kind:
        deferred_user["display_kind"] = display_kind
    if display_metadata:
        deferred_user["display_metadata"] = display_metadata
    if platform_id is not None:
        deferred_user["platform_message_id"] = platform_id
    append_message(early_result["messages"], deferred_user, timestamp=timestamp)


def _lease_not_acquired_result(agent, session_id: str, conversation_history, *, waited: bool) -> dict[str, Any]:
    """``waited``: another holder was seen (the user was told so), not merely an interrupt that
    landed before the first acquisition attempt, which no other process was involved in."""
    base = {"messages": list(conversation_history or []), "api_calls": 0, "completed": False}
    if getattr(agent, "_interrupt_requested", False):
        logger.info("session turn lease wait aborted by interrupt: %s", session_id)
        hard_event = getattr(agent, "_hard_interrupt_requested", None)
        hard_interrupted = bool(
            callable(getattr(hard_event, "is_set", None)) and hard_event.is_set()
        )
        result = {
            "final_response": (
                "Stopped waiting for another Hermes process on this session. "
                "Your message was not processed."
                if waited else STOPPED_BEFORE_START
            ),
            **base,
            "interrupted": True,
        }
        if hard_interrupted:
            result["_hard_interrupted"] = True
            if not waited:  # another process's running turn owns the transcript tail: nothing goes in it
                result.update(turn_exit_reason=STOPPED_BEFORE_START_EXIT, agent_persisted=False)
        if getattr(agent, "_interrupt_message", None):
            result["interrupt_message"] = agent._interrupt_message
        # The finalizer never runs on this early return; clear so a cached agent doesn't
        # fail-close the next turn.
        try:
            agent.clear_interrupt()
        except Exception:
            agent._interrupt_requested = False
            agent._interrupt_message = None
        return result
    # Fail closed like gateway TurnLeaseTimeoutError: surface a resend notice, not a bare TimeoutError.
    timeout_msg = (
        "⏳ Another Hermes process kept this session busy too long. Your message was not "
        "processed - wait for the other process to finish, then send it again."
    )
    logger.error("session turn lease wait timed out for %s", session_id)
    try:
        agent._emit_warning(timeout_msg)
    except Exception:
        logger.debug("Failed to emit session turn lease timeout warning", exc_info=True)
    # Stamped so Desktop/TUI show "session busy, send again" instead of code="unknown".
    return {
        "final_response": timeout_msg,
        **base,
        "failed": True,
        "error": f"session_turn_lease_timeout:{session_id}",
        "failure_reason": "session_busy",
        "failure_retryable": True,
    }
