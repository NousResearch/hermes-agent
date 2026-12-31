"""Idle parked-/goal wakeups for GatewayRunner (bound onto it via the MRO).

Split out of ``gateway/run_goals.py``: that module owns the goal/loop turn hooks, this one the wake a
gateway owes a ``/goal`` nobody else drives. A wait barrier is otherwise re-read only when some turn's judge
happens to run — the classic CLI polls it from its own idle hook (``_maybe_resume_parked_goal``) — so a
gateway-owned goal whose deadline passed with no attached viewer stayed parked for good.
"""

from __future__ import annotations

import logging
import uuid

from gateway.config import Platform
from gateway.session_authorities import admission_owner
from gateway.session_local_recovery import restorable_receipt
from hermes_cli.goals import GoalManager, barrier_still, is_parked
from persistence.core.errors import AuthorityRefusal
from session_rules.automation import goal_round_key

logger = logging.getLogger("gateway.run")


def _barrier_fields(state) -> tuple:
    """The wait barrier itself as a comparable tuple, so a clear never touches a barrier set since."""
    return (state.waiting_on_pid, state.waiting_on_session, state.waiting_until,
            state.waiting_on_delegations, state.waiting_reason, state.waiting_since)


class GatewayGoalsWakeupMixin:
    """Resume gateway-owned /goals whose wait barrier lifted while nothing else arrived."""

    def _unattended_source(self, sid: str, profile: str | None, for_goal: bool = False) -> tuple:
        """``(source, session_key)`` of the open chat that owns ``sid``'s automation, ``(None, None)`` while
        it is not the gateway's. The routing entry's own restored origin and key are returned as they are, never
        rebuilt from route fields: a key carries more than a route does (Slack's ``scope_id``, a Discord
        auto-thread's prospective thread, a profile namespace), and a rebuilt one names a different chat.

        The classic CLI saves its ``/loop`` without a route (``GatewayLoopManager.set``) and fires it from its own
        idle hook, and re-reads a parked ``/goal``'s barrier there (``_maybe_resume_parked_goal``). Once that CLI
        is gone (a closed terminal, a reboot) nothing fires either again: every other viewer showed the loop "due
        — waiting for idle", and left the goal parked, for good. The chat the routing index maps ``sid`` to owns
        them then, as ``run_heartbeat_restore`` does for heartbeats; a viewer still driving it keeps them, and a
        session that has ended (the CLI quit) keeps its automation dormant rather than waking a closed chat.

        ``for_goal`` (the parked-goal wake, never the loop scan) also revives a chat whose restore the boot
        skipped: a local session stamped by an orphan close is not an open row, so the routing index holds no
        entry for it, yet the receipt still names its route and the wake it owed is the same. An end stamp
        keeps a loop dormant either way and a goal dormant unless nobody closed the chat (an orphan reap);
        an owner's deliberate archive keeps the goal dormant while the idle sweep's own archive does not.
        """
        from gateway.session_authorities import active_authority  # read per call: tests replace the resolver
        from gateway.session_viewer_close import ended_without_a_close
        from gateway.session_viewer_automation import viewer_driven
        from hermes_cli.goals.manager import _get_session_db
        from persistence.core.identity import SessionId

        authority = active_authority(self)
        store = getattr(self, "session_store", None)
        entry = store.lookup_by_session_id(sid) if store is not None else None
        row = (db := _get_session_db()) and db.sessions.get(SessionId(sid))
        if row is None or (row.ended_at is not None
                           and not (for_goal and ended_without_a_close(row.end_reason))):
            # An ended chat is nobody's to wake, but a goal's: an orphan-ended chat still owns its goal
            # (nobody closed it), whereas a loop waits for a chat something opened again.
            return None, None
        if for_goal and row.archived and not row.auto_archived:
            return None, None  # its owner archived the chat on purpose: the goal is dormant, not due
        if entry is None and for_goal and row.ended_at is not None and authority is not None:
            # Boot restores open rows only, so a chat the orphan reaper stamped has no routing entry. Its
            # stored receipt still names the route, and the wait it left parked is the wake it was owed.
            _, entry = restorable_receipt(authority, admission_owner(authority, sid))
        if entry is None or entry.session_id != sid or entry.suspended:
            return None, None
        source = self._restored_source(entry)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        if source is None or viewer_driven(authority, source.chat_id):
            return None, None
        if profile and not getattr(source, "profile", None):
            source.profile = profile  # the injected turn's runtime scope, as ``_loop_route_source`` pins it
        return source, entry.session_key

    async def _parked_goal_wakeup(self, profile: str | None, warned_no_route: set) -> set[str]:
        """Resume every gateway-owned parked goal whose barrier has lifted, in this store.

        Returns the session ids whose wake was due but could not be delivered on this tick (refused,
        declined, busy). Their ``/loop`` tick is skipped: the loop's own check reads the barrier with
        ``settle=False``, so a wait that expires between the two scans is still this wake's."""
        from hermes_cli.goals import list_parked_goals

        deferred: set[str] = set()
        hits = await self._run_in_executor_with_context(list_parked_goals)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        for sid, _state in hits:
            try:
                deferred_here = await self._parked_goal_wake_one(sid, profile, warned_no_route)
            except Exception as exc:  # health: allow BLE001 -- one unreadable goal must not stop the scan
                logger.debug("goal wakeup for %s failed: %s", sid, exc)
                deferred_here = True
            if deferred_here:
                deferred.add(sid)
        return deferred

    async def _parked_goal_wake_one(self, sid: str, profile: str | None, warned_no_route: set) -> bool:
        """Wake ``sid``'s parked goal once its barrier has lifted; settle the barrier only after the wake.

        The barrier is read, never cleared, until a turn is actually committed: a refused admission or a
        route that cannot start a turn leaves it in place, so the next idle tick retries the wake. True
        reports exactly that deferral (a due wake this tick did not deliver)."""
        source, session_key = await self._run_in_executor_with_context(  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            self._unattended_source, sid, profile, True)
        if source is None:
            return False  # not this gateway's to wake: the loop scan decides for itself

        def due():
            """``(prompt, state)`` once the wait has lifted, else None. Off-loop, and READ-ONLY: settling the
            barrier is the caller's job, after the wake it decided on actually ran."""
            mgr = GoalManager(session_id=sid, default_max_turns=self._goal_max_turns_from_config())  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            state = mgr.state
            if state is None or state.status != "active" or not is_parked(state):
                return None  # cancelled, replaced or resumed since the scan
            if barrier_still(sid, state, resuming=True) is not False:
                return None  # a live delegation or an unexpired wait still holds it
            return mgr.next_continuation_prompt(), state

        wake = await self._run_in_executor_with_context(due)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        if wake is None or not wake[0]:
            return False  # nothing is due: the wait may be spent by whoever asks next
        prompt, state = wake
        adapter = self._delivery_adapter_for(source)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        if adapter is None and source.platform == Platform.LOCAL and session_key:
            # A restarted gateway registers the local adapter lazily: restoring the orphaned chat's
            # route is what puts it in the map, so the wake is not deferred forever.
            from gateway.session_local_recovery import restore_completion_route
            restore_completion_route(self, session_key)
            adapter = self._delivery_adapter_for(source)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        if adapter is None:
            if ("goal", sid) not in warned_no_route:
                warned_no_route.add(("goal", sid))
                logger.debug("goal wakeup: no adapter for platform %r (session %s, profile %s)",
                             getattr(source.platform, "value", source.platform), sid, profile)
            return True
        if self._wake_busy(session_key, adapter):
            return True  # a turn is in flight: its own post-turn judgment picks the goal up
        from agent.estop import check_paused

        # The wake's turn bypasses the inbound estop gate; leaving the barrier set keeps it parked.
        if check_paused("goal", logger):
            return True
        # A restarted gateway's egress routing is cold: warm it like every other revived wake.
        self._prime_revived_route(adapter, source)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        if state.max_turns > 0 and state.turns_used >= state.max_turns:
            # Past every gate the wake would have run under (adapter, idle, estop, route): the wait lifted
            # with every turn spent, so pause for the budget instead of queueing a continuation.
            decision = await self._run_in_executor_with_context(  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                self._pause_exhausted_goal_wait, sid)
            if decision is None:
                return False  # replaced, resumed or not due since the scan: nothing to retry
            logger.info("goal wakeup — %s paused on its turn budget after the wait lifted", sid)
            await self._send_goal_status_notice(source, decision["message"])  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            return False
        if not await self._dispatch_goal_wake(source, adapter, prompt, state, session_key, sid):
            return True  # nothing ran, so the barrier still stands and the next tick tries again
        logger.info("goal wakeup — resuming %s after its wait lifted", sid)
        waited = _barrier_fields(state)
        await self._run_in_executor_with_context(  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            self._settle_goal_wait, sid, waited)
        return False

    def _wake_busy(self, session_key: str | None, adapter) -> bool:
        """Whether a turn (queued or running) already owns this chat's idle boundary."""
        return bool(session_key and (
            session_key in getattr(self, "_running_agents", {})
            or session_key in getattr(adapter, "_active_sessions", {})
            or self._is_session_running(session_key)))  # ty: ignore[missing-attribute]  # GatewayRunner mixin

    def _pause_exhausted_goal_wait(self, sid: str) -> dict | None:
        """Persist the budget pause of a parked goal whose wait lifted with no turn left: a continuation
        would only burn a turn the goal has not got. READ-then-write under the manager's compare-and-set,
        so a goal another writer replaced since the scan is left untouched (None)."""
        from hermes_cli.goals.manager import BUDGET_PAUSE_PREFIX

        mgr = GoalManager(session_id=sid, default_max_turns=self._goal_max_turns_from_config())  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        state = mgr.state
        if (state is None or state.status != "active" or not is_parked(state)
                or not (0 < state.max_turns <= state.turns_used)
                or barrier_still(sid, state, resuming=True) is not False):
            return None  # resumed, replaced or still waiting: nothing of ours to pause
        with mgr.unless_replaced():
            mgr.pause(f"{BUDGET_PAUSE_PREFIX} ({state.turns_used}/{state.max_turns})")
        if mgr.superseded:
            return None
        return {"message": f"⏸ Goal paused — {state.turns_used}/{state.max_turns} turns used. "
                           f"Use /goal continue for {state.max_turns} more turns (or /goal continue <N>), "
                           "or /goal clear to stop."}

    def _settle_goal_wait(self, sid: str, waited: tuple) -> None:
        """Clear the barrier the dispatched wake was read from. A barrier another writer set since is kept,
        and the write is a compare-and-set: a ``/goal resume`` in flight is never re-parked."""
        mgr = GoalManager(session_id=sid, default_max_turns=self._goal_max_turns_from_config())  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        state = mgr.state
        if state is None or _barrier_fields(state) != waited:
            return
        with mgr.unless_replaced():
            mgr.stop_waiting()

    async def _dispatch_goal_wake(self, source, adapter, prompt: str, state, session_key: str | None,
                                  sid: str) -> bool:
        """Commit one idle parked-goal continuation; True once a turn is queued or running.

        Under a session authority it is admitted into that route's FIFO, exactly as a /loop tick or a
        heartbeat is: an idle scan runs outside any turn's admission, so the adapter's FIFO slot alone never
        wakes the chat. With no authority serving the route (or none that can borrow provenance) the adapter
        starts the turn itself, after the revived sender's authorization is re-checked."""
        from gateway.session_automation import GOAL_WAKE, admit_route_wake, goal_wake_round

        # The revived sender is authorized before BOTH paths: an authority admission borrows the route's
        # credentials, and the fallback builds a turn, so neither may run for someone who lost access
        # while the wait was parked. A local route's own viewers are the authorized surface already.
        if source.platform != Platform.LOCAL and not await self._authorize_source_prepared(  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                source, lambda: self._revived_sender_authorized(source, "goal", sid)):  # ty: ignore[missing-attribute]
            return False
        if self._wake_busy(session_key, adapter):
            return False  # a turn started meanwhile: its own post-turn judgment owns the boundary

        round_key = goal_round_key(state)

        def waiting(row) -> bool:  # runs inside the ordered admission write
            is_goal, row_round = goal_wake_round(row.request_id)
            # A pre-round (legacy) wake stands for any round: it is the one waiting.
            return (is_goal and row.principal_id == "automation:" + (session_key or "")
                    and (row_round == round_key or (row_round is None and row.payload.get("text") == prompt)))
        try:
            if await admit_route_wake(self, adapter, source, prompt, GOAL_WAKE,
                                      request_id=f"{round_key}:{uuid.uuid4().hex}", coalesce=waiting):
                return True
        except AuthorityRefusal as exc:
            logger.warning("goal wakeup: admission refused for %s (%s)", sid, exc.reason)
            return False
        except Exception:  # health: allow BLE001 -- the barrier is kept, so the next tick retries
            logger.warning("goal wakeup: admission failed for %s", sid, exc_info=True)
            return False
        return await self._goal_wake_classic_turn(source, adapter, prompt, round_key, session_key, sid)

    async def _goal_wake_classic_turn(self, source, adapter, prompt: str, round_key: str,
                                      session_key: str | None, sid: str) -> bool:
        """The adapter-path wake: a chat no authority serves gets its turn straight from the adapter."""
        if source.platform == Platform.LOCAL:
            return False  # a local chat's viewers own its turns: never a classic turn beside them
        if not getattr(adapter, "_message_handler", None):
            return False  # nothing on this adapter can start a turn for an idle chat
        # Internal like a /loop tick and a heartbeat wake: an automation turn, never a human reply (an
        # authority would refuse it as one, and the judge must not read it as the user's answer).
        event = self._synthetic_prompt_event(source, prompt, internal=True)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        event._goal_round = round_key
        if session_key:
            event.metadata["gateway_session_key"] = session_key
        # An admission receipt, not a handler returning: a draining/restarting gateway discards what it
        # accepts now, and this wake's barrier is what a refusal keeps parked for the retry after restart.
        from gateway.wake import WakeNotAccepted, admit_internal_event

        try:
            await admit_internal_event(adapter, event)
        except WakeNotAccepted as exc:
            logger.warning("goal wakeup for %s not accepted (%s); keeping the wait", sid, exc)
            return False
        return True
