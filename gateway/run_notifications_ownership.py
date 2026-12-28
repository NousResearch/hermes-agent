"""Completion ownership for GatewayRunner: the session a pinned completion belongs to.

Split out of ``gateway/run_notifications.py`` (itself split out of ``gateway/run.py``); bound onto
``GatewayRunner`` through ``GatewayNotificationsMixin``. A completion may be pinned to a delegate
child's execution transcript: ownership follows only ``model_config._delegate_from`` to the
human-facing session, shared by delivery preflight and route resolution, and no route moves until
that owner is proven.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional, Sequence, cast

from gateway.session import SessionEntry
from gateway.session_lifecycle import chat_owned, is_delegate_child_row
from persistence import STORE_FAILURES


def _delegate_parent(config) -> str:
    """The ``_delegate_from`` parent the provenance walk can climb to, or ``""`` (absent, blank or not a string)."""
    parent = config.get("_delegate_from")
    return parent if isinstance(parent, str) and parent.strip() else ""


def _is_execution_transcript(source, created_source, config) -> bool:
    """A markerless row is a subagent's execution transcript when it runs as one, or was created as one
    and no chat has since owned it: the peer stamp rewrites ``source`` to the chat platform, while
    ``/resume`` adoption and ``/new`` carry their own marker (``chat_owned``)."""
    return source == "subagent" or (created_source == "subagent" and not chat_owned(config))

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.run")

# Upper bound on the ``model_config._delegate_from`` chain walked by _resolve_async_delegation_session
# when canonicalizing a delegate child to its human-facing gateway parent (#92611). Real nesting is
# bounded far lower by delegation.max_spawn_depth (default 1); this only stops a corrupt chain from
# turning one completion event into an unbounded run of sequential session reads. Exceeding it is
# fail-closed, like every other unresolved provenance.
_MAX_DELEGATE_PROVENANCE_HOPS = 16


def _local_completion_card(evt: dict) -> dict[str, str]:
    """The card of a local process notice: the async-result card the in-process TUI wrote for a
    completion or async delegation (a gateway-side ``/review`` reports as one), and a liveness tick's
    one-line receipt. The claim's ``message.start`` carries it, and an idle classic CLI only opens a
    turn that has one. ``{}`` for a watch match."""
    from agent.completion_notices.rendering import (
        PROCESS_COMPLETE_DISPLAY_KIND, async_delegation_display_text, process_completion_display_text)
    evt_type = evt.get("type", "completion")
    if evt_type == "completion":
        return {"display_kind": PROCESS_COMPLETE_DISPLAY_KIND,
                "display_text": evt.get("_display_text") or process_completion_display_text([evt])}
    if evt_type == "async_delegation":
        return {"display_kind": "async_delegation_complete", "display_text": async_delegation_display_text(evt)}
    if evt_type == "heartbeat":
        # The wake stays machinery (no bubble, and a quiet tick may end in silence); the receipt lets an
        # idle CLI open the turn with one line and show the agent's reply.
        from gateway.response_filters import INTERNAL_NOTIFICATION_DISPLAY_KIND
        from agent.completion_notices.rendering import heartbeat_display_text
        return {"display_kind": INTERNAL_NOTIFICATION_DISPLAY_KIND, "display_text": heartbeat_display_text(evt)}
    from agent.completion_notices.rendering import WAKE_NOTICE_KINDS
    if (kind := WAKE_NOTICE_KINDS.get(evt_type)) is not None:  # an idle classic CLI opens only a turn with a card
        return {"display_kind": kind.display_kind, "display_text": kind.title(evt)}
    return {}


class GatewayNotificationOwnershipMixin:
    """Ownership proof and route resolution for pinned async and process completions."""

    def _prepare_carrier_reservation(self, evt, *, delegation=False):
        """Resolve the owning profile outside the lock; recheck the parent under it."""
        import contextvars

        from agent.runtime_scope import bind_profile_scope
        from agent.tool_result_carriers import prepare_reservation
        from gateway.config import Platform
        from gateway.run import _AGENT_PENDING_SENTINEL  # health: allow PLC0415 -- the run facade imports this ownership mixin

        kinds = {"async_delegation"} if delegation else {"completion", "watch_match"}
        if evt.get("type", "completion") not in kinds:
            return None
        session_key = str(evt.get("session_key") or "").strip()
        parent = (getattr(self, "_running_agents", None) or {}).get(session_key)
        if parent is None or parent is _AGENT_PENDING_SENTINEL:
            return None
        runner = cast(Any, self)
        source = runner._build_process_event_source(evt)
        if source is None or (not delegation and source.platform != Platform.LOCAL):
            return None
        with bind_profile_scope(runner._resolve_profile_home_for_source(source)):
            reserve = prepare_reservation(parent, evt)
            if reserve is None:
                return None
            scope = contextvars.copy_context()
        return lambda earlier: (
            (getattr(self, "_running_agents", None) or {}).get(session_key) is parent
            and scope.run(reserve, earlier)
        )

    async def _reserve_idle_async_delegation_events(self, registry) -> list[dict]:
        """Active parents retain ordinary notices; older provider-timed results may fall back."""
        from gateway.run import _AGENT_PENDING_SENTINEL  # health: allow PLC0415 -- the run facade imports this ownership mixin
        from agent.completion_notices.awaiting import release, take_ready
        from tools.process_completion_delivery import prepare_reservations, requeue_front, routing_lock

        def prepare(evt):
            return self._prepare_carrier_reservation(evt, delegation=True)

        def deferred(evt, earlier):
            session_key = str(evt.get("session_key") or "").strip()
            parent = (getattr(self, "_running_agents", None) or {}).get(session_key)
            if parent is _AGENT_PENDING_SENTINEL:
                return True
            reserve = reservations.get(id(evt))
            if reserve is not None and reserve(earlier):
                return True
            if parent is None:
                return False
            event_turn = str(evt.get("parent_turn_id") or "")
            same_active_turn = bool(event_turn and str(getattr(parent, "_active_turn_id", "") or "") == event_turn)
            # Only a provider-recognized hint may opt out of the active-parent hold.
            return reserve is None or same_active_turn

        reservations = await prepare_reservations(registry, prepare)
        idle_events: list[dict] = []
        with routing_lock(registry):
            snapshot = take_ready(registry.completion_queue, 0)
            kept: list[dict] = []
            try:
                for index, evt in enumerate(snapshot):
                    if evt.get("type") != "async_delegation" or deferred(evt, snapshot[:index]):
                        kept.append(evt)
                    else:
                        idle_events.append(evt)
            except Exception:
                requeue_front(registry, snapshot)
                release(snapshot)
                raise
            requeue_front(registry, kept)
            # The delivery task (or immediate requeue) ends the remaining holds.
            release(kept)
        return idle_events

    async def _resolve_compression_lineage_target(
        self, store_aio: Any, session_entry: Optional[SessionEntry], pinned_session_id: str,
    ) -> tuple[str, Optional[str]]:
        """Distinguish uncertain compression ownership from a proven foreign route."""
        try:
            target_session_id = await store_aio.lineage.tip(pinned_session_id)
            if not target_session_id or target_session_id == pinned_session_id:
                return "retry", None  # Rotation may not have published its continuation yet.
            tip_row = await store_aio.sessions.get(target_session_id)
            if tip_row is None or tip_row.ended_at:
                return "retry", None
            if session_entry is None or session_entry.session_id in {pinned_session_id, target_session_id}:
                return "deliver", target_session_id
            # Across several rotations, accept a stale route only when its own tip is the same live target.
            route_row = await store_aio.sessions.get(session_entry.session_id)
            if route_row is None:
                return "retry", None
            if route_row.ended_at and route_row.end_reason == "compression":
                route_tip = await store_aio.lineage.tip(session_entry.session_id)
                if not route_tip or route_tip == session_entry.session_id:
                    return "retry", None
                if route_tip == target_session_id:
                    return "deliver", target_session_id
        except Exception:
            logger.debug("Async-delegation compression ownership lookup failed for %s", pinned_session_id, exc_info=True)
            return "retry", None
        logger.warning(
            "Async-delegation completion for compression lineage %s -> %s "
            "does not own current route %s; dropping injection.",
            pinned_session_id, target_session_id, session_entry.session_id,
        )
        return "terminal", None

    async def _closed_local_target(
        self, store_aio: Any, entry: Optional[SessionEntry], pinned_session_id: str, pinned_row: Any,
    ) -> str:
        """The closed (/new, exit) physical session of a local conversation a completion is noted on
        (#134889 LC-7, ``session_completion_notes``), else ``""``. The pinned session, or the compression
        tip it rotated to, must be the one the conversation's route still names: a local /new opens a new
        route, so the replacement never matches, and messaging routes never qualify. Only a close ends a
        local tip (``session.detach {end_reason}`` stamps the client's own reason: ``cli_close``,
        ``tui_close``, ``tui_shutdown``...), so any end but compression is one."""
        from gateway.config import Platform
        if entry is None or entry.platform != Platform.LOCAL or pinned_row is None:
            return ""
        target, row = pinned_session_id, pinned_row
        if row.end_reason == "compression":
            try:
                target = await store_aio.lineage.tip(pinned_session_id)
                row = await store_aio.sessions.get(target) if target == entry.session_id else None
            except STORE_FAILURES:
                logger.debug("Closed local tip lookup failed for %s", pinned_session_id, exc_info=True)
                return ""  # the compression path below defers it
        if (target != entry.session_id or row is None or not row.ended_at
                or row.end_reason == "compression"):
            return ""
        return target

    async def _lookup_completion_owner(self, session_id: str, current_session_id: str, session_key: str):
        """Nonmutating delegation proof shared by preflight and route resolution.

        A current route is an ownership boundary unless it names a subagent row no chat owns: the turn's
        route heal moves off such a row, so the walk climbs a marked one's marker and drops the rest.
        Generic parent pointers also describe compression and branches; only
        ``_delegate_from`` authorizes walking out of an execution transcript.
        """
        from gateway.run import _USER_BOUNDARY_END_REASONS
        # The stale worker row the route names, once the walk climbs past it. Admission checks the route as
        # saved, before the turn heals it, so a deliverable completion names that row instead of the owner.
        saved_route: Optional[tuple[str, Any]] = None
        # The route row the turn's heal proves an owner from ("" = one it can prove none from).
        proof_route = ""

        def deliver(owner_id, owner_row):
            return ("deliver", *saved_route) if saved_route else ("deliver", owner_id, owner_row)

        store = cast(Any, self).persistence
        if store is None:
            return "retry", session_id, None
        seen = set()
        for hops in range(_MAX_DELEGATE_PROVENANCE_HOPS + 1):
            if session_id in seen:
                return "terminal", session_id, None
            seen.add(session_id)
            try:
                row = await store.aio.sessions.get(session_id)
            except Exception:
                logger.debug("Completion ownership lookup failed for %s", session_id, exc_info=True)
                return "retry", session_id, None
            if row is None:
                return "terminal", session_id, None
            # User closure is a boundary at EVERY hop, including execution rows.
            # Ordinary delegate completion may still follow provenance to its owner.
            if row.ended_at and row.end_reason in _USER_BOUNDARY_END_REASONS:
                verdict = await self._taken_over_chat_verdict(session_key, proof_route, session_id, row)
                return deliver(session_id, row) if verdict[0] == "deliver" else verdict
            config = row.model_config
            if session_id == current_session_id:
                if not is_delegate_child_row({"model_config": config, "created_source": row.created_source}):
                    return deliver(session_id, row)
                # A route still naming a subagent row no chat owns is a stale capture: the turn's route
                # self-heal moves off it and walks its marker to the parent, so a markerless row is dropped
                # and a marked one is deliverable only while that parent is, within the same hop budget.
                parent = _delegate_parent(config)
                if not parent or hops == _MAX_DELEGATE_PROVENANCE_HOPS:
                    return "terminal", session_id, row
                saved_route, proof_route = (session_id, row), session_id
                current_session_id, session_id = "", parent
                continue
            # A hop compressed into the current route is its conversation (a resumed delegate run), as
            # admission rules: climbing past it would reach the parent the run was spawned from. A tip no
            # chat owns is a stale capture the turn heals off, so it is checked as the current route.
            if current_session_id and row.end_reason == "compression":
                try:
                    if await store.aio.lineage.tip(session_id) == current_session_id:
                        tip = await store.aio.sessions.get(current_session_id)
                        if tip is None or not is_delegate_child_row(
                                {"model_config": tip.model_config, "created_source": tip.created_source}):
                            return deliver(session_id, row)
                        parent = _delegate_parent(config)
                        if _delegate_parent(tip.model_config) or not parent or hops == _MAX_DELEGATE_PROVENANCE_HOPS:
                            session_id = current_session_id
                            continue
                        # A tip that lost this row's marker proves no owner, so the turn heals off it to the chat
                        # recovery picks, and resolves this row by its own marker: climb it, admitting this row.
                        saved_route, current_session_id, session_id = (session_id, row), "", parent
                        continue
                except Exception:
                    logger.debug("Completion compression lookup failed for %s", session_id, exc_info=True)
                    return "retry", session_id, None
            if proof_route and chat_owned(config) and _delegate_parent(config):
                # The turn's heal climbs only subagent rows, so it stops at a row the chat owns (a worker the user
                # resumed) instead of following its marker to the chat /resume closed: the owner, when proven.
                verdict = await self._healed_owner_verdict(session_key, proof_route, session_id, row)
                return deliver(session_id, row) if verdict[0] == "deliver" else verdict
            if "_delegate_from" not in config:
                if _is_execution_transcript(row.source, row.created_source, config):
                    return "terminal", session_id, row
                return deliver(session_id, row)
            parent = _delegate_parent(config)
            if not parent or hops == _MAX_DELEGATE_PROVENANCE_HOPS:
                return "terminal", session_id, None
            session_id = parent
        return "terminal", session_id, None

    async def _taken_over_chat_verdict(self, session_key: str, proof_route: str, session_id: str, row):
        """The completion walk's verdict on *row*, a chat closed at a user boundary. A chat a stale worker
        route took over ended session_switch at the takeover; it is the owner (``"deliver"``) only when the
        turn's route heal will hand the route back to it, proved from the route row *proof_route* names."""
        if not (proof_route and row.end_reason == "session_switch"):
            return "terminal", session_id, row
        return await self._healed_owner_verdict(session_key, proof_route, session_id, row)

    async def _healed_owner_verdict(self, session_key: str, proof_route: str, session_id: str, row):
        """``"deliver"`` when the turn's route heal hands the route off the worker row *proof_route* back to
        *session_id*, ``"terminal"`` when it will not, ``"retry"`` when the proof could not be read."""
        session_store = cast(Any, self).session_store
        route = session_store._entries.get(session_key) if session_key else None
        # The turn resets a suspended route to a fresh session instead of handing it back.
        if route is not None and session_store._route_reset_reason(route):
            return "terminal", session_id, row
        try:
            restored = await cast(Any, self).async_session_store._poisoned_route_owner(session_key, proof_route)
        except Exception:
            logger.debug("Completion takeover proof failed for %s", proof_route, exc_info=True)
            return "retry", session_id, None
        return ("deliver" if restored == session_id else "terminal"), session_id, row

    async def _watch_pin_gone(self, evt: dict, refusal: str, *, log: bool = True) -> bool:
        """True (logged once with ``log``) when a refused notice is pinned to a permanently-gone session.

        The session authority admits a notice only into its pinned session or that session's
        compression continuation, so after /new it refuses the notice on every retry and the drain
        would spin on it (#141562). This is the completion pre-flight's verdict, applied after the
        refusal. A dropped notice is gone for good; a /resume reopens the pinned session, so the
        process's later notices are admitted again.
        """
        pinned = str(evt.get("parent_session_id") or "").strip()
        if not pinned:
            return False
        session_key = str(evt.get("session_key") or "")
        verdict, _owner, _target = await cast(Any, self)._classify_completion_owner(pinned, session_key)
        if verdict != "terminal":
            return False
        if not log:
            return True
        logger.warning(
            "Dropping %s notification of process %s: pinned session %s is permanently gone (closed "
            "at a user boundary such as /new, or no longer an owner); the route now runs %s and "
            "refuses it (%s). Output remains available via process(action='log').",
            evt.get("type") or "watch", evt.get("session_id") or "<unknown>", pinned,
            cast(Any, self).session_store.peek_session_id(session_key) or "<none>", refusal,
        )
        return True

    async def _resolve_async_delegation_session(
        self, session_entry: SessionEntry, pinned_session_id: str, proven_session_id: str = "",
        completion_ids: Sequence[str] = (),
    ) -> Optional[SessionEntry]:
        """Resolve an async completion to its verified owning gateway session.

        Follow compression-rotation lineage (parent row ended, child continues), but never let a
        late completion override an unrelated /new or restored route. Unknown ownership fails
        closed; the result stays in the delegation records. An owner that cannot be confirmed right
        now (``retry``) sends the completions admitted with the event back to the delivery queue.

        A pinned *delegate* row is likewise canonicalized to its human-facing parent through
        ``model_config._delegate_from`` before any route check or mutation (#92611). Unresolvable
        provenance — a cycle, a missing parent, a malformed config, or a chain longer than
        ``_MAX_DELEGATE_PROVENANCE_HOPS`` — drops the injection rather than falling back to the
        current route entry. That is deliberate: routing an internal child's output into a session
        whose ownership was never verified is the same class of defect this canonicalization fixes,
        and the completion remains readable in the delegation records either way.
        """
        from gateway.run import _USER_BOUNDARY_END_REASONS
        store = cast(Any, self).persistence
        if store is None:
            logger.warning(
                "Async-delegation completion has no session database; "
                "dropping injection (#55578 fail-closed)."
            )
            return None
        if proven_session_id and proven_session_id == session_entry.session_id:
            # Admission already settled the durable claim on this proof; another read could only lose it.
            return session_entry
        # Snapshot before ownership awaits: a concurrent /stop or /new wins.
        run_generation = self._current_session_run_generation(session_entry.session_key)
        verdict, pinned_session_id, pinned_row = await self._lookup_completion_owner(
            pinned_session_id, session_entry.session_id, session_entry.session_key,
        )
        if verdict != "deliver" or pinned_row is None:
            return await self._requeue_uncertain_completion(verdict, completion_ids)
        target_session_id = pinned_session_id
        follows_compression = False
        if pinned_row.ended_at:
            _end_reason = str(pinned_row.end_reason or "")
            if _end_reason in _USER_BOUNDARY_END_REASONS:
                logger.warning(
                    "Async-delegation completion pinned to user-closed session %s "
                    "(end_reason=%r); dropping injection instead of resurrecting it "
                    "(#55578 fail-closed).", pinned_session_id, _end_reason,
                )
                return None
            if _end_reason != "compression":
                # Idle/timeout end (scale-to-zero norm): the chat route is still valid, so deliver to its
                # current session rather than drop (the row would be acked then silently lost).
                logger.info(
                    "Async-delegation completion pinned to %s-ended session %s; "
                    "retargeting to the chat's current session %s.",
                    _end_reason or "idle", pinned_session_id, session_entry.session_id,
                )
                return session_entry
            follows_compression = True
            verdict, target_session_id = await self._resolve_compression_lineage_target(
                store.aio, session_entry, pinned_session_id,
            )
            if verdict != "deliver" or target_session_id is None:
                return await self._requeue_uncertain_completion(verdict, completion_ids)
        if target_session_id == session_entry.session_id:
            return session_entry
        prior_session_id = session_entry.session_id
        if not self._is_session_run_current(session_entry.session_key, run_generation):
            logger.warning(
                "Async-delegation completion for routing key %s was invalidated while resolving pinned "
                "session %s; leaving the route on %s and dropping injection.",
                session_entry.session_key, pinned_session_id, prior_session_id,
            )
            return None
        if follows_compression:
            switched = await self.async_session_store.advance_compression_session(
                session_entry.session_key, prior_session_id, target_session_id,
            )
        else:
            # CAS on the session this completion resolved against: a route replaced meanwhile
            # (/new, /resume) wins over the stale completion.
            switched = await self.async_session_store.switch_session(
                session_entry.session_key, target_session_id, expected_session_id=prior_session_id,
            )
        if switched is None:
            logger.warning(
                "Async-delegation completion could not bind routing key %s to "
                "owning session %s (route moved or unknown); dropping injection.",
                session_entry.session_key, target_session_id,
            )
            return None
        logger.info(
            "Pinned async-delegation completion to owning session %s (was %s) for routing key %s (#57498)",
            target_session_id, prior_session_id, session_entry.session_key,
        )
        return switched

    async def _requeue_uncertain_completion(self, verdict: str, completion_ids: Sequence[str]) -> None:
        """Offer admitted completions again when the turn could not confirm their owner (``retry``),
        so the next delivery re-runs the pre-flight; boundary verdicts stay dropped."""
        if verdict != "retry" or not completion_ids:
            return
        from agent.subagents.background import requeue_admitted_completion
        from terminal_backends.process_registry import process_registry
        runner = cast(Any, self)
        with runner._completion_delivery_lock:
            for delegation_id in completion_ids:
                runner._completion_deliveries_delivered.pop(("async_delegation", delegation_id, ""), None)
        for delegation_id in completion_ids:
            try:
                requeued = await asyncio.to_thread(
                    requeue_admitted_completion, delegation_id, process_registry.completion_queue)
            except Exception:
                logger.debug("Could not requeue admitted completion %s", delegation_id, exc_info=True)
                requeued = False
            logger.warning(
                "Async-delegation completion %s: owner not confirmed after admission; %s.", delegation_id,
                "offered again" if requeued else "not offered again (result remains queryable)",
            )
