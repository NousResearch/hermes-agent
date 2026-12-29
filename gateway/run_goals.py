"""Goal/heartbeat continuation, post-turn hooks and loop-wakeup watcher methods for GatewayRunner.

Split out of ``gateway/run.py``; bound onto ``GatewayRunner`` via the MRO.
``gateway.run`` internals are imported lazily inside method bodies (import cycle),
so ``patch("gateway.run.X")`` keeps intercepting them at call time.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import logging
import time
import uuid
from contextlib import nullcontext, suppress
from typing import TYPE_CHECKING, Any, Optional, cast

from agent import auxiliary_client
from gateway.config import Platform
from gateway.delivery import prime_revived_egress
from gateway.run_loop_acceptance import LOOP_TICK_METADATA, claim_of_identity, loop_tick_id
from gateway.platforms.event import MessageEvent, MessageType
from persistence.core.errors import AuthorityRefusal
from session_rules.automation import DEFAULT_MAX_TURNS, goal_round_key

if TYPE_CHECKING:  # string annotations only; never imported at runtime (cycle)
    from gateway.run import GatewayRunner
    from gateway.run_turn_runner import TurnRunner

# Log-record parity with the origin module.
# A queued tick's admission commits right after its claim is saved; never release a claim younger than this.
_QUEUED_TICK_GRACE_SECONDS = 30.0

logger = logging.getLogger("gateway.run")


def _goal_reply(event: Any, is_internal: bool) -> str | tuple[tuple[int, str], ...]:
    """The human portion of this turn, never a gateway wake, hidden prompt or prior transcript row."""
    from gateway.response_filters import display_kind_for_event
    if (event is None or is_internal or getattr(event, "inherit_channel_pin", False)
            or display_kind_for_event(event) or (getattr(event, "metadata", None) or {}).get("turn_author")):
        return ""
    reply = getattr(event, "_goal_reply", None)
    if reply is not None:
        return reply
    reply = getattr(event, "text", None)
    return reply if isinstance(reply, str) else ""


class GatewayGoalsMixin:
    """Goal/heartbeat continuation, post-turn hooks and loop-wakeup watcher methods for GatewayRunner."""

    # ── /goal — persistent cross-turn goals (Ralph-style loop) ──────────
    def _goal_max_turns_from_config(self) -> int:
        """Configured /goal turn budget. GatewayRunner.config is a GatewayConfig dataclass, so the
        top-level ``goals`` block is only reachable via hermes_cli.config.load_config()."""
        try:
            goals_cfg = (
                (self.config or {}).get("goals", {})
                if isinstance(self.config, dict)
                else getattr(self.config, "goals", {}) or {}
            )
            if not goals_cfg:
                from hermes_cli.config import load_config

                goals_cfg = (load_config() or {}).get("goals") or {}
            return int(goals_cfg.get("max_turns", DEFAULT_MAX_TURNS) or DEFAULT_MAX_TURNS)
        except Exception:
            return DEFAULT_MAX_TURNS

    async def _warm_goals_session_db(self, label: str) -> None:
        """Warm the goals SessionDB cache off-loop (best-effort): a cold cache runs the state.db
        init on the loop thread and freezes the loop. The executor hop keeps the profile home
        override alive under multiplex; a failed warm-up is a bounded stall, never a crash."""
        try:
            from hermes_cli.goals.manager import _get_session_db as _warm_goals_db

            await self._run_in_executor_with_context(_warm_goals_db)
        except Exception as exc:
            logger.warning("%s: session DB warm-up failed: %s", label, exc)

    async def _session_entry_for_manager(self, event: MessageEvent, label: str):
        """Session entry for a /goal or /heartbeat manager, or None when lookup fails. Warms the
        SessionDB cache first (a cold cache drops the first write while the reply claims it was
        set). Internal events never touch activity (idle/daily reset clock)."""
        await self._warm_goals_session_db(label)
        try:
            session_entry = await self.async_session_store.get_or_create_session(
                event.source, touch_activity=not bool(getattr(event, "internal", False)),
            )
        except Exception as exc:
            logger.debug("%s: session lookup failed: %s", label, exc)
            return None
        return session_entry if getattr(session_entry, "session_id", None) else None

    async def _manager_for_event(self, event: MessageEvent, kind: str, load):
        """``(manager, session_entry)`` for *kind* ("goal"/"heartbeat"), or ``(None, None)``.
        ``load()`` imports the manager class and returns a ``session_id -> manager`` factory."""
        try:
            factory = load()
        except Exception as exc:
            logger.debug("%s manager unavailable: %s", kind, exc)
            return None, None
        session_entry = await self._session_entry_for_manager(event, f"{kind} manager")
        if session_entry is None:
            return None, None
        return factory(session_entry.session_id), session_entry

    async def _get_goal_manager_for_event(self, event: MessageEvent):
        """Return ``(GoalManager, session_entry)`` for this event, or ``(None, None)``."""
        def _load():
            from hermes_cli.goals import GoalManager
            max_turns = self._goal_max_turns_from_config()
            return lambda sid: GoalManager(session_id=sid, default_max_turns=max_turns)
        return await self._manager_for_event(event, "goal", _load)

    async def _get_heartbeat_manager_for_event(self, event: MessageEvent):
        """Return ``(HeartbeatManager, session_entry)`` for this event, or ``(None, None)``."""
        def _load():
            from hermes_cli.heartbeat import HeartbeatManager
            return lambda sid: HeartbeatManager(session_id=sid)
        return await self._manager_for_event(event, "heartbeat", _load)

    @staticmethod
    def _synthetic_prompt_event(source: Any, text: str, *, internal: bool = False) -> MessageEvent:
        """Build the TEXT event used to inject a goal/heartbeat/loop prompt into a session.

        The stored source's ``message_id`` is the message that registered the watch; a synthetic
        prompt is not a reply to it, so it is dropped or every progress bubble and final reply
        would quote that stale message (Telegram DM topics route anchorless via the topic id).
        ``replace_source`` keeps the receiving-adapter provenance native admission reads.
        """
        from gateway.session_identity import replace_source
        source = replace_source(source, message_id=None) if getattr(source, "message_id", None) else source
        return MessageEvent(
            text=text, message_type=MessageType.TEXT, source=source, internal=internal,
            inherit_channel_pin=True,
        )

    def _register_heartbeat_watch(self, quick_key: str, source: Any, session_id: str) -> None:
        """Track the canonical route and start the restart-recoverable poller."""
        watch = getattr(self, "_heartbeat_watch", None)
        if watch is None:
            watch = self._heartbeat_watch = {}
        watch[quick_key] = (source, session_id)
        self._start_heartbeat_poller()

    def _unregister_heartbeat_watch(self, quick_key: str) -> None:
        (getattr(self, "_heartbeat_watch", None) or {}).pop(quick_key, None)

    async def _heartbeat_poll_once(self, watch: dict) -> None:
        """Wake each idle watched session once; leave busy sessions' ticks unclaimed."""
        for quick_key, (source, session_id) in list(watch.items()):
            try:
                with self._profile_scope_for_source(source):
                    await self._heartbeat_poll_watch(watch, quick_key, source, session_id)
            except Exception as exc:
                logger.debug("heartbeat poll for %s failed: %s", quick_key, exc)

    async def _heartbeat_poll_watch(self, watch, quick_key, source, session_id):
        await self._warm_goals_session_db("heartbeat poll")
        store = getattr(self, "session_store", None)
        if store is not None:
            current = store.peek_session_id(quick_key)
            if not current:
                watch.pop(quick_key, None)
                return
            session_id = current
            watch[quick_key] = (source, session_id)
        adapter = self._delivery_adapter_for(source)
        from gateway.session_local import LocalSessionAdapter
        from gateway.session_viewer_automation import viewer_driven
        local = isinstance(adapter, LocalSessionAdapter)
        # A local chat has no message handler: its owner admits the tick (``admit_heartbeat``).
        if adapter is None or not (adapter._message_handler or local):
            return
        if local and viewer_driven(adapter.authority, source.chat_id, "viewer_heartbeat"):
            return  # the classic CLI's watchdog fires it: that CLI paints only the turns it submits
        # Both lanes below answer through this adapter: warm a Relay's egress routing first.
        self._prime_revived_route(adapter, source)
        # Under an authority the tick is admitted to its FIFO. A route that has committed no human
        # input yet (only slash commands) gives that admission no provenance to borrow, and the
        # authority refuses a non-internal synthetic event too: the tick runs as an internal turn
        # there, as a /loop tick does when ``admit_route_wake`` declines.
        internal = False
        if getattr(self, 'session_authority', None) is not None:
            from gateway.run_heartbeat_acceptance import admit_heartbeat
            if await admit_heartbeat(self, adapter, source, session_id, quick_key):
                return
            if not await self._authorize_source_prepared(  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                    source, lambda: self._revived_sender_authorized(source, "heartbeat", session_id)):
                return  # an internal turn skips the inbound allowlist: re-check the saved sender
            internal = True
        if (
            self._is_session_running(quick_key)
            or quick_key in adapter._active_sessions
            or self._queue_depth(quick_key, adapter=adapter) > 0
        ):
            return  # keep missed intervals due until user work has drained
        from agent.estop import check_paused

        if check_paused("heartbeat", logger):
            return  # `hermes pause`: leave the tick unclaimed so it fires after `hermes resume`
        from hermes_cli.heartbeat import HeartbeatManager

        mgr = HeartbeatManager(session_id=session_id)
        if not mgr.has_heartbeat():
            watch.pop(quick_key, None)
            return
        prompt = mgr.due_prompt()
        if not prompt:
            return
        event = self._synthetic_prompt_event(source, prompt, internal=internal)
        event.metadata["gateway_session_key"] = quick_key
        event._heartbeat_execution_started = False
        # Provenance read by display_kind_for_event / the turn's quiet surfaces; without an
        # authority the event stays non-internal so authorization and the emergency stop still apply.
        event._heartbeat_session_id = session_id
        # A pinned route skips topic recovery: no await between the idle
        # check and adapter claim. FIFO alone never wakes an idle session.
        try:
            await adapter.handle_message(event)
        finally:
            task = getattr(adapter, "_session_tasks", {}).get(quick_key)
            if task is not None:
                from gateway.run_heartbeat_acceptance import settle_heartbeat_attempt
                task.add_done_callback(lambda done: settle_heartbeat_attempt(event, mgr))
            elif quick_key not in adapter._active_sessions:
                mgr.abandon_fire()

    def _revived_sender_authorized(self, source: Any, kind: str, session_id: str) -> bool:
        """Whether the sender who saved this heartbeat or /loop may still start turns. Its internal
        turn bypasses the inbound allowlist, so a sender the operator has since removed is re-checked
        here with the same rule an ordinary message meets; a refusal is logged once per session."""
        if self._is_user_authorized_for_source(source):
            return True
        warned = self.__dict__.setdefault("_revived_unauthorized_warned", set())
        if (kind, session_id) not in warned:
            warned.add((kind, session_id))
            logger.warning("%s for session %s not fired: its sender is no longer authorized on %s",
                           kind, session_id, getattr(getattr(source, "platform", None), "value", "?"))
        return False

    @staticmethod
    def _prime_revived_route(adapter: Any, source: Any) -> None:
        """Warm *adapter*'s per-chat egress routing (a Relay's) before a prompt revived from saved
        state (heartbeat, /loop wakeup) answers through it. Those caches fill only on live inbound,
        so after a restart the reply would leave without the chat's ``user_id`` and be declined."""
        prime_revived_egress(adapter, MessageEvent(text="", source=source))

    def _start_heartbeat_poller(self) -> None:
        """Start the single gateway-wide heartbeat poll task (idempotent)."""
        existing = getattr(self, "_heartbeat_poll_task", None)
        if existing is not None and not existing.done():
            return

        from hermes_cli.heartbeat import POLL_SECONDS

        async def _poll_loop():
            while True:
                await asyncio.sleep(POLL_SECONDS)
                from gateway.run_heartbeat_restore import restore_heartbeat_watches
                await restore_heartbeat_watches(self)
                watch = getattr(self, "_heartbeat_watch", None)
                if watch:
                    await self._heartbeat_poll_once(watch)

        try:
            task = self._heartbeat_poll_task = asyncio.create_task(_poll_loop())
            # PERMANENT once started (infinite loop) — tag it like a _spawn_supervised watcher so
            # _scale_to_zero_has_live_background_work() doesn't treat the gateway as busy forever.
            task._hermes_supervised_watcher = True  # type: ignore[attr-defined]
            _bg = getattr(self, "_background_tasks", None)
            if _bg is not None:
                _bg.add(task)
                task.add_done_callback(_bg.discard)
        except Exception:
            logger.debug("Failed to start heartbeat poller", exc_info=True)

    def _goal_notice_adapter(self, source: Any):
        adapter = self._delivery_adapter_for(source)
        if not adapter:
            logger.debug("goal continuation: no adapter for %s", getattr(source, "platform", None))
        return adapter

    async def _send_goal_status_notice(self, source: Any, message: str) -> None:
        """Send a /goal judge status line back to the originating chat/thread."""
        if getattr(source, "platform", None) == Platform.LOCAL:
            # The local adapter's send is a no-op (viewers read the event stream): main's TUI
            # painted the verdict from ``status.update {kind: goal}``.
            from gateway.session_authorities import active_authority
            authority = active_authority(self)
            live = authority.sessions.get(source.chat_id) if authority is not None else None
            if live is not None:
                live.event_stream.publish(source.chat_id, {"kind": "goal", "text": message},
                                          event_type="status.update")
            return
        adapter = self._goal_notice_adapter(source)
        if not adapter:
            return
        metadata = None
        with suppress(Exception):
            metadata = self._thread_metadata_for_source(source)
        result = await adapter.send(source.chat_id, message, metadata=metadata)
        if result is not None and not getattr(result, "success", True):
            logger.warning(
                "goal continuation: status send failed: %s", getattr(result, "error", "unknown error"),
            )

    async def _defer_goal_status_notice_after_delivery(
        self, source: Any, message: str, *, run_generation: int | None = None,
    ) -> None:
        """Send a /goal status line after the main response is delivered.

        The adapter sends the agent response after this caller returns, so for reading order use
        its one-shot post-delivery callback when available, else deliver directly (never drop).
        """
        adapter = self._goal_notice_adapter(source)
        if not adapter:
            return

        async def _deliver() -> None:
            try:
                await self._send_goal_status_notice(source, message)
            except Exception as exc:
                logger.warning("goal continuation: status send failed: %s", exc, exc_info=True)

        session_key = None
        with suppress(Exception):
            session_key = self._session_key_for_source(source)
        if session_key and hasattr(adapter, "register_post_delivery_callback"):
            try:
                # Authority-run busy follow-ups have no per-turn adapter guard. Their own
                # event's generation must win over the shared guard (or lack of one), or this
                # /goal notice turns a generated bubble-cleanup slot into a generationless one.
                generation = run_generation
                if generation is None:
                    active = getattr(adapter, "_active_sessions", {}).get(session_key)
                    generation = getattr(active, "_hermes_run_generation", None) if active is not None else None
                adapter.register_post_delivery_callback(session_key, _deliver, generation=generation)
                return
            except Exception as exc:
                logger.debug("goal continuation: post-delivery callback registration failed: %s", exc)
        await _deliver()

    async def _post_turn_manager(self, session_entry: Any, label: str, module: str, load):
        """Shared head of the post-turn hooks: ``load()`` imports the manager module and returns a
        ``session_id -> manager`` factory; None when unavailable / no session id. Warms the
        SessionDB cache first — a cold cache at the turn boundary drops the read/write."""
        try:
            factory = load()
        except Exception as exc:
            logger.debug("%s: %s module unavailable: %s", label, module, exc)
            return None
        sid = getattr(session_entry, "session_id", None) or ""
        if not sid:
            return None
        await self._warm_goals_session_db(label)
        # The manager loads its state from state.db on construction: off the loop, in this scope.
        return await asyncio.to_thread(factory, sid)

    def _goal_judge_runtime(self, source: Any, session_key: Optional[str]):
        """Bind the session's own route for a goal judge that runs after its turn (#170166).

        Auxiliary ``auto`` follows the live main runtime, which only a running turn binds; the post-turn
        judge (/goal verdicts, /loop --until) would otherwise fall back to the config default even while
        this chat runs elsewhere. A pinned ``auxiliary.goal_judge.provider`` needs no session route, so it
        still judges when the session's credentials are unusable. Call it on the executor thread."""
        provider, *_ = auxiliary_client._resolve_task_provider_model("goal_judge")
        if provider != "auto":
            return nullcontext()
        try:
            model, runtime = self._resolve_session_agent_runtime(  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                source=source, session_key=session_key, record_notice=False,
            )
        except AuthorityRefusal as exc:
            logger.warning("Goal judge skipped: session runtime refused (%s)", exc.reason)
            raise
        except RuntimeError:
            # Fall back to config without inheriting another session's runtime.
            logger.warning("Goal judge: session runtime resolution failed, falling back to configured defaults",
                           exc_info=True)
            return auxiliary_client.scoped_runtime_main({})
        return auxiliary_client.scoped_runtime_main({**runtime, "model": model})

    async def _post_turn_goal_continuation(
        self, *, session_entry: Any, source: Any, final_response: str,
        run_generation: int | None = None, turn_received_at: float | None = None, stop_epoch: int | None = None,
        user_message: str | tuple[tuple[int, str], ...] = "",
    ) -> None:
        """Run the goal judge after a gateway turn (AFTER delivery) and, if still active, enqueue a
        continuation through the adapter FIFO so a simultaneous real user message takes priority.
        A goal set after the turn arrived (a local mid-run /goal) is not judged by it: its client
        submits the kickoff once the turn settles."""
        def _load():
            from hermes_cli.goals import GoalManager
            max_turns = self._goal_max_turns_from_config()
            return lambda sid: GoalManager(session_id=sid, default_max_turns=max_turns)

        mgr = await self._post_turn_manager(session_entry, "goal continuation", "goals", _load)
        # A goal paused waiting on the user is judged too: this reply may clear its blocker.
        if mgr is None or not mgr.judges_after_turn():
            return
        if turn_received_at is not None and turn_received_at < mgr.state.created_at:
            return

        # A claimed event is constructed at dequeue. Only its original admission order
        # tells us which parts were sent after the question, including across restarts.
        if isinstance(user_message, tuple):
            mark = mgr.state.blocker_seq if mgr.awaiting_user() else 0
            user_message = "\n\n".join(text for seq, text in user_message
                                       if mark is not None and seq > mark and isinstance(text, str))
        elif mgr.awaiting_user() and not mgr.state.accepts_reply_at(turn_received_at):
            user_message = ""

        # judge_goal() is a synchronous aux-LLM HTTP call (10-40 s; would block Discord heartbeats).
        # _run_in_executor_with_context carries the profile secret scope / aux runtime contextvars
        # without which aux credential resolution fails under multiplexing.
        def judge():  # a goal replaced while the judge ran keeps its row: no stale save or continuation
            with self._goal_judge_runtime(source, getattr(session_entry, "session_key", None)), mgr.unless_replaced():
                result = mgr.evaluate_after_turn(
                    final_response or "", user_initiated=bool(user_message), user_message=user_message,
                )
                if mgr.superseded:
                    return mgr.continue_after_edit(result) or result
                return result
        decision = await self._run_in_executor_with_context(
            judge,
        )
        if mgr.superseded:
            return
        msg = decision.get("message") or ""
        # Deferred until the visible final response is delivered, else "✓ Goal achieved" precedes it.
        if msg and source is not None:
            await self._defer_goal_status_notice_after_delivery(
                source, msg, run_generation=run_generation)
        prompt = decision.get("continuation_prompt") or ""
        if not decision.get("should_continue") or not prompt or source is None:
            return
        await self._queue_goal_continuation(source, prompt, mgr.state, stop_epoch)

    async def _queue_goal_continuation(self, source: Any, prompt: str, state: Any, stop_epoch: int | None) -> None:
        """Leave at most ONE continuation waiting per session and goal round: a trigger finding one
        already queued is coalesced into it. A started continuation is no longer waiting, so it never
        blocks the successor its own post-turn judgment asks for."""
        runner = cast("GatewayRunner", self)
        round_key = goal_round_key(state)
        _quick_key = runner._session_key_for_source(source)
        from gateway.session_ingress import executing_admission
        if stop_epoch is not None and runner._route_stop_epoch(_quick_key) != stop_epoch:
            return
        # A recovered turn or delegation report has no adapter task to drain a follow-up.
        if source.platform == Platform.LOCAL or (executing_admission.get() and source.platform != Platform.API_SERVER):
            from gateway.session_automation import admit_route_wake, goal_wake_round

            def waiting(row) -> bool:  # runs inside the ordered admission write
                is_goal, row_round = goal_wake_round(row.request_id)
                # A pre-round (legacy) wake stands for any round: it is the one waiting.
                return (is_goal and row.principal_id == "automation:" + _quick_key
                        and (row_round == round_key or (row_round is None and row.payload.get("text") == prompt)))
            try:
                if await admit_route_wake(self, runner._delivery_adapter_for(source), source, prompt, "goal-continuation",
                                          request_id=f"{round_key}:{uuid.uuid4().hex}", coalesce=waiting, stop_epoch=stop_epoch):
                    return
            except Exception:  # health: allow BLE001 -- best-effort like the FIFO enqueue below; traceback logged
                logger.warning("goal continuation: admission failed", exc_info=True)
                return
            # Only a direct adapter handler without committed provenance needs the fallback.
            if source.platform == Platform.LOCAL or not runner._adapter_drains_after_turn(_quick_key):
                return
        # Enqueue via the adapter's FIFO so a user message already in flight preempts naturally.
        try:
            adapter = runner._delivery_adapter_for(source)
            if not adapter or not _quick_key:
                return
            pending = getattr(adapter, "_pending_messages", {}).get(_quick_key)
            # Check and enqueue in one loop step: nothing can admit a second one in between.
            if any(runner._is_goal_continuation_event(e) and getattr(e, "_goal_round", None) in (None, round_key)
                   for e in (pending, *(runner._overflow_queue(_quick_key) or ()))):
                return
            followup = self._synthetic_prompt_event(source, prompt)
            followup._goal_round = round_key
            runner._enqueue_fifo(_quick_key, followup, adapter)
        except Exception as exc:  # health: allow BLE001 -- best-effort follow-up after reply delivery
            logger.debug("goal continuation: enqueue failed: %s", exc)

    async def _goal_continuation_is_current(self, event: Any, session_entry: Any) -> bool:
        """At execution: False drops a queued /goal continuation wake whose goal is no longer active, is
        parked on a wait barrier, moved to another round, or whose session still has a live delegation
        (its completion wakes the parent, whose judgment queues the next one). Its still-queued
        siblings on the same route (duplicates an older build stacked) are cancelled first, so a
        backlog collapses to the one now running; user input and other producers are untouched."""
        from gateway.session_automation import goal_wake_round
        row_round = getattr(event, "_goal_round", None)
        if not row_round:
            if not getattr(event, "internal", False):
                return True
            is_goal, row_round = goal_wake_round(getattr(event, "message_id", None))
            if not is_goal:
                return True
        if row_round is None:  # Only old builds could stack duplicates; never cancel a newer round.
            await self._cancel_waiting_goal_wakes(session_entry.session_key)
        sid = session_entry.session_id

        def current() -> str:
            from hermes_cli.goals import GoalManager, count_active_delegations
            mgr = GoalManager(session_id=sid)
            if mgr.state is None or not mgr.is_active():
                return "goal no longer active"
            if row_round is None and not event.text.partition("\n")[2].startswith(f"Goal: {mgr.state.goal}\n\n"):
                return "legacy reminder for a replaced goal"
            if row_round is not None and goal_round_key(mgr.state) != row_round:
                return "goal replaced or a new round began"
            with mgr.unless_replaced():  # is_waiting may clear an expired barrier
                if mgr.is_waiting():
                    return "goal parked on a wait barrier"
            if count_active_delegations(sid):
                return "a delegation of this session is still running"
            if row_round and mgr.state.edited_round_key:
                # The queued text predates the edit. Rebuild only this automatic wake, never user input.
                event.text = mgr.next_continuation_prompt(queued=event.text)
            return ""
        try:
            reason = await cast("GatewayRunner", self)._run_in_executor_with_context(current)
        except Exception:  # health: allow BLE001 -- unreadable goal state never runs an automatic turn
            logger.debug("goal continuation: execution recheck failed", exc_info=True)
            reason = "goal state unreadable"
        if reason:
            logger.info("Dropping a queued goal continuation for session %s: %s", sid, reason)
        return not reason

    async def _cancel_waiting_goal_wakes(self, session_key: str) -> None:
        from gateway.session_authorities import active_authority
        from gateway.session_automation import _route_owner, authority_persistence, queued_goal_wakes, withdraw_queued
        from gateway.session_detached import route_entry
        authority = active_authority(self)
        entry = route_entry(authority, session_key) if authority is not None else None
        if entry is None or (store := authority_persistence(authority)) is None:
            return
        rows = await asyncio.to_thread(store.admissions.list, session_id=_route_owner(authority, entry))
        for row in queued_goal_wakes(rows, session_key):
            await withdraw_queued(authority, row)

    async def _run_post_turn_hooks(
        self, *, agent_result: Any, source: Any, is_internal: bool, event: Any = None, stop_epoch: int | None = None,
    ) -> None:
        """Run goal and loop bookkeeping after an agent turn returns."""
        from gateway.session_authorities import active_authority
        from gateway.session_viewer_automation import viewer_driven
        from gateway.platforms.base_post_delivery import turn_run_generation
        if viewer_driven(active_authority(self), getattr(source, "chat_id", None)):
            return  # the classic CLI viewer judges and continues through ``session.automation``
        final_text = self._final_text_for_post_turn_hooks(agent_result, event)
        setup_ended = getattr(event, "_setup_ended", False) is True
        if setup_ended:
            session_entry = event._ended_setup_entry
            if session_entry is None:
                # Adapter ticks have no durable queue watcher to release their claim.
                from types import SimpleNamespace
                sid = getattr(event, "_loop_session_id", None)
                if not (is_internal and sid and loop_tick_id(event)):
                    return
                session_entry = SimpleNamespace(session_id=sid)
        else:
            try:
                session_entry = await self.async_session_store.get_or_create_session(
                    source, touch_activity=not is_internal,
                )
            except Exception as exc:
                logger.debug("post-turn session resolution failed: %s", exc)
                return
        # Empty interrupted/errored responses must not drive /goal, but an in-flight /loop tick
        # still needs to be released and rescheduled. A failed turn with text (a refusal: its
        # folder is gone) is no evidence either (the TUI's hook skips it the same way): the tick is
        # released with no text, so a --until judge never grades it.
        failed = setup_ended or self._turn_failed()
        # A turn the user stopped is no evidence either: its text is the interruption notice, so
        # judging it re-admitted the continuation the user had just cancelled. The TUI's hook
        # skips interrupted turns the same way.
        no_evidence = failed or self._turn_interrupted()
        # The turn's tick claim; an unnamed internal wake (no message id) is None and may complete the
        # tick, any other turn ("") never does while a claim is held. A slash tick's turn carries an empty
        # claim: it was completed at dispatch.
        meta = getattr(event, "metadata", None) or {}
        unnamed = not getattr(event, "message_id", None) and LOOP_TICK_METADATA not in meta
        tick = loop_tick_id(event) or (None if is_internal and unnamed else "")
        hooks = [("loop completion", functools.partial(self._post_turn_loop_completion, turn_id=tick))]
        if final_text.strip() and not no_evidence:
            hooks.insert(0, ("goal continuation", functools.partial(
                self._post_turn_goal_continuation, stop_epoch=stop_epoch, user_message=_goal_reply(event, is_internal),
                turn_received_at=getattr(event, "_received_at", None))))
        for label, hook in hooks:
            try:
                # Both hooks may defer a notice into this turn's post-delivery slot: each needs
                # the turn's generation or the chained bubble cleanup loses it.
                await hook(session_entry=session_entry, source=source,
                           final_response="" if no_evidence else final_text,
                           run_generation=turn_run_generation(event))
            except Exception as exc:
                logger.debug("%s hook failed: %s", label, exc)
        await self._publish_local_control(source, only_if_present=True)

    async def _publish_local_control(self, source: Any, *, only_if_present: bool = False) -> None:
        """A local (Desktop/Ink) session's goal or loop state just moved here: repaint its viewers' cards,
        whose loop countdown runs off the snapshot's ``next_due_at``."""
        if getattr(source, "platform", None) != Platform.LOCAL:
            return
        from gateway.session_authorities import active_authority
        from gateway.session_control_actions import publish_async
        await publish_async(active_authority(self), source.chat_id, only_if_present=only_if_present)

    @staticmethod
    def _turn_failed() -> bool:
        """Whether the owner recorded this turn's result as failed (``session_ingress`` captures it
        around ``_handle_message``; turns outside an owner capture nothing)."""
        return GatewayGoalsMixin._turn_result_flag("failed")

    @staticmethod
    def _turn_interrupted() -> bool:
        """Whether this turn was stopped (a person's Stop, ``/stop``, a restart) rather than answered:
        every stop path finishes with ``{interrupted: True, completed: False}``."""
        return GatewayGoalsMixin._turn_result_flag("interrupted")

    @staticmethod
    def _turn_result_flag(flag: str) -> bool:
        from gateway.session_results import execution_result
        captured = execution_result.get() or {}
        result = captured.get("terminal_result", captured.get("result"))
        return isinstance(result, dict) and bool(result.get(flag))

    @staticmethod
    def _final_text_for_post_turn_hooks(agent_result, event=None) -> str:
        """Text for /goal and /loop after a gateway turn. Streamed turns return None from
        _handle_message_with_agent (already_sent); the delivered reply is stashed on the event."""
        text = ""
        if isinstance(agent_result, dict):
            text = str(agent_result.get("final_response") or "")
        elif isinstance(agent_result, str):
            text = agent_result
        if text.strip():
            return text
        streamed = getattr(event, "_streamed_final_response", None)
        return streamed if isinstance(streamed, str) and streamed.strip() else text

    async def _post_turn_loop_completion(
        self, *, session_entry: Any, source: Any, final_response: str,
        run_generation: int | None = None, turn_id: str | None = None,
    ) -> None:
        """Complete a /loop wakeup tick after a gateway turn. No-op unless a tick is in flight
        (``awaiting_response``, set when the wakeup was injected) and *turn_id* is its claim (None: an
        unnamed internal wake, which may complete it); applies the LOOP_COMPLETE marker
        / --until judge / caps and schedules the next tick for the idle wakeup watcher."""
        def _load():
            from hermes_cli.loops import LoopManager
            return lambda sid: LoopManager(session_id=sid)

        mgr = await self._post_turn_manager(session_entry, "loop completion", "loops", _load)
        state = mgr.state if mgr is not None else None
        if state is None or not state.awaiting_response:
            return
        if getattr(state, "queued_turn", "") and turn_id is not None and turn_id != state.queued_turn:
            return  # another turn (the reply the tick queued behind): only the tick's own turn completes it
        # The --until judge is a sync aux-LLM call — keep it off the event loop, but carry the
        # contextvars: a bare executor hop drops the profile HERMES_HOME override and secret scope,
        # so a served secondary's tick would be written into the DEFAULT profile's state.db.
        def complete():
            # Only a --until loop with a reply calls the judge: skip resolving the route otherwise.
            judged = bool(getattr(state, "until", "") and (final_response or "").strip())
            with self._goal_judge_runtime(source, getattr(session_entry, "session_key", None)) if judged else nullcontext():
                return mgr.complete_tick(final_response or "")
        decision = await self._run_in_executor_with_context(complete)
        msg = decision.get("message") or ""
        if msg and source is not None:
            await self._defer_goal_status_notice_after_delivery(source, msg, run_generation=run_generation)

    async def _release_dropped_queued_tick(self, sid: str, state: Any, now: float) -> None:
        """A tick queued behind a busy reply whose admission left the queue without running (cancelled
        with ``prompt.cancel``, refused) never reaches the post-turn hook: release its claim so the loop
        fires again. Only that claim: a loop set since then keeps its own."""
        turn_id = getattr(state, "queued_turn", "")
        if not turn_id or now - state.last_fired_at <= _QUEUED_TICK_GRACE_SECONDS:
            return
        from gateway.session_authorities import active_authority, admission_owner
        from gateway.session_persistence import authority_persistence
        from hermes_cli.loops import LoopManager
        authority = active_authority(self)
        if authority is None or (store := authority_persistence(authority)) is None:
            return

        def release():
            # The conversation's admissions, across compression and a local /new reset.
            if any(claim_of_identity(row.request_id) == turn_id
                   for row in store.admissions.list(session_id=admission_owner(authority, sid))):
                return  # still queued or running
            mgr = LoopManager(session_id=sid)
            if mgr.owns_tick(turn_id):
                mgr.abandon_tick()  # compare-and-set: a loop stopped or replaced since keeps its row

        await self._run_in_executor_with_context(release)

    def _loop_queues_behind_busy(self, state: Any) -> bool:
        """An interval loop (not a slash-command loop) queues behind a busy reply under a session authority."""
        return (state.mode == "interval" and not state.prompt.lstrip().startswith("/")
                and getattr(self, "session_authority", None) is not None)

    def _loop_route_source(self, route: dict, profile: Optional[str]) -> tuple[Any, Optional[str]]:
        """``(source, session_key)`` a gateway-owned loop's route resolves to (source None: unroutable)."""
        fields = {"platform": route.get("platform", ""), "chat_id": route.get("chat_id", ""),
                  **{k: route.get(k, "") for k in ("chat_type", "thread_id", "user_id", "user_name")}}
        source = self._build_process_event_source({"session_key": "", **fields})
        if source is None:
            return None, None
        if profile and not getattr(source, "profile", None):
            source.profile = profile  # session key + runtime scope of the injected turn
        session_key = None
        with suppress(Exception):
            session_key = self._session_key_for_source(source)
        if session_key:
            # The chat's persisted origin when the route has one, re-pinned by ``_restored_source``
            # like every other revival path, rather than the route snapshot alone.
            source = self._build_process_event_source({"session_key": session_key, **fields}) or source
        return source, session_key

    def _orphaned_loop_source(self, sid: str, profile: Optional[str]) -> tuple[Any, Optional[str]]:
        """``(source, session_key)`` of the open chat that owns ``sid``'s route-less loop, ``(None, None)`` while
        it is not the gateway's. The routing entry's own restored origin and key are returned as they are, never
        rebuilt from route fields: a key carries more than a route does (Slack's ``scope_id``, a Discord
        auto-thread's prospective thread, a profile namespace), and a rebuilt one names a different chat.

        The classic CLI saves its ``/loop`` without a route (``GatewayLoopManager.set``) and fires it from its own
        idle hook. Once that CLI is gone (a closed terminal, a reboot) nothing fired it again: every other viewer
        showed it "due — waiting for idle" for good. The chat the routing index maps ``sid`` to owns it then, as
        ``run_heartbeat_restore`` does for heartbeats; a viewer still driving it keeps it, and a session that has
        ended (the CLI quit) keeps its loop dormant rather than waking a closed conversation.
        """
        from gateway.session_authorities import active_authority
        from gateway.session_viewer_automation import viewer_driven
        from hermes_cli.goals.manager import _get_session_db
        from persistence.core.identity import SessionId

        store = getattr(self, "session_store", None)
        entry = store.lookup_by_session_id(sid) if store is not None else None
        if entry is None or entry.suspended:
            return None, None
        if (source := self._restored_source(entry)) is None:  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            return None, None
        row = (db := _get_session_db()) and db.sessions.get(SessionId(sid))
        if row is None or row.ended_at is not None or viewer_driven(active_authority(self), source.chat_id):
            return None, None
        if profile and not getattr(source, "profile", None):
            source.profile = profile  # the injected turn's runtime scope, as ``_loop_route_source`` pins it
        return source, entry.session_key

    @staticmethod
    def _slash_tick_source(source: Any, route: dict) -> Any:
        """The source a slash-command tick runs its command as. The session's origin is whoever opened the
        chat, so on its own a loop would have the opener's permissions, not those of whoever set it. A loop
        with no saved setter (route-less, or no user id) runs under the origin's user id, as a person."""
        from gateway.session_identity import replace_source
        setter, is_bot = route.get("user_id"), bool(route.get("is_bot"))
        if not (setter or is_bot) or setter == source.user_id:
            return source if getattr(source, "is_bot", False) == is_bot else replace_source(source, is_bot=is_bot)
        # The alternate id is the opener's, so it goes too.
        return replace_source(source, is_bot=is_bot, user_id=setter, user_name=route.get("user_name"), user_id_alt=None)

    def _loop_tick_event(self, source: Any, wakeup: str, claim: Optional[str], sid: str, quiet: bool) -> Any:
        """The adapter-path tick turn: internal, carrying its claim token, and heartbeat-quiet when asked.
        A slash tick (completed at dispatch) carries ``""``: no claim to guard, and never another tick's."""
        event = self._synthetic_prompt_event(source, wakeup, internal=True)
        if claim is not None:
            event.metadata = {**(event.metadata or {}), LOOP_TICK_METADATA: claim}
        if claim:
            event._loop_session_id = sid
        if quiet:
            event._heartbeat_session_id = sid  # heartbeat's quiet delivery (no typing, chrome or notices)
        return event

    async def _loop_wakeup_fire_one(
        self, sid: str, state: Any, now: float, warned_no_route: set, profile: Optional[str] = None,
    ) -> None:
        """Inject one due /loop wakeup into its session, applying every deferral rule. ``profile`` is
        the store being scanned (None = default); a ``profile`` persisted in the route wins."""
        from hermes_cli.loops import LoopManager, goal_blocks_loop_tick

        if not state.awaiting_response and now < state.next_due_at:
            return
        route = state.route or {}
        if route.get("platform") and route.get("chat_id"):
            source, session_key = self._loop_route_source(route, route.get("profile") or profile)
        else:  # route-less: the classic CLI's, ours only once no viewer drives it and its chat is open
            source, session_key = await self._run_in_executor_with_context(  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                self._orphaned_loop_source, sid, profile)
        if source is None:
            return
        platform_name = getattr(source.platform, "value", source.platform)
        if state.awaiting_response:
            # A claimed tick: its turn is queued or running. Once the chat is idle, a claim whose turn
            # left the queue without running is released (a turn running now completes it itself).
            if not (session_key and session_key in self._running_agents):
                await self._release_dropped_queued_tick(sid, state, now)
            return
        # The restored source's receiving bot (a shared bot routing into a profile with its own keeps
        # answering through the bot it arrived on), else the loop's own profile's adapter, fail closed,
        # else the Relay fronting the platform: ``_delivery_adapter_for``, as heartbeats resolve it.
        # ``self.adapters`` is the default profile's: a secondary's wakeup must never borrow it.
        adapter = self._delivery_adapter_for(source)
        if adapter is None:
            if sid not in warned_no_route:
                warned_no_route.add(sid)
                logger.debug(
                    "loop wakeup: no adapter for platform %r (session %s, profile %s)", platform_name, sid, profile,
                )
            return
        if goal_blocks_loop_tick(sid):
            return
        mgr = LoopManager(session_id=sid)
        if not mgr.is_due(now):
            return
        # An interval loop that comes due during a reply waits its turn behind it, as a heartbeat did:
        # under a session authority its tick is admitted into the durable FIFO now. A self-paced or
        # slash-command loop (and any loop without an authority) waits for the chat to go idle: it stays
        # due and the next scan retries.
        busy = bool(session_key and session_key in self._running_agents)
        if busy and not self._loop_queues_behind_busy(mgr.state):
            return
        from agent.estop import check_paused

        # Loop wakeups are injected as internal events, which bypass the inbound estop gate; without
        # this a `hermes pause` would still start agent turns. Not claiming the tick keeps it due.
        if check_paused("loop", logger):
            return
        # Only past the gates, and only a read: a paused or busy scan must not try the receipt every few seconds.
        if not busy and route.get("chat_id") and source.platform == Platform.LOCAL:  # a route-less loop's chat is open
            from gateway.session_local_recovery import local_session_deleted
            if await self._run_in_executor_with_context(local_session_deleted, self, session_key):  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                # The chat was deleted: nothing can ever run this loop, and it would come due forever (#155582).
                logger.warning("loop wakeup: clearing the loop of %s: its chat was deleted", sid)
                await self._run_in_executor_with_context(mgr.clear)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                return
        # fire_tick()/complete_tick() are writes (BEGIN IMMEDIATE) taking the SessionDB writer lock; a slow
        # writer elsewhere holding it while the loop thread blocked froze the gateway until the watchdog
        # fired. The context-preserving executor keeps the profile HERMES_HOME override under multiplex.
        wakeup = await self._run_in_executor_with_context(mgr.fire_tick)
        if not wakeup:
            return
        # The claim token fire_tick wrote (one compare-and-set write with the claim) names the tick's turn:
        # no other turn completes the tick, and a /loop stop or replace drops the claim and with it the turn.
        claim = getattr(mgr.state, "queued_turn", "") or None
        quiet = bool(getattr(mgr.state, "quiet", False))
        slash = wakeup.lstrip().startswith("/")
        # #85957: after the parent turn's event.complete the CLIENT owns the next turn on this stateless
        # surface. Persist the completion as a durable delivery row — never self-post it as a new role=user
        # prompt.
        # #85957: same client-owns-the-turn rule as the raw-key branch above — persist the completion as a
        # delivery row, never self-post it as a new role=user prompt.
        # After a restart nothing warmed this chat's Relay egress yet: the reply would be declined.
        self._prime_revived_route(adapter, source)
        try:
            logger.info(
                "loop wakeup #%s — injecting for %s chat=%s thread=%s",
                mgr.state.ticks_fired if mgr.state else "?",
                platform_name, source.chat_id, source.thread_id,
            )
            from gateway.session_automation import admit_route_wake
            # Under a session authority the tick commits to the FIFO (never a classic turn beside an
            # admitted one); a slash-command loop is a command and keeps the command path.
            if slash or not await admit_route_wake(
                    self, adapter, source, wakeup, "loop-tick", request_id=claim,
                    heartbeat_session_id=sid if quiet else None):
                if busy:
                    mgr.abandon_tick()  # no committed input to queue behind yet: wait for idle (heartbeat's rule)
                    return
                if not await self._authorize_source_prepared(source, lambda: self._revived_sender_authorized(source, "loop", sid)):  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                    mgr.abandon_tick()  # nothing ran; re-checked when the next interval is due
                    return
                # A slash tick is completed below while its command's turn is only spawned: its claim is
                # released by then, so the turn carries the empty one (the guard passes it, and its own
                # post-turn hook never completes a later tick's claim).
                tick_source = self._slash_tick_source(source, route) if slash else source
                await adapter.handle_message(self._loop_tick_event(tick_source, wakeup, "" if slash else claim, sid, quiet))
            # A slash tick is completed here, at dispatch (caps + scheduling): a pure command never reaches
            # the post-turn completion hook, and a skill's spawned turn reaches it with the empty claim.
            if slash:
                await self._run_in_executor_with_context(mgr.complete_tick, "")
        except Exception as exc:
            logger.warning("loop wakeup injection failed for %s: %s", sid, exc)
            with suppress(Exception):
                mgr.abandon_tick()
        # Viewers swap the countdown for "running now" (or re-anchor it after a slash tick settled).
        await self._publish_local_control(source)

    async def _wake_fire_one(self, sid: str, state: Any, profile: Optional[str] = None) -> None:
        """Queue one due ``schedule_wake`` as a turn of its chat once that chat is idle, whatever surface it
        is open on. It is admitted before the row is marked done, under an identity naming this arming: a
        crash in between replays the same admission instead of running the wake twice. A wake whose chat
        was closed, deleted or moved on (/new) is dropped, so a later resume never gets a stale one; one armed
        in the conversation a chat moved past, still open in an app, runs there."""
        from agent.estop import check_paused
        from gateway.session_authorities import active_authority
        from gateway.session_automation import admit_route_wake
        from gateway.session_completion_notes import _closed_by_user
        from gateway.session_detached import detached_route_of
        from gateway.session_local_recovery import restore_completion_route
        from hermes_cli.loops import goal_blocks_loop_tick
        from hermes_cli.wake import settle_wake

        runner = cast("GatewayRunner", self)
        authority = active_authority(self)
        if authority is None or check_paused("wake", logger):
            return

        async def settle(fired: bool) -> None:
            await runner._run_in_executor_with_context(functools.partial(settle_wake, sid, state, fired=fired))

        restore_completion_route(self, state.session_key)  # a chat no viewer reopened since a restart
        try:
            closed = await runner._run_in_executor_with_context(
                lambda: _closed_by_user(authority, authority.logical_owner(sid)))
            entry = None if closed else self._wake_entry(authority, sid)
            if entry is None or entry.suspended:
                logger.info("Dropping the self-wake of %s: its chat is closed", sid)
                return await settle(False)
            source = runner._restored_source(entry)
            if source is None or entry.session_key in runner._running_agents:
                return  # stays armed; the next scan retries
            if await runner._run_in_executor_with_context(goal_blocks_loop_tick, sid):
                return  # the goal owns the idle boundary, as for /loop
            if profile and not getattr(source, "profile", None):
                source.profile = profile
            adapter = runner._delivery_adapter_for(source)
            if adapter is None:
                return
            if source.platform != Platform.LOCAL and not detached_route_of(source):
                sender = self._wake_sender(authority, entry, source)
                allowed = await runner._authorize_source_prepared(
                    sender, lambda: self._revived_sender_authorized(sender, "wake", sid))
                if allowed is None:
                    return  # the allowlist could not be read; the next scan retries
                if not allowed:
                    return await settle(False)
            self._prime_revived_route(adapter, source)
            text, metadata = state.render_prompt(), {
                "display_kind": "internal_notification", "display_text": f"⏰ Scheduled wake: {state.prompt[:200]}"}
            if not await admit_route_wake(self, adapter, source, text, "wake", request_id=repr(state.created_at),
                                          metadata=metadata):
                if source.platform == Platform.LOCAL or detached_route_of(source):
                    return
                # No committed message to borrow a sender from (only commands so far): /loop's adapter path.
                event = self._synthetic_prompt_event(source, text, internal=True)
                event.metadata = {**(event.metadata or {}), **metadata}
                await adapter.handle_message(event)
        except AuthorityRefusal as exc:
            logger.warning("Self-wake of %s not queued yet: %s", sid, exc)
            return
        logger.info("Self-wake queued for %s", sid)
        await settle(True)

    @staticmethod
    def _wake_entry(authority: Any, sid: str) -> Any:
        """The routing entry of *sid*'s chat, or of the conversation its chat moved past (no route names it;
        mounted first after a restart). None once neither exists."""
        from gateway.session_detached import route_entry
        from gateway.session_route_recovery import restore_routed_session
        if (entry := authority.runner.session_store.lookup_by_session_id(sid)) is not None:
            return entry
        owner = authority.logical_owner(sid)
        if owner not in authority.sessions:
            restore_routed_session(authority, owner)
        live = authority.sessions.get(owner)
        return route_entry(authority, live.route) if live is not None and live.detached else None

    def _wake_sender(self, authority: Any, entry: Any, source: Any) -> Any:
        """Who the wake's turn runs as: the chat's last committed speaker (``admit_route_wake`` borrows it),
        else whoever opened it."""
        from gateway.session_automation import committed_route_envelope
        from gateway.session_envelope import restore_native
        envelope = committed_route_envelope(authority, entry)
        return source if envelope is None else restore_native({"text": "", "native_text_v1": {
            key: value for key, value in envelope.items() if key != "media"}}, self).source

    async def _fire_due_wakes(self, now: float, profile: Optional[str]) -> None:
        """One store's due wakes. A failing read or wake is logged and retried next scan, never the end of it."""
        from hermes_cli.goals.manager import _get_session_db
        from hermes_cli.wake import store_active_wakes
        if (db := _get_session_db()) is None:
            return
        try:
            wakes = await cast("GatewayRunner", self)._run_in_executor_with_context(store_active_wakes, db)
        except Exception:
            logger.warning("Could not read the armed self-wakes", exc_info=True)
            return
        for sid, wake in wakes:
            if now < wake.fires_at:
                continue
            try:
                await self._wake_fire_one(sid, wake, profile)
            except Exception:
                logger.warning("Self-wake of %s failed, will retry", sid, exc_info=True)

    async def _loop_wakeup_watcher(self, interval: float = 5.0) -> None:
        """Fire due /loop wakeups and self-wakes for idle gateway sessions: a coarse ticker scans persisted loops
        (SessionDB ``loop:*`` rows) and injects each due prompt via the synthetic-message path.
        Deferrals: session running a turn (FIFO would race the live turn); active non-parked /goal
        (goal owns the idle boundary); no routing metadata (one-time warning).

        Multiplex: one gateway-wide task, so ``list_active_loops`` alone reads only the launch home's
        store — a ``/loop`` set from a secondary profile's chat would never fire. Every served
        profile's store is scanned under its own runtime scope (same shape as ``_handoff_watcher``),
        and each hit is fired against that profile's adapters."""
        from gateway.run import _async_profile_runtime_scope, _resolve_handoff_watch_scopes
        from gateway.run_idle_gates import profile_has_wakeup, scopes_with_work
        await asyncio.sleep(5)  # let platforms finish connecting
        warned_no_route: set = set()

        def _scope(profile_home):
            # profile_home None = the launch profile's own store; once the process multiplexes it
            # binds its own scope instead of running on ambient env (see _scope_or_null).
            if profile_home is not None:
                return _async_profile_runtime_scope(profile_home)
            from tui_gateway.launch_profile_policy import async_launch_profile_scope_if_multiplexed
            return async_launch_profile_scope_if_multiplexed()

        async def _scan_one_store(profile_name: Optional[str]) -> None:
            from hermes_cli.loops import list_active_loops

            # Warm once per scan: the scan reads every persisted loop and a cold cache would
            # run the state.db init on the loop thread before the first read.
            await self._warm_goals_session_db("loop wakeup")
            # Off-loop too: the read is lock-free under WAL but convoys on the writer lock without it.
            active_loops = await self._run_in_executor_with_context(list_active_loops)
            now = time.time()
            for sid, state in active_loops:
                await self._loop_wakeup_fire_one(sid, state, now, warned_no_route, profile_name)
            await self._fire_due_wakes(now, profile_name)

        while self._running:
            try:
                # Multiplex resolution walks the filesystem off-loop; a stalled walk on the loop
                # trips the loop-liveness watchdog (exit 75).
                # Idle gate (run_idle_gates): skip the scope entry when the profile's store holds
                # no active loop or armed self-wake. The root scan (None) is unscoped and stays cheap.
                for profile_name, profile_home in await scopes_with_work(
                        self, await _resolve_handoff_watch_scopes(self), profile_has_wakeup):
                    async with _scope(profile_home):
                        await _scan_one_store(profile_name)
            except Exception as exc:
                logger.debug("loop wakeup watcher error: %s", exc)
            await asyncio.sleep(interval)
