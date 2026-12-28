"""Per-session notification poller: kanban/loop/delegation events routed to the owning session,
desktop UI wiring, HUD surface note. Bodies are rebound onto server.py's globals at install time
(method_ctx.bind_module), so they reference server.py globals bare."""

from __future__ import annotations

import contextlib
import threading
import time
from typing import Any

from tools.process_completion_delivery import routing_lock as _notif_routing_lock

from .method_ctx import bind_module

# Supplied by server.py when bind_module installs these functions.
_session_profile_runtime_scope: Any
_session_db: Any
_persistence_for: Any
_launch_home: Any
_session_turn_admission: Any
logger: Any


def _notif_locked_sessions(fn, default):
    """Run ``fn(_sessions)`` under ``_sessions_lock``; ``default`` on failure (poller must never crash)."""
    try:
        with _sessions_lock:
            return fn(_sessions)
    except Exception:
        return default


def _notif_current_keys(sid: str, session: dict) -> set:
    return {str(session.get("session_key") or ""), _session_lookup_key(session, fallback=sid)}


def _notif_session_matches(s: dict, keys) -> bool:
    return str(s.get("session_key") or "") in keys or _session_lookup_key(s, fallback="") in keys


def _notif_live_session_matches(keys, exclude: dict | None = None) -> bool:
    """Any non-finalized live session (other than ``exclude``) matches ``keys``; False if the registry can't be read
    (fail open rather than drop the event)."""
    return _notif_locked_sessions(
        lambda ss: any(s is not exclude and not s.get("_finalized") and _notif_session_matches(s, keys)
                       for s in ss.values()),
        False)


def _notif_lineage_tip(persistence, evt_key: str) -> str | None:
    """``evt_key``'s continuation tip; None when the store could not be read. ``resolve_resume_target`` returns the
    key itself when a read fails, which reads as "no continuation" and lets a stale parent tab keep its key, so that
    answer is confirmed with ``lineage.tip``, which raises."""
    tip = persistence.lineage.resolve_resume_target(evt_key) or evt_key
    return None if tip == evt_key and persistence.lineage.tip(evt_key) != evt_key else tip


def _notif_foreign_profile(session: dict, evt: dict) -> bool:
    from hermes_constants import hermes_home_key
    return bool(evt.get("profile_home")) and hermes_home_key(evt["profile_home"]) != _notif_store_key(session)


def _notif_store_key(session: dict) -> str:
    from hermes_constants import hermes_home_key  # bodies run on server.py's globals, which lack it
    return hermes_home_key(session.get("profile_home") or _launch_home())


def _notif_shares_store(session: dict) -> bool:
    """Another live tab uses ``session``'s store, so it could be the continuation of ``session``'s own key (lineage
    never leaves its store); True when the registry cannot be read."""
    store = _notif_store_key(session)
    return _notif_locked_sessions(
        lambda ss: any(s is not session and not s.get("_finalized") and _notif_store_key(s) == store
                       for s in ss.values()),
        True)


def _notif_rotated_elsewhere(session: dict, key: str) -> bool:
    """Another live tab compressed away from ``key`` in this process (``_adopt_continuation_key``): it holds the
    continuation, whatever the store says or cannot say."""
    return _notif_locked_sessions(
        lambda ss: any(s is not session and not s.get("_finalized") and key in s.get("_rotated_from", ())
                       for s in ss.values()),
        False)


def _notif_unreadable_owns(session: dict, key: str, current_keys) -> bool:
    """Ownership of ``key`` while ``session``'s store cannot be read: the in-process rotation record decides, then
    the raw key (a continuation compressed in another process cannot be seen until the store reads)."""
    return key in session.get("_rotated_from", ()) or (
        key in current_keys and not _notif_rotated_elsewhere(session, key))


class _NotifLineage:
    """Lineage lookups for ONE judging pass: one lazy store per profile and one lookup per (profile, key), however
    many queued or parked events share them. A lookup returns None when its store could not be read (unknown, never
    "no continuation"), and ``failed`` turns True, so the caller does not remember a verdict that rests on it.
    Without a ``stack`` each lookup closes its store again (a routing pass, which goes on to start turns, holds
    none), and a failed lookup is not reused: the routing pass has the events off the queue, and one unreadable
    store must not leave every one of them unowned for the bounded park."""

    def __init__(self, stack: contextlib.ExitStack | None, session: dict) -> None:
        self._stack, self._session, self._stores, self._tips = stack, session, {}, {}
        self.failed = False

    def __call__(self, key: str, session: dict | None = None) -> str | None:
        session = self._session if session is None else session
        home = str(session.get("profile_home") or "")
        if (home, key) not in self._tips:
            try:
                with contextlib.ExitStack() as own:
                    stack = self._stack or own
                    if home not in self._stores:
                        db = stack.enter_context(_session_db(session))
                        store = stack.enter_context(_persistence_for(db))
                        if self._stack is not None:
                            self._stores[home] = store
                    else:
                        store = self._stores[home]
                    self._tips[home, key] = None if store is None else _notif_lineage_tip(store, key)
            except Exception:
                logger.debug("Could not resolve notification lineage", exc_info=True)
                self._tips[home, key] = None
        tip = self._tips[home, key]
        if tip is None and self._stack is None:
            del self._tips[home, key]
        self.failed = self.failed or tip is None
        return tip


def _notification_event_belongs_elsewhere(sid: str, session: dict, evt: dict, *, resolve=None) -> bool:
    """True if ``evt`` is owned by a *different* live session. Background completions carry the ``session_key`` of the
    session that started the work; async delegation completions also carry ``origin_ui_session_id`` (the live TUI tab).
    ``resolve`` (a ``_NotifLineage``) shares lineage lookups across one judging pass."""
    if _notif_foreign_profile(session, evt):
        return True
    evt_ui_sid = str(evt.get("origin_ui_session_id") or "")
    if evt_ui_sid:
        if evt_ui_sid == str(sid or "") and not session.get("_finalized"):
            return False
        if _notif_locked_sessions(lambda ss: evt_ui_sid in ss and not ss[evt_ui_sid].get("_finalized"), False):
            return True
        # Exact UI tab gone: fall through to durable session_key routing so a resumed continuation with the same
        # key/lineage can still claim it.
    evt_key = str(evt.get("session_key") or "")
    if not evt_key:
        return False
    current_keys = _notif_current_keys(sid, session)
    # Compression can rotate AIAgent.session_id while the detached child is still running: map the event's original
    # key to its continuation tip so it reaches the live session instead of becoming an orphan any poller may consume.
    # A live continuation wins over the compressed parent, else a stale parent tab could consume the event first.
    resolved_key = (resolve or _NotifLineage(None, session))(evt_key)
    if resolved_key is None:  # unreadable store: the in-process rotation record, then the raw key
        if _notif_unreadable_owns(session, evt_key, current_keys):
            return False
        if _notif_rotated_elsewhere(session, evt_key):
            return True
        resolved_key = evt_key
    if resolved_key != evt_key:
        if resolved_key in current_keys:
            return False
        if _notif_live_session_matches({resolved_key}):
            return True
    if evt_key in current_keys:
        return False
    # The live registry can prove this event is foreign without opening other profiles'
    # stores. Resolve our own continuation first so a stale parent cannot outrank its tip.
    if _notif_live_session_matches({evt_key, resolved_key}, exclude=session):
        return True
    return resolved_key == evt_key and _notif_other_profile_session_owns(sid, session, evt, resolve=resolve)


def _notif_other_profile_session_owns(sid: str, session: dict, evt: dict, *, resolve=None) -> bool:
    """True when a live session on ANOTHER profile store provably owns ``evt`` (its compression lineage
    resolves there). Every poller drains one process-wide queue, but lineage is looked up in the
    dequeuer's own store; without this, profile B dequeuing an event keyed on profile A's compressed
    parent found no owner anywhere and dropped it for good. Snapshot under the lock, resolve outside it."""
    own_home = str(session.get("profile_home") or "")
    candidates = _notif_locked_sessions(
        lambda ss: [(other_sid, other) for other_sid, other in ss.items()
                    if other is not session and not other.get("_finalized")
                    and str(other.get("profile_home") or "") != own_home],
        [])
    return any(_session_owns_notification_event(
        other_sid, other, evt, resolve=None if resolve is None else lambda key, other=other: resolve(key, other))
        for other_sid, other in candidates)


def _session_owns_notification_event(sid: str, session: dict, evt: dict, *, resolve=None) -> bool:
    """True iff *this* session PROVABLY owns ``evt`` — the fail-closed gate for addressed notifications, without the
    orphan-adoption fallback: its UI origin, or its ``session_key``'s continuation tip is one of this session's keys,
    or the raw key is its own and no live tab holds a continuation of it (a stale parent tab never owns its raw key
    while the live tip does). The sole live tab on its store keeps its own key without a read."""
    if session.get("_finalized") or _notif_foreign_profile(session, evt):
        return False
    # A completion replayed at process start has no in-process owner. A matching
    # persisted key alone can belong to a detached runtime whose old lease survived;
    # requiring a current client prevents it from spending a full model turn unseen.
    # Shared peer membership excludes stdio, even when it is the real TUI RPC channel
    # (possibly wrapped for a dashboard sidecar), rather than a headless fallback sink.
    if (evt.get("type") == "async_delegation" and evt.get("startup_replay")
            and not (_session_has_live_transport(session)
                     or (_stdio_is_rpc_channel and session.get("transport") is _stdio_transport))):
        return False
    if str(evt.get("origin_ui_session_id") or "") == str(sid or ""):
        return True
    evt_key = str(evt.get("session_key") or "")
    if not evt_key:
        return False
    current_keys = _notif_current_keys(sid, session)
    if evt_key in current_keys and not _notif_shares_store(session):
        return True
    tip = (resolve or _NotifLineage(None, session))(evt_key)
    if tip is None:
        return _notif_unreadable_owns(session, evt_key, current_keys)
    return tip in current_keys or evt_key in current_keys and (
        tip == evt_key or not _notif_live_session_matches({tip}, exclude=session))


def _notif_busy(session: dict) -> bool:
    """No notification turn can start: one is running, or the user's Stop holds them (``_notif_claim_turn``)."""
    return bool(session.get("running") or session.get("_turn_cancel_requested"))


def _notif_ownership_scope(sid: str, session: dict) -> tuple:
    """Every live session and its keys: an ownership verdict holds only while none opens, closes or rotates its key."""
    live = _notif_locked_sessions(
        lambda ss: frozenset((other_sid, *sorted(_notif_current_keys(other_sid, other)))
                             for other_sid, other in ss.items() if not other.get("_finalized")), frozenset())
    return live, frozenset(_notif_current_keys(sid, session))


def _notif_select_queued(sid: str, session: dict, events: list, foreign, waiting) -> list:
    """The queued ``events`` this poller takes; the rest keep their place, in order. Another live session's go into
    ``foreign``. Ours go into ``waiting`` while the session is busy and their status rows are already out; a new one
    takes the waiting ones along, so it cannot start a turn ahead of them."""
    from terminal_backends.hosted_scope import event_visible
    from terminal_backends.process_registry import process_registry
    from tui_gateway import notification_park

    def is_foreign(evt):
        if evt in foreign:
            return True
        if evt in waiting:
            return False
        resolve.failed = False
        try:
            if event_visible(evt) and not _notification_event_belongs_elsewhere(sid, session, evt, resolve=resolve):
                return False
        except Exception:  # take it: routing raises the same way and disposes of it, where leaving it would loop
            logger.debug("Could not judge a queued notification in place", exc_info=True)
            return False
        # A store that could not be read proves nothing: judge it again soon, not after a full recheck period.
        foreign.add(evt, notification_park.RETRY_SECONDS if resolve.failed else None)
        return True

    def needs_routing(evt):
        """Even while busy: its status row is not out yet, or the running turn already read the result (drop it)."""
        return evt not in waiting and (
            _notification_event_dedup_key(evt) not in emitted
            or evt.get("type", "completion") == "completion"
            and process_registry.is_completion_consumed(evt.get("session_id", "")))

    with contextlib.ExitStack() as stack:
        resolve = _NotifLineage(stack, session)
        mine = [evt for evt in events if not is_foreign(evt)]
    emitted = session.get("_notification_emitted", ())
    if not _notif_busy(session) or any(needs_routing(evt) for evt in mine):
        return mine
    for evt in mine:
        if evt not in waiting:
            waiting.add(evt)
    return []


def _notif_claim_parked(sid: str, session: dict, foreign) -> list:
    """Share one lazy profile handle and one lookup per key within a park snapshot.

    Recheck UI origin and liveness per event. One that is not ours goes into ``foreign``, briefly when the verdict
    rests on a store that could not be read.
    """
    from tui_gateway import notification_park

    with contextlib.ExitStack() as stack:
        resolve = _NotifLineage(stack, session)

        def owns(evt):
            if evt in foreign:
                return False
            resolve.failed = False
            if _session_owns_notification_event(sid, session, evt, resolve=resolve):
                return True
            foreign.add(evt, notification_park.RETRY_SECONDS if resolve.failed else None)
            return False

        return notification_park.claim(owns)


def _notification_event_requires_owner(evt: dict) -> bool:
    """Whether ``evt`` must be positively claimed before TUI delivery."""
    return evt.get("type") == "async_delegation" or bool(evt.get("origin_ui_session_id") or evt.get("session_key"))


# Extra dedup fields per event type. Completions are terminal (one-shot per process session); watch events are not —
# one process can match patterns many times, so their content is part of the key.
_DEDUP_EXTRA_FIELDS = {
    "watch_match": ("command", "pattern", "output", "suppressed", "message_id"),
    "heartbeat": ("seq",),
    "watch_disabled": ("command", "message", "suppressed"),
    "watch_overflow_": ("command", "message", "suppressed"),  # prefix match
}


def _notification_event_dedup_key(evt: dict) -> tuple:
    """UI-emission identity for a process notification event."""
    evt_type = evt.get("type", "completion")
    from agent.completion_notices.rendering import WAKE_NOTICE_KINDS
    if evt_type in {"watch_match", "watch_disabled", *WAKE_NOTICE_KINDS} and evt.get("event_id"):
        return (evt.get("session_id", ""), evt_type, evt["event_id"])
    if evt_type == "async_delegation":
        # No process session_id: else every completion keys as ("", "async_delegation") and the second is suppressed forever.
        # An early per-task failure notice must not collapse with the batch's final result (nor with a sibling's notice).
        if evt.get("task_failure_notice"):
            task_idx = ((evt.get("results") or [{}])[0] or {}).get("task_index", "")
            return (evt.get("delegation_id", ""), evt_type, "task_failure", task_idx)
        return (evt.get("delegation_id", ""), evt_type)
    extra = _DEDUP_EXTRA_FIELDS.get("watch_overflow_" if evt_type.startswith("watch_overflow_") else evt_type, ())
    return (evt.get("session_id", ""), evt_type, *(evt.get(f, 0 if f == "suppressed" else "") for f in extra))


# Mirror gateway/kanban_watchers.py TERMINAL_KINDS: claim silent kinds (archived/unblocked) too so the cursor advances
# past them and they can't wedge a later completed/blocked event behind an unclaimed row.
_KANBAN_NOTIFY_KINDS = ("completed", "blocked", "gave_up", "crashed", "timed_out", "status", "archived", "unblocked")
# kanban, /loop + /heartbeat and the bot mailbox share one idle-poll cadence; probing the lease registry on
# every 0.5s queue timeout cost ~a core at 11 sessions (#108005).
_KANBAN_POLL_SECONDS = _LOOP_POLL_SECONDS = 5.0


def _notif_release_turn(session: dict) -> None:
    with session["history_lock"]:
        session["running"] = False
        session.pop("_notif_turn_claim", None)


def _notif_release_claim(session: dict, claim) -> None:
    """Release ``running`` only while it is still ``claim``'s: admission that refused (or a turn that ended) already
    released it, and a user prompt may own ``running`` since — clearing it would run two turns on one agent."""
    with session["history_lock"]:
        if claim is not None and session.get("_notif_turn_claim") is claim:
            session["running"] = False
            session.pop("_notif_turn_claim", None)


def _notif_claim_turn(session: dict) -> bool:
    """Claim the idle session (running=True) under history_lock; False if a turn is live.
    After the user's Stop no automatic turn starts: the cancel latch holds notifications
    (requeued by the callers) until the next user prompt clears it."""
    with _session_turn_admission(session) as admitted:
        if not admitted or session.get("running") or session.get("_turn_cancel_requested"):
            return False
        session["running"] = True
        session["_notif_turn_claim"] = object()  # this claim's identity; every release of it pops the token
        return True


def _notif_log_failure(what: str, exc: BaseException) -> None:
    print(f"[tui_gateway] {what}: {type(exc).__name__}: {exc}", file=sys.stderr)


def _notif_unowned_event(sid: str, evt: dict, deferred) -> None:
    """Dispose of an addressed event this session cannot prove it owns (never adopt an orphan): park it for its
    owner's return (``notification_park``). One the park refuses: a delegation is dropped at WARNING with its offer
    cleared (``return_completion_offer``; the row stays pending) or, during a shutdown drain, goes onto ``deferred``
    to be requeued; anything else drops."""
    evt_type, is_delegation = evt.get("type", "completion"), evt.get("type") == "async_delegation"
    origin, key = str(evt.get("origin_ui_session_id") or ""), str(evt.get("session_key") or "")
    from tui_gateway import notification_park
    if notification_park.park(evt):
        logger.debug("Parked unowned %s notification (origin=%r key=%r) until its owner returns",
                     evt_type, origin, key)
    elif deferred is not None:
        if is_delegation:
            deferred.append(evt)
        else:
            logger.debug("Dropping unowned %s notification during shutdown drain (origin=%r key=%r)",
                         evt_type, origin, key)
    else:
        # A durable replay stays pending: hand it back so the orphan sweep re-offers it once its owner
        # is live (#97202), and keep that retry out of WARNING.
        restored = is_delegation and bool(evt.get("restored"))
        (logger.warning if is_delegation and not restored else logger.debug)(
            "Dropping unowned %s notification (origin=%r key=%r) instead of delivering to session %s",
            evt_type, origin, key, sid)
        if is_delegation:
            from agent.subagents.background import return_completion_offer
            return_completion_offer(evt)


# A retried notice the canonical ledger refuses (SESSION_NOT_OWNED persists while a gateway owns the
# chat) waits before its requeue, doubling per session up to the kanban/loop poll period so the
# poller thread never delays those polls by more than one period.
_NOTIF_REFUSAL_BACKOFF_S = 0.25
_NOTIF_REFUSAL_BACKOFF_MAX_S = _KANBAN_POLL_SECONDS


def _notif_refusal_backoff(session: dict) -> None:
    """Wait before requeueing a refused notice: this session's next delay doubles, to a cap."""
    delay = session.get("_notif_refusal_delay") or _NOTIF_REFUSAL_BACKOFF_S
    session["_notif_refusal_delay"] = min(delay * 2, _NOTIF_REFUSAL_BACKOFF_MAX_S)
    time.sleep(delay)


def _notif_submit(rid: str, sid: str, session: dict, text: str, what: str, **kwargs) -> bool:
    """Only the execution gate can acknowledge a claimed notification turn. Every caller claimed ``running`` just
    before, so the token read here is its own; nothing else can claim while ``running`` stays True."""
    claim = session.get("_notif_turn_claim")
    try:
        accepted = _run_prompt_submit(rid, sid, session, text, **kwargs)
        if accepted:
            session.pop("_notif_refusal_delay", None)
        else:
            # A refusing admission already released ``running``, and a user prompt may own it since. A caller
            # that requeues the notice backs off first (_notif_refusal_backoff); the rest return at once.
            _notif_release_claim(session, claim)
        return accepted
    except Exception as exc:
        _notif_log_failure(what, exc)
        _notif_release_claim(session, claim)
        raise


def _notif_loop_status(sid: str, text: str) -> None:
    _emit("status.update", sid, {"kind": "loop", "text": text})


def _notif_slash_loop_tick(rid: str, sid: str, session: dict, mgr, wakeup: str) -> None:
    """Slash-command /loop wakeup: route through the slash pipeline, not the model. No model reply to evaluate, so the
    tick completes immediately — unless the command resolves to a prompt (skill command etc.), which runs as a normal
    turn whose post-turn hook completes the tick."""
    _notif_release_turn(session)
    try:
        parts = wakeup.lstrip()[1:].split(None, 1)
        resp = _methods["command.dispatch"](
            rid, {"name": parts[0] if parts else "", "arg": parts[1] if len(parts) > 1 else "", "session_id": sid})
        payload = (resp or {}).get("result") or {}
        if out := str(payload.get("output") or "").strip():
            _notif_loop_status(sid, out)
        if payload.get("type") == "send" and payload.get("message"):
            if not _notif_claim_turn(session):
                mgr.abandon_tick()
                _publish_session_control_snapshot(sid, session)  # back to the countdown, not "running now"
                return
            # Releases the claim on failure: the swallow below would otherwise leave the session busy for good.
            _notif_submit(rid, sid, session, payload["message"], "loop wakeup send failed")
            return
    except Exception:
        pass
    decision = mgr.complete_tick("")
    if decision.get("message"):
        _notif_loop_status(sid, decision["message"])
    _publish_session_control_snapshot(sid, session)  # next_due_at moved: clients re-anchor the countdown


def _notif_gateway_owns_heartbeat(session: dict, session_key: str) -> bool:
    """Whether the gateway's heartbeat poller owns this session's due tick.

    Desktop/TUI can attach to a messaging conversation, but its session-owner poller has no adapter
    route for the reply. Ownership is the gateway's LIVE routing index, not the row's immutable
    ``source``: ``gateway/run_heartbeat_restore.py`` only registers watches for a non-suspended,
    origin-bearing key whose current ``session_id`` is this one, so a row archived by /reset,
    auto-reset or compression rotation belongs to nobody there and must keep firing here. The index
    lives in the gateway's home store (the launch handle for a multiplexed gateway, the profile's
    own store for a per-profile gateway), so both are consulted; no entry is fail-open.
    """
    try:
        with _session_db(session) as db, _persistence_for(db) as own, _persistence_for(_get_db()) as launch:
            for store in {id(p): p for p in (own, launch) if p is not None}.values():
                if (entry := store.routing.routing_entry_for_session(session_key)) is not None:
                    return bool(entry.get("origin")) and not entry.get("suspended")
        return False
    except Exception:
        return False


def _maybe_fire_tui_heartbeat_tick(sid: str, session: dict) -> None:
    """Fire a due /heartbeat prompt for an idle TUI/Desktop/dashboard session (#102056, #103044).

    ``/heartbeat`` runs in the slash worker, whose CLI watchdog queues the due prompt into a
    ``_pending_input`` no turn loop ever drains — armed-but-dead. State is durable in SessionDB, so
    the session-owner process drives firing exactly like ``_maybe_fire_tui_loop_tick``: claim the
    idle session first (a racing user prompt wins), then re-enter through ``_run_prompt_submit`` as a
    plain user turn. A dispatch that never starts a turn rewinds the persisted fire so the tick stays
    due instead of being silently consumed.
    """
    try:
        from hermes_cli.heartbeat import HeartbeatManager
    except Exception:
        return
    if not (sid_key := session.get("session_key") or ""):
        return
    mgr = HeartbeatManager(session_id=sid_key)
    if not mgr.is_active() or not mgr.state.is_due() or _notif_gateway_owns_heartbeat(session, sid_key):
        return  # not due, or the gateway poller owns the routed conversation — stays due there
    if not _notif_claim_turn(session):
        return  # busy — the tick coalesces to the next idle poll
    claim = session.get("_notif_turn_claim")
    if not (prompt := mgr.due_prompt()):
        _notif_release_turn(session)
        return
    started = False
    try:
        _emit("status.update", sid, {"kind": "heartbeat", "text": f"♥ heartbeat #{mgr.state.fire_count} firing…"})
        started = bool(_run_prompt_submit(f"__heartbeat__{int(time.time() * 1000)}", sid, session, prompt))
    except Exception as exc:
        _notif_log_failure("heartbeat dispatch failed", exc)
    if not started:
        # A refusing admission already released ``running`` (a user prompt may own it since): release only our claim.
        _notif_release_claim(session, claim)
        with contextlib.suppress(Exception):
            mgr.abandon_fire()


def _loop_route_is_gateway_chat(state) -> bool:
    """A /loop set from a messaging chat carries the gateway's ``route`` (platform + chat_id); its wakeup scanner
    (``gateway/run_goals.py::_loop_wakeup_fire_one``) fires those and skips route-less CLI/TUI loops. Mirror it here
    so a Desktop viewer of the same session never consumes the tick and strands the reply off the chat."""
    route = getattr(state, "route", None) or {}
    return bool(route.get("platform") and route.get("chat_id"))


def _session_owns_live_wakeup_schedule(session: dict) -> bool:
    """True while THIS process's notification poller is the only driver of an active /loop or /heartbeat for
    ``session`` — the reapers must then keep the detached session (and with it the poller) alive, or the schedule
    freezes until a client reattaches. Gateway-routed schedules are fired by the gateway, so they never pin the
    session here. Bounded: a loop pauses at its tick budget and a stopped/paused schedule releases the session.
    Fail-open to False: an unreadable store must not make a session unreapable."""
    if not (sid_key := session.get("session_key") or ""):
        return False
    try:
        from hermes_cli.heartbeat import HeartbeatManager
        from hermes_cli.loops import LoopManager
        with _session_profile_runtime_scope(session, hydrate_secrets=False):
            loop = LoopManager(session_id=sid_key)
            if loop.is_active() and not _loop_route_is_gateway_chat(loop.state):
                return True
            heartbeat = HeartbeatManager(session_id=sid_key)
            return heartbeat.is_active() and not _notif_gateway_owns_heartbeat(session, sid_key)
    except Exception:
        logger.debug("wakeup-schedule check failed for %s", sid_key, exc_info=True)
        return False


def _session_owns_pending_process_notification(session: dict) -> bool:
    """True while a background process this session started will still report back into it (``notify_on_complete``
    or ``watch_patterns``): running, or its notice not yet routed (see ``agent.completion_notices.awaiting``). The notice
    reaches the model only through THIS session's notification poller, and closing the session kills the process
    (``agent_close``), so the reapers must keep it alive. Ownership is the set close() kills by — the agent's raw
    spawning task ids, which keep pre-compression ids after the session key rotates. Bounded by delivery: the session
    is released once routing admits the notice's turn (``running`` then protects it), requeues or drops it."""
    if session.get("_turn_cancel_requested"):
        # After Stop no notification turn can start until the user's next prompt (``_notif_claim_turn``), so a
        # pending notice is no reason to keep the session: the user's prompt resumes it like any other.
        return False
    from terminal_backends.process_registry import process_registry
    from agent.completion_notices.awaiting import awaits_notification
    return awaits_notification(process_registry, _session_process_owners(session))


def _session_process_owners(session: dict) -> set:
    """The raw spawning ids ``close()`` kills by (pre-compression ids included), plus the current key."""
    agent = session.get("agent")
    return {*getattr(agent, "_process_owner_task_ids", ()), str(session.get("session_key") or "")} - {""}


def _maybe_fire_tui_loop_tick(sid: str, session: dict) -> None:
    """Fire a due /loop wakeup for an idle TUI/Desktop/dashboard session (per-session poller, coarse cadence). Claims
    the session (running=True) before dispatching so a racing user prompt wins; the post-turn hook completes the tick."""
    try:
        from hermes_cli.loops import LoopManager, goal_blocks_loop_tick
    except Exception:
        return
    if not (sid_key := session.get("session_key") or ""):
        return
    mgr = LoopManager(session_id=sid_key)
    if not mgr.is_due() or goal_blocks_loop_tick(sid_key) or _loop_route_is_gateway_chat(mgr.state):
        return  # not due, or the gateway's wakeup scanner owns the routed chat — stays due there
    if not _notif_claim_turn(session):
        return  # busy — stays due, next poll retries
    claim = session.get("_notif_turn_claim")
    if not (wakeup := mgr.fire_tick()):
        _notif_release_turn(session)
        return
    rid = f"__loop__{int(time.time() * 1000)}"
    _publish_session_control_snapshot(sid, session)  # awaiting_response: clients swap the countdown for "running"
    try:
        _notif_loop_status(sid, f"↻ /loop wakeup #{mgr.state.ticks_fired if mgr.state else '?'} firing…")
        if wakeup.lstrip().startswith("/"):
            _notif_slash_loop_tick(rid, sid, session, mgr, wakeup)
        else:
            _emit("message.start", sid)
            if not _run_prompt_submit(rid, sid, session, wakeup):
                # Refused at admission (another surface owns the chat): no turn will settle this tick. Admission
                # already released ``running``; only the loop state rolls back here.
                _notif_abandon_loop_tick(sid, session, mgr)
    except Exception as exc:
        _notif_log_failure("loop wakeup dispatch failed", exc)
        _notif_release_claim(session, claim)  # still ours unless admission released it before raising
        _notif_abandon_loop_tick(sid, session, mgr)


def _notif_abandon_loop_tick(sid: str, session: dict, mgr) -> None:
    """Roll the fired tick back to the countdown. Never touches ``running``: it may be another turn's by now."""
    with contextlib.suppress(Exception):
        mgr.abandon_tick()
    _publish_session_control_snapshot(sid, session)  # back to the countdown, not "running now"


def _kb_first_line(value: Any, limit: int) -> str:
    lines = str(value).strip().splitlines()
    return f"\n{lines[0][:limit]}" if lines else ""


def _kb_completed(task, payload: dict, title: str) -> str:
    handoff = (_kb_first_line(payload["summary"], 200) if payload.get("summary")
               else _kb_first_line(task.result, 160) if getattr(task, "result", None) else "")
    return f" done — {title}{handoff}"


def _kb_timed_out(task, payload: dict, title: str) -> str:
    with contextlib.suppress(TypeError, ValueError):
        return f" timed out (max_runtime={int(payload.get('limit_seconds') or 0)}s); will retry"
    return " timed out (max_runtime=0s); will retry"


# kind -> (glyph, suffix after "Kanban <id>"); silent kinds (archived/unblocked) are absent → None.
_KANBAN_EVENT_FORMATTERS = {
    "completed": ("✔", _kb_completed),
    "blocked": ("⏸", lambda t, p, title: " blocked" + (f": {str(p.get('reason'))[:160]}" if p.get("reason") else "")),
    "gave_up": ("✖", lambda t, p, title: " gave up after repeated spawn failures"
                + (f"\n{str(p.get('error'))[:200]}" if p.get("error") else "")),
    "crashed": ("✖", lambda t, p, title: " worker crashed (pid gone); dispatcher will retry"),
    "timed_out": ("⏱", _kb_timed_out),
    "status": ("🔄", lambda t, p, title: f" → {p.get('status') or ''}"),
}


def _format_kanban_event_text(sub: dict, task, ev, board_slug: str) -> Optional[str]:
    """Single-line notification text for one kanban event; wording mirrors gateway/kanban_watchers.py (reads the same
    as on Telegram). None for silent kinds."""
    if (entry := _KANBAN_EVENT_FORMATTERS.get(getattr(ev, "kind", ""))) is None:
        return None
    glyph, fmt = entry
    task_id = sub.get("task_id", "")
    title = (getattr(task, "title", None) or task_id)[:120]
    who = getattr(task, "assignee", None) or ""
    prefix = f"{glyph} " + (f"[{board_slug}] " if board_slug else "") + (f"@{who} " if who else "")
    return f"{prefix}Kanban {task_id}{fmt(task, getattr(ev, 'payload', None) or {}, title)}"


def _kb_board_key(_kb, board_meta) -> tuple[str, str]:
    """(slug, resolved DB identity) — multiple slugs can point at one DB when HERMES_KANBAN_DB pins it."""
    slug = (board_meta or {}).get("slug") or _kb.DEFAULT_BOARD
    db_path = (board_meta or {}).get("db_path")
    try:
        return slug, str(Path(db_path).expanduser().resolve() if db_path else _kb.kanban_db_path(slug).resolve())
    except Exception:
        return slug, f"slug:{slug}"


def _kb_stray_delegate_keys(session: dict, session_key: str) -> tuple:
    """This session's marked delegate subagent ids, looked up once per live session. Before the reserved child
    kept its ``_delegate_from`` marker, ``kanban_create`` resolved the parent's key to the unmarked child and
    subscribed the card under the child's id, so its completions went to the subagent (#150198)."""
    if (cached := session.get("_kanban_stray_keys")) is not None:
        return cached
    import sqlite3
    from persistence.core.errors import PermanentStoreError, StoreUnavailable, TransientStoreError
    try:
        with _session_db(session) as db, _persistence_for(db) as persistence:
            if persistence is None:
                return ()  # store unavailable: not cached, so a later poll retries
            keys = persistence.lineage.delegate_descendant_ids(session_key)
    except (sqlite3.Error, TransientStoreError, PermanentStoreError, StoreUnavailable) as exc:
        # busy/locked store: not cached, so a later poll retries
        _notif_log_failure("kanban stray-subscription lookup failed", exc)
        return ()
    session["_kanban_stray_keys"] = keys
    return keys


def _kb_reclaim_stray_subs(_kbn, slug: str, session_key: str, stray: tuple) -> bool:
    """Re-key ``tui`` subscriptions bound to this session's own subagents back onto it. True when the board is
    clean afterwards (nothing to move, or moved); False on a DB error so the caller retries next poll."""
    import sqlite3
    from hermes_cli import kanban_db_connect as _kbc
    try:
        if not any(_kbn.count_notify_subs(board=slug, platform="tui", chat_id=k) for k in stray):
            return True
        with contextlib.closing(_kbc.connect(board=slug)) as conn:
            _kbn.retarget_notify_subs(conn, platform="tui", from_chat_ids=stray, to_chat_id=session_key)
        return True
    except sqlite3.Error as exc:  # busy/locked board: the caller retries next poll
        _notif_log_failure(f"kanban stray-subscription reclaim failed on {slug}", exc)
        return False


def _kb_poll_board(_kb, slug: str, session_key: str, stray: tuple = (), unreclaimed: list | None = None) -> list:
    """Claim + format this session's unseen events on one board. One poller per live session: the board is not opened
    writable unless it has a subscription owned by this exact session (a failed read-only probe — locked/corrupt DB —
    falls through so delivery is preserved). A board whose stray-subscription reclaim failed lands in ``unreclaimed``."""
    from hermes_cli import kanban_db_connect as _kbc
    from hermes_cli import kanban_db_notify as _kbn
    if stray and not _kb_reclaim_stray_subs(_kbn, slug, session_key, stray) and unreclaimed is not None:
        unreclaimed.append(slug)
    with contextlib.suppress(Exception):
        if _kbn.count_notify_subs(board=slug, platform="tui", chat_id=session_key) == 0:
            return []
    try:
        conn = _kbc.connect(board=slug)
    except Exception:
        return []
    texts: list = []
    with contextlib.closing(conn):
        try:
            subs = _kbn.list_notify_subs(conn)
        except Exception:
            return []
        for sub in subs:
            if (sub.get("platform") or "").lower() != "tui" or sub.get("chat_id") != session_key:
                continue
            sub_ident = dict(task_id=sub["task_id"], platform=sub["platform"], chat_id=sub["chat_id"],
                             thread_id=sub.get("thread_id") or "")
            _old, _new, events = _kbn.claim_unseen_events_for_sub(conn, kinds=_KANBAN_NOTIFY_KINDS, **sub_ident)
            if not events:
                continue
            task = _kb.get_task(conn, sub["task_id"])
            from gateway.kanban_watchers_notifier import diagnostic_event
            from gateway.warning_notifications import DiagnosticText
            for ev in events:
                text = _format_kanban_event_text(sub, task, ev, slug)
                if text:
                    texts.append(DiagnosticText(text) if diagnostic_event(ev) else text)
            # Unsubscribe only on archive: ``done`` is reversible in review/controller flows, so keeping the sub lets a
            # later reopen notify the same session. The claimed cursor prevents replay.
            if task and getattr(task, "status", "") == "archived":
                with contextlib.suppress(Exception):
                    _kbn.remove_notify_sub(conn, **sub_ident)
    return texts


def _collect_kanban_notifications(session: dict) -> list:
    """Claim unseen terminal kanban events for this session's ``platform="tui"`` subscriptions (``kanban_create``
    auto-subscribes with ``chat_id=HERMES_SESSION_KEY``; no "tui" messaging adapter exists, so this poller is the
    delivery path). Same atomic cursor-claim as the gateway notifier: exactly-once even if a gateway polls the same DB.

    See #59890.
    """
    session_key = str(session.get("session_key") or "")
    if not session_key or session.get("_finalized"):
        return []
    try:
        from hermes_cli import kanban_db as _kb
    except Exception:
        return []
    try:
        boards = _kb.list_boards(include_archived=False)
    except Exception:
        try:
            boards = [_kb.read_board_metadata(_kb.DEFAULT_BOARD)]
        except Exception:
            return []
    # dict keyed by resolved DB identity: first slug per DB wins (a pinned HERMES_KANBAN_DB aliases slugs).
    unique = {}
    for slug, resolved in (_kb_board_key(_kb, board_meta) for board_meta in boards):
        unique.setdefault(resolved, slug)
    stray, unreclaimed = _kb_stray_delegate_keys(session, session_key), []
    texts = [t for slug in unique.values() for t in _kb_poll_board(_kb, slug, session_key, stray, unreclaimed)]
    if stray and not unreclaimed:
        session["_kanban_stray_keys"] = ()  # every board is clean; stop probing
    return texts


def _notif_poll_kanban(sid: str, session: dict) -> None:
    with _session_profile_runtime_scope(session):
        _notif_poll_kanban_scoped(sid, session)


def _notif_poll_kanban_scoped(sid: str, session: dict) -> None:
    """One kanban poll: emit new texts, buffer them, and run the buffered batch as a turn if idle. Events are
    cursor-claimed (never re-queued), so they wait in the buffer instead of dropping the agent turn."""
    try:
        texts = _collect_kanban_notifications(session)
    except Exception as exc:
        _notif_log_failure("kanban notification poll failed", exc)
        texts = []
    for text in texts:
        from gateway.warning_notifications import DiagnosticText, render_notification
        render_notification(lambda: _emit("status.update", sid, {"kind": "process", "text": text}),
                            platform="tui", diagnostic=isinstance(text, DiagnosticText))
    if texts:
        session.setdefault("_kanban_pending", []).extend(texts)
    if not session.get("_kanban_pending") or not _notif_claim_turn(session):
        return
    with session["history_lock"]:
        pending = session.get("_kanban_pending") or []
        from gateway.warning_notifications import DiagnosticText, warning_notifications_enabled
        split = not warning_notifications_enabled("tui")
        diagnostic = split and isinstance(pending[0], DiagnosticText)
        batch = [text for text in pending if not split or isinstance(text, DiagnosticText) == diagnostic]
        session["_kanban_pending"] = [text for text in pending if split and isinstance(text, DiagnosticText) != diagnostic]
    from session_rules.display_kinds import INTERNAL_NOTIFICATION_DISPLAY_KIND, notice_presentation
    with contextlib.suppress(Exception):
        _notif_submit(f"__notif__{int(time.time() * 1000)}", sid, session, "\n".join(batch),
                      "kanban notification dispatch failed", display_kind=INTERNAL_NOTIFICATION_DISPLAY_KIND,
                      display_metadata=notice_presentation({"notification_category": "diagnostic"} if diagnostic else None))


def _notif_defer_event(evt, claim, put=None):
    from agent.subagents.background import defer_completion_delivery
    from terminal_backends.process_registry import process_registry
    if evt.get("type", "completion") == "completion":
        from tools.process_completion_delivery import release
        if claim:
            release(process_registry, evt, claim)
    elif claim:
        defer_completion_delivery(evt['delegation_id'], claim)
    (put or process_registry.completion_queue.put)(evt)


def _background_notifications_off(session: dict) -> bool:
    """Whether the owning profile set ``display.background_process_notifications: off``. Same
    gate the messaging gateway applies to its process-event injection; only ``off`` matters
    here (the other modes shape gateway chat receipts, not agent wakes)."""
    with _session_profile_runtime_scope(session):
        raw = (_load_cfg().get("display") or {}).get("background_process_notifications")
    return raw is False or str(raw or "").strip().lower() == "off"


def _notif_requeue_if_pending(registry, evt: dict) -> bool:
    """Return a contended durable event to the shared queue, never a settled duplicate."""
    if evt.get("type") != "async_delegation":
        return False
    try:
        from agent.subagents.background import get_event_delivery_state
        pending = get_event_delivery_state(evt) == "pending"
    except Exception:
        # A transient DB failure cannot justify losing the sole RAM copy.
        logger.debug("Could not classify unclaimed delegation event; keeping it for retry", exc_info=True)
        pending = True
    if pending:
        with _notif_routing_lock(registry):
            registry.completion_queue.put(evt)
    return pending


def _notif_dispatch_event(sid: str, session: dict, evt: dict, text: str, claim: str) -> None:
    """Run a notification turn after the durable event and idle session were both claimed."""
    from agent.subagents.background import complete_event_delivery, release_event_delivery
    from terminal_backends.process_registry import process_registry
    from agent.completion_notices.rendering import WAKE_NOTICE_KINDS
    from session_rules.display_kinds import INTERNAL_NOTIFICATION_DISPLAY_KIND, notice_presentation
    turn_claim = session.get("_notif_turn_claim")

    kwargs: dict[str, Any] = {}
    if evt.get("type") == "async_delegation":
        kwargs = {"display_kind": "async_delegation_complete", "display_metadata": _async_delegation_display_metadata(evt)}
    elif evt.get("type") == "heartbeat":
        # The process status row already shows the running job; hide the model-facing wake.
        from agent.completion_notices.rendering import HEARTBEAT_DISPLAY_KIND
        kwargs = {"display_kind": HEARTBEAT_DISPLAY_KIND, "display_metadata": notice_presentation()}
    elif (kind := WAKE_NOTICE_KINDS.get(evt.get("type"))) is not None:  # the card the gateway gives a local session
        kwargs = {"display_kind": kind.display_kind, "display_metadata": {"display_text": kind.title(evt)}}
    else:  # a single watch match, watch notice or completion: a producer's result, never the user's words
        kwargs = {"display_kind": INTERNAL_NOTIFICATION_DISPLAY_KIND}
    if kwargs["display_kind"] == INTERNAL_NOTIFICATION_DISPLAY_KIND:
        kwargs["display_metadata"] = notice_presentation(kwargs.get("display_metadata"))
    from agent.notification_presentation import diagnostic_process_event
    if diagnostic_process_event(evt):
        kwargs.setdefault("display_metadata", {})["notification_category"] = "diagnostic"
    try:
        if not _notif_submit(f"__notif__{int(time.time() * 1000)}", sid, session, text,
                             "notification poller dispatch failed", report_ownership_refusal=False, **kwargs):
            _notif_defer_event(evt, claim)
            _notif_refusal_backoff(session)  # requeued: queue.get(timeout=...) would never wait
            return
    except Exception:
        _notif_release_claim(session, turn_claim)
        release_event_delivery(evt, claim)
        _notif_requeue_if_pending(process_registry, evt)
        return
    complete_event_delivery(evt, claim)


# Result kinds one turn may carry together; liveness ticks (heartbeat, watch_overflow_*) keep their own turns.
_TURN_BATCH_TYPES = ("completion", "async_delegation", "watch_match", "watch_disabled")


def _notif_reserve_event(sid: str, session: dict, registry, *, event, owned: bool = False,
                         resolve=None, deferred=None):
    """Dequeue/classify one event while the caller holds ``completion_routing_lock``.

    Formatting, durable claims, UI emission, sleeping, and model dispatch happen after
    this reservation.  Busy/foreign events are visible in the queue again before the
    lock is released, so the active current-turn carrier can never observe a false
    empty boundary caused by this poller.
    """
    queue = registry.completion_queue
    evt = event

    evt_type = evt.get("type", "completion")
    from terminal_backends.hosted_scope import event_visible
    if not event_visible(evt) or (not owned and _notification_event_belongs_elsewhere(
            sid, session, evt, resolve=resolve)):
        (deferred.append if deferred is not None else queue.put)(evt)
        return None, "foreign"
    if (not owned and _notification_event_requires_owner(evt)
            and not _session_owns_notification_event(sid, session, evt, resolve=resolve)):
        return evt, "unowned"
    if evt_type == "completion" and registry.is_completion_consumed(evt.get("session_id", "")):
        return None, "consumed"
    # The receiver's own post-turn drain must not immediately launch another
    # turn for the input it just rolled back. Pollers may retry after backoff.
    if "_notif_retry_at" in evt:
        if (owned and evt.pop("_notif_skip_followup", False)) or time.monotonic() < evt["_notif_retry_at"]:
            queue.put(evt)
            return None, "deferred"
        evt.pop("_notif_retry_at", None)
        evt.pop("_notif_skip_followup", None)

    with session.get("history_lock", contextlib.nullcontext()):
        busy = _notif_busy(session) or session.get("_finalized")
    if busy:
        queue.put(evt)
        return evt, "busy"
    return evt, "reserved"


def _notif_handle_event(sid, session, evt, emitted, registry, fmt, action, completions) -> None:
    """Format/emit outside routing reservation, then claim DB row before ``running``."""
    evt_type, is_delegation = evt.get("type", "completion"), evt.get("type") == "async_delegation"
    try:
        text = fmt(evt)
    except Exception:
        if action == "reserved":
            with _notif_routing_lock(registry):
                registry.completion_queue.put(evt)
        logger.exception("Could not format notification; kept for retry")
        return
    if not text:
        return

    # Emit once per dedup key: a requeued completion would otherwise re-emit every
    # poll while busy, while distinct watch matches remain visible.
    dedup_key = _notification_event_dedup_key(evt)
    if dedup_key not in emitted:
        from agent.completion_notices.rendering import (
            WAKE_NOTICE_KINDS, async_delegation_display_text, process_completion_display_text)
        kind = WAKE_NOTICE_KINDS.get(evt_type)
        display_text = (async_delegation_display_text(evt) if is_delegation
                        else process_completion_display_text([evt]) if evt_type == "completion"
                        else kind.title(evt) if kind is not None else text)
        from agent.notification_presentation import diagnostic_process_event
        from gateway.warning_notifications import render_notification
        render_notification(lambda: _emit("status.update", sid, {"kind": "process", "text": display_text}),
                            platform="tui", diagnostic=diagnostic_process_event(evt))
        emitted.add(dedup_key)
    from agent.completion_notices.rendering import OPT_IN_WAKE_TYPES
    if evt_type not in OPT_IN_WAKE_TYPES and _background_notifications_off(session):
        # The user opted out of process-driven agent wakes: the status row above is the whole
        # delivery. Subagent results and async_rewake hook wakes are not process notifications and still land.
        return
    if action != "reserved":
        return
    if completions is not None and evt_type in _TURN_BATCH_TYPES:
        completions.append((evt, text))
        return

    _notif_dispatch_single(sid, session, registry, evt, text)


def _notif_dispatch_single(sid, session, registry, evt, text):
    from agent.subagents.background import claim_event_delivery
    # A racing user prompt gets priority.  Crucially, ``running`` is published only
    # after the durable claim succeeds; reconciliation returning None cannot wedge UI.
    try:
        with _session_turn_admission(session) as admitted:
            if (not admitted or session.get("running") or session.get("_finalized")
                    or session.get("_turn_cancel_requested")):
                claim = None
                raced_busy = True
            else:
                raced_busy = False
                claim = claim_event_delivery(evt, "tui-poller")
                if claim is not None:
                    session["running"] = True
                    session["_notif_turn_claim"] = object()
    except Exception:
        _notif_requeue_if_pending(registry, evt)
        logger.exception("Could not claim notification; kept for retry")
        return
    if raced_busy:
        with _notif_routing_lock(registry):
            registry.completion_queue.put(evt)
        return
    if claim is None:
        _notif_requeue_if_pending(registry, evt)
        return
    _notif_dispatch_event(sid, session, evt, text, claim)


def _notif_restore_completions(registry, notifications, deferred):
    from tools.process_completion_delivery import delivered, requeue_front
    retry = [event for event, _ in notifications if not delivered(registry, event)]
    if deferred is not None:
        deferred.extend(retry)
    else:
        requeue_front(registry, retry)


def _notif_process_completion_receipt(registry, claimed, text):
    """Settle claims from the receiver's terminal callback, never thread admission."""
    from agent.subagents.background import complete_event_delivery, release_event_delivery
    from agent.notification_delivery import notification_input_committed
    from agent.completion_notices.rendering import PROCESS_COMPLETE_DISPLAY_KIND
    once = threading.Lock()
    settled = False

    def receipt(payload):
        nonlocal settled
        with once:
            if settled:
                return
            settled = True
        if notification_input_committed(payload, text, PROCESS_COMPLETE_DISPLAY_KIND):
            for event, _text, claim in claimed:
                complete_event_delivery(event, claim)
        else:
            for event, _text, claim in claimed:
                release_event_delivery(event, claim)
                event["_notif_skip_followup"] = True
                delay = min(_NOTIF_REFUSAL_BACKOFF_MAX_S, event.get("_notif_delay", _NOTIF_REFUSAL_BACKOFF_S))
                event["_notif_retry_at"] = time.monotonic() + delay
                event["_notif_delay"] = delay * 2
            _notif_restore_completions(registry, [(event, text) for event, text, _ in claimed], None)
    return receipt


def _notif_dispatch_completions(sid, session, notifications, registry, deferred):
    from agent.completion_notices.rendering import PROCESS_COMPLETE_DISPLAY_KIND, ProcessNotificationBatch
    from agent.subagents.background import claim_event_delivery, release_event_delivery

    if not notifications:
        return
    if len(notifications) == 1 and notifications[0][0].get("type", "completion") != "completion":
        _notif_dispatch_single(sid, session, registry, *notifications[0])
        return
    if not _notif_claim_turn(session):
        with _notif_routing_lock(registry):
            for event, _text in notifications:
                (deferred.append if deferred is not None else registry.completion_queue.put)(event)
        if deferred is None:
            time.sleep(0.25)
        return
    turn_claim = session.get("_notif_turn_claim")
    claimed: list = []
    try:
        for event, event_text in notifications:
            claim = claim_event_delivery(event, "tui-completion-batch")
            if claim is not None:
                claimed.append((event, event_text, claim))
            else:
                _notif_requeue_if_pending(registry, event)
        batch = ProcessNotificationBatch(tuple((event, event_text) for event, event_text, _claim in claimed))
        text = batch.render(registry)
    except Exception as exc:
        _notif_log_failure("completion batch preparation failed", exc)
        _notif_release_turn(session)
        for event, _text, claim in claimed:
            release_event_delivery(event, claim)
        _notif_restore_completions(registry, notifications, deferred)
        return
    if text is None:
        _notif_release_turn(session)
        for event, _text, claim in claimed:
            release_event_delivery(event, claim)
        return
    try:
        if text is not None:
            if not _notif_submit(f"__notif__{int(time.time() * 1000)}", sid, session, text,
                                 "completion batch dispatch failed", display_kind=PROCESS_COMPLETE_DISPLAY_KIND,
                                 report_ownership_refusal=False,
                                 terminal_callback=_notif_process_completion_receipt(registry, claimed, text),
                                 display_metadata={"display_text": batch.display_text(registry)}):
                for event, _text, claim in claimed:
                    _notif_defer_event(event, claim,
                        deferred.append if deferred is not None else registry.completion_queue.put)
                if deferred is None:  # requeued onto the live queue (a shutdown drain hands them back)
                    _notif_refusal_backoff(session)
                return
    except Exception:
        _notif_release_claim(session, turn_claim)
        for event, _text, claim in claimed:
            release_event_delivery(event, claim)
        _notif_restore_completions(registry, notifications, deferred)
        return


def _notif_handle_ready(sid, session, events, emitted, registry, fmt, deferred, *, owned=False, reservations=None, dispatch=None):
    """Present one bounded snapshot; classify post-turn events under the same routing reservation."""
    # A collecting caller owns its returned events; the live consumer must restore
    # foreign results to the shared queue before releasing the routing lock.
    return_foreign = deferred if dispatch is not None else None
    dispatch = dispatch or _notif_dispatch_completions
    completions = []
    hand_back = deferred.append if deferred is not None else registry.completion_queue.put
    resolve = _NotifLineage(None, session)
    for index, event in enumerate(events):
        action = reservations[index] if reservations is not None else None
        try:
            if event.get("type", "completion") not in _TURN_BATCH_TYPES:
                dispatch(sid, session, completions, registry, deferred)
                completions = []
            if reservations is None:
                with _notif_routing_lock(registry):
                    event, action = _notif_reserve_event(
                        sid, session, registry, event=event, owned=owned, resolve=resolve,
                        deferred=return_foreign)
            if action == "unowned" and event is not None:
                # The park takes a ledger hold outside the short routing reservation.
                _notif_unowned_event(sid, event, deferred)
            elif event is not None:
                _notif_handle_event(sid, session, event, emitted, registry, fmt, action, completions)
        except Exception:
            # Busy/foreign copies are already queued; return only detached reservations.
            with _notif_routing_lock(registry):
                if event is not None and action in (None, "reserved", "unowned"):
                    hand_back(event)
                for offset, remaining in enumerate(events[index + 1:], index + 1):
                    if reservations is None or reservations[offset] in ("reserved", "unowned"):
                        hand_back(remaining)
            dispatch(sid, session, completions, registry, deferred)
            from agent.subagents.background import return_completion_offer
            if event is not None:
                return_completion_offer(event)
            raise
    dispatch(sid, session, completions, registry, deferred)


def _notif_take_for_turn(sid: str, session: dict):
    """Fold this session's ready results into a turn the caller already claimed (the queued-prompt drain), so the
    prompt and the results that arrived meanwhile run as ONE turn. Same ownership, dedup, opt-out and delivery
    claims as the post-turn safety net; other event kinds go back to the queue for the poller. Returns
    ``(text, settle)``: ``text`` None = nothing to fold; ``settle(True)`` acknowledges the claims once the turn
    was admitted, ``settle(False)`` hands them back to the queue (refused or failed dispatch)."""
    from terminal_backends.process_registry import process_registry as registry
    from agent.completion_notices.awaiting import drained_for
    from agent.completion_notices.rendering import (
        ProcessNotificationBatch, format_process_notification, should_surface_notification)
    from agent.subagents.background import claim_event_delivery, complete_event_delivery, release_event_delivery
    noted, deferred, claimed = [], [], []
    owns = lambda e: registry._owns_event(
        e, session.get("session_key", ""), lambda evt: _session_owns_notification_event(sid, session, evt),
        e.get("type") == "async_delegation")
    try:
        with _session_profile_runtime_scope(session), drained_for(registry, owns) as mine:
            events = [e for e in mine if should_surface_notification(e)]
            deferred += [e for e in events if e.get("type", "completion") not in _TURN_BATCH_TYPES]
            results = [e for e in events if e.get("type", "completion") in _TURN_BATCH_TYPES]
            try:
                _notif_handle_ready(
                    sid, session, results,
                    session.setdefault("_notification_emitted", set()), registry, format_process_notification,
                    deferred, owned=True, reservations=["reserved"] * len(results),
                    dispatch=lambda _s, _ss, notes, _r, _d: noted.extend(notes))
            except Exception:  # the raising event's offer is returned; the rest is on ``deferred``
                logger.exception("queued-prompt notification routing failed")
            for event, text in noted:
                if (claim := claim_event_delivery(event, "tui-queued-prompt")) is not None:
                    claimed.append((event, text, claim))
            text = ProcessNotificationBatch(tuple((e, t) for e, t, _c in claimed)).render(registry)
    except Exception:  # ledger busy/unreadable or a bad payload: the prompt still runs, results replay later
        logger.exception("queued-prompt notification preparation failed")
        for event, _text, claim in claimed:
            release_event_delivery(event, claim)
        claimed, text = [], None
    finally:
        for event in deferred:
            registry.completion_queue.put(event)

    def settle(accepted: bool) -> None:
        for event, _text, claim in claimed:
            complete_event_delivery(event, claim) if accepted else _notif_defer_event(event, claim)
    if text is None:
        settle(True)  # every claimed result was consumed meanwhile: nothing left to deliver
    return text, settle


def _notif_drain_ready(sid, session, registry, *, snapshot=None):
    """Reserve one queue snapshot without leaving a ready result temporarily invisible."""
    ready, actions = [], []
    with _notif_routing_lock(registry):
        queue = registry.completion_queue
        count = queue.qsize()
        if snapshot is None:
            from queue import Empty
            snapshot = []
            for _ in range(max(0, count)):
                try:
                    snapshot.append(queue.get_nowait())
                except Empty:
                    break
        resolve = _NotifLineage(None, session)
        for index, event in enumerate(snapshot):
            try:
                event, action = _notif_reserve_event(
                    sid, session, registry, event=event, resolve=resolve)
            except Exception:
                # Classification failed before the caller received our reservations.
                # Return detached copies too; busy/foreign copies already rejoined the queue.
                from tools.process_completion_delivery import requeue_front
                pending = [evt for evt, state in zip(ready, actions) if state in ("reserved", "unowned")]
                requeue_front(registry, pending + snapshot[index:])
                raise
            if event is not None:
                ready.append(event)
                actions.append(action)
    return ready, actions


def _notif_process_boundary_allowed(sid, session):
    from tui_gateway import server_requests
    with session["history_lock"]:
        return bool(session.get("running") and not session.get("_turn_cancel_requested")
                    and not session.get("_finalized") and not session.get("queued_prompt")
                    and not (sid and bool(server_requests.open_requests(sid)
                                         or isinstance(session.get("_compute_host_open_request"), dict))))


def _notif_bound_process_boundary_allowed(sid):
    session = _notif_locked_sessions(lambda ss: ss.get(sid), None)
    return session is not None and _notif_process_boundary_allowed(sid, session)


def _notification_poller_loop(stop_event: threading.Event, sid: str, session: dict) -> None:
    with _session_profile_runtime_scope(session):
        _notification_poller_scoped_loop(stop_event, sid, session)


def _notification_poller_scoped_loop(stop_event: threading.Event, sid: str, session: dict) -> None:
    """Daemon thread (started by _init_session()) that drains the process-global completion_queue for this session
    (ownership routing: _notif_handle_event), claims the events parked while their owner was not live
    (``notification_park``), and polls ``kanban_notify_subs`` every ``_KANBAN_POLL_SECONDS`` — the
    delivery path for platform="tui" rows.

    Also polls ``kanban_notify_subs`` every ``_KANBAN_POLL_SECONDS`` for this session's TUI kanban
    subscriptions and delivers terminal task events the same way (status.update + agent turn) — the delivery
    path tools/kanban_tools.py documents for platform="tui" rows (issue #59890).
    """
    from agent.subagents import background as async_delegation
    from terminal_backends.process_registry import process_registry
    from agent.completion_notices.awaiting import release as release_in_flight, take_ready
    from tui_gateway import notification_park
    from agent.completion_notices.rendering import format_process_notification
    process_registry.restore_completions()  # first consumer in a TUI process (#123265)
    queue = process_registry.completion_queue
    emitted = session.setdefault("_notification_emitted", set())
    foreign, waiting = notification_park.Passed(), notification_park.Passed()
    skip = lambda evt: evt in foreign or evt in waiting and _notif_busy(session)
    select = lambda events: _notif_select_queued(sid, session, events, foreign, waiting)
    last_kanban_poll = last_loop_poll = 0.0
    while not stop_event.is_set() and not session.get("_finalized"):
        now = time.monotonic()
        # Completions whose owner process died after this one started (#97202); throttled per profile home.
        async_delegation.maybe_sweep_orphaned_completions(queue)
        # /loop and /heartbeat wakeup drivers: fire a due tick for THIS session while idle (same claim-under-lock
        # as kanban dispatch). An active non-parked /goal owns the idle boundary and defers the loop tick.
        if now - last_loop_poll >= _LOOP_POLL_SECONDS:
            last_loop_poll = now
            for what, fire in (("loop wakeup", _maybe_fire_tui_loop_tick), ("heartbeat", _maybe_fire_tui_heartbeat_tick)):
                try:
                    fire(sid, session)
                except Exception as tick_exc:
                    _notif_log_failure(f"{what} poll failed", tick_exc)
        if now - last_kanban_poll >= _KANBAN_POLL_SECONDS:
            last_kanban_poll = now
            _notif_poll_kanban(sid, session)
        # Dequeue and in-flight hold are one step: until routing admits a turn, requeues or drops each event, its
        # owner session stays protected from the reapers (it is in neither the queue nor ``running`` meanwhile).
        # Addressed events parked while their owner was not live (notification_park): once this session proves it
        # owns one, it is this session's to deliver, ahead of the shared queue.
        if not queue.empty() or notification_park.parked():
            scope = _notif_ownership_scope(sid, session)
            foreign.refresh(scope)
            waiting.refresh(scope)
        else:  # nothing left to judge: let go of the events behind expired verdicts
            foreign.prune()
            waiting.prune()
        parked = _notif_claim_parked(sid, session, foreign)
        ready, actions, snapshot = [], [], []
        try:
            # Reaper coverage and carrier visibility are separate handoffs: hold every
            # dequeued owner, and return busy/foreign events before releasing routing.
            with _notif_routing_lock(process_registry):
                snapshot = take_ready(queue, 0, skip=skip, select=select)
                ready, actions = _notif_drain_ready(sid, session, process_registry, snapshot=parked + snapshot)
            if ready:
                _notif_handle_ready(sid, session, ready, emitted, process_registry,
                                    format_process_notification, None, reservations=actions)
        except Exception as exc:
            # Keep the session's bot mailbox and tickers alive after a bad event.
            _notif_log_failure("notification dispatch failed", exc)
        finally:
            release_in_flight(snapshot)
            notification_park.unhold(parked)
        if not ready or "busy" in actions:
            # Never keep the carrier routing lock while waiting for the next event.
            timeout = 0.25 if ready or waiting and _notif_busy(session) else 0.5
            if snapshot or parked:
                stop_event.wait(timeout)
            else:
                with queue.not_empty:
                    queue.not_empty.wait_for(lambda: any(not skip(evt) for evt in queue.queue), timeout)
    # A bounded shutdown pass: park unowned events and return every unrouted copy.
    snapshot, deferred = [], []
    try:
        with _notif_routing_lock(process_registry):
            snapshot = take_ready(queue, 0)
            ready, actions = _notif_drain_ready(sid, session, process_registry, snapshot=snapshot)
        _notif_handle_ready(sid, session, ready, emitted, process_registry,
                            format_process_notification, deferred, reservations=actions)
    except Exception as exc:
        _notif_log_failure("notification shutdown drain failed", exc)
        logger.exception("Notification shutdown drain traceback")
    finally:
        with _notif_routing_lock(process_registry):
            for evt in deferred:
                queue.put(evt)
        release_in_flight(snapshot)


def _async_delegation_display_metadata(evt: dict) -> dict:
    """Build display-only metadata before the completion event is formatted."""
    from agent.completion_notices.rendering import async_delegation_display_text
    raw_results = evt.get("results")
    results: list[dict] = [r for r in raw_results if isinstance(r, dict)] if isinstance(raw_results, list) else []
    task_count = len(results) or 1
    completed_count = sum(1 for r in results if r.get("status") in {"completed", "success"})
    failed_count = sum(1 for r in results if r.get("status") in {"failed", "error"})
    duration = evt.get("total_duration_seconds") or evt.get("duration_seconds")
    return {"display_text": async_delegation_display_text(evt),
            "delegation_id": str(evt.get("delegation_id") or ""), "task_count": task_count,
            "completed_count": completed_count or task_count - failed_count, "failed_count": failed_count,
            **({"duration_seconds": duration} if isinstance(duration, (int, float)) else {})}


_desktop_ui_wired = False


def _wire_desktop_sinks() -> None:
    """Idempotently wire process-registry and desktop-tool sinks to renderer events: `agent.terminal.output` and
    `terminal.close` (drops a tab without killing the process) route to the window owning the process; desktop-only
    tools pass the turn's ``HERMES_UI_SESSION_ID`` as ``sid``. `_emit` is thread-safe."""
    global _desktop_ui_wired
    from terminal_backends.process_registry import process_registry

    def _owner_sid(session) -> str:
        # session may be None (process already finished/pruned) — the tab can still linger and be closed.
        session_key = str(getattr(session, "session_key", "") or "") if session is not None else ""
        if not session_key:
            return ""
        with _sessions_lock:
            return next((sid for sid, s in _sessions.items() if str(s.get("session_key") or "") == session_key), "")
    if getattr(process_registry, "on_output", None) is None:
        process_registry.on_output = lambda session, chunk: _emit(
            "agent.terminal.output", _owner_sid(session), {"process_id": session.id, "chunk": chunk})
    if getattr(process_registry, "on_close", None) is None:
        process_registry.on_close = lambda session, pid: _emit("terminal.close", _owner_sid(session), {"process_id": pid})
    if not _desktop_ui_wired:
        with contextlib.suppress(Exception):
            from tools import desktop_ui
            desktop_ui.set_emitter(lambda sid, event, payload: _emit(event, sid, payload))
            _desktop_ui_wired = True


# (stop_event, thread) for every poller started in this process, pruned of dead threads on each spawn. Test teardowns
# reap leaked pollers through it: an unjoined poller steals events off the process-global queue in a LATER test.
_notification_pollers: list = []


def _start_notification_poller(sid: str, session: dict) -> threading.Event:
    """Start the background notification poller for a TUI session (thread name is greppable)."""
    _wire_desktop_sinks()
    stop = threading.Event()
    t = threading.Thread(target=_notification_poller_loop, args=(stop, sid, session), daemon=True, name=f"tui-notif-poller-{sid}")
    _notification_pollers[:] = [(s, th) for (s, th) in _notification_pollers if th.is_alive()] + [(stop, t)]
    t.start()
    return stop


def from_hud(surface: str, params: dict) -> bool:
    """Whether a submit came from the HUD: typed or voice chat (``hud``), or a live-voice request spoken there."""
    return surface == "hud" or (surface == "voice-live" and params.get("hud_origin") is True)


def bind_voice_live_turn(session: dict, voice_context: Any, display_metadata: dict | None) -> dict | None:
    """Bind a live-voice submit's spoken transcript to THIS turn's envelope: its ``display_metadata``,
    which a queued turn keeps, so a later submit or an internal turn never inherits it. The model gets
    it in the voice note, the row keeps it for compaction, and display views strip it. The session copy
    is only the last submit's, for a caller that asks without an envelope; anything else clears it."""
    from session_rules.voice_transcripts import VOICE_CONTEXT_LIMIT, VOICE_TRANSCRIPT_METADATA_KEY
    live = session.get("client_surface") == "voice-live"
    session["voice_live_context"] = voice_context[-VOICE_CONTEXT_LIMIT:] if live and isinstance(voice_context, str) else ""
    if not live:
        return display_metadata
    return {**(display_metadata or {}), VOICE_TRANSCRIPT_METADATA_KEY: session["voice_live_context"].strip()}


def _hud_surface_note(session: dict, voice_context: Any = ...) -> str:
    """The per-surface note for this turn ("" for the plain app window): HUD -> the read-the-window-below
    prior; voice-live -> the spoken-delegation contract with the recent transcript. A running turn passes
    the transcript bound to ITS envelope (None: no live-voice delegation, whatever the session saw last);
    without it (``...``) the session's last submit is read."""
    from gateway.session_surface import agent_surface_note
    surface, agent = session.get("client_surface"), session.get("agent")
    if voice_context is ...:
        voice_context = session.get("voice_live_context") if surface == "voice-live" else None
    surface = "voice-live" if voice_context is not None else ("" if surface == "voice-live" else surface)
    return agent_surface_note({"surface": surface, "voice_context": voice_context}, agent)


def _prepend_note(run_message: Any, note: str) -> Any:
    """Prefix a per-turn note onto the MODEL INPUT, leaving the prompt alone: everything the model must know that the
    user did not type (interrupted reply, reactions, surface) arrives this way, so no scaffolding reaches the
    transcript and no sent message is rewritten — the cached prefix survives."""
    if note and isinstance(run_message, str):
        return f"{note}\n\n{run_message}"
    if note and isinstance(run_message, list):
        return [{"type": "text", "text": note}, *run_message]
    return run_message


def register(server) -> None:
    """Publish this module's helpers + handlers onto ``server``, rebound to its globals."""
    bind_module(globals(), server, skip=("_",))
