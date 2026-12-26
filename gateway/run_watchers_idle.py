"""Background idle compaction: the gateway runs ``compression.idle_compact_after_seconds`` on every route.

The housekeeping tick's cache-edge scan (``gateway/run_watchers.py``) asks :func:`idle_due` about each
cached chat whose prompt-cache edge claimed nothing, and an agent-cache eviction asks it at release. A due
chat runs through that same job (one per session key, the shared semaphore, the manual-compression
pipeline with its lease, fence and claim gate) as :data:`IDLE_ACTION`; :func:`idle_admitted` re-checks the
turn-start idle gates on the stored transcript before anything is summarised. So the summary is ready
when the user comes back instead of running in front of their first message.

A restart empties the cache. Open local GUI routes published at startup get a bounded
second path into the same job, under their owning profile and current idle policy.
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from heapq import nlargest
import logging
import math
import time
from typing import Any

from gateway.config import Platform
from persistence.authority.bindings import IDLE_ATTEMPT_PREFIX, unattempted_user
from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)

IDLE_ACTION = "idle"


def idle_policy_seconds(agent: Any) -> int:
    """The chat's idle policy the gateway stamped on *agent* at its last turn (0 = off)."""
    seconds = getattr(agent, "compression_idle_compact_after_seconds", 0)
    if getattr(agent, "compression_enabled", False) is not True or not isinstance(seconds, int):
        return 0
    return max(0, seconds)


_BUFFERS = ("_pending_messages", "_active_sessions")


def _adapters(runner: Any) -> list:
    groups = (getattr(runner, "adapters", None) or {}, *(getattr(runner, "_profile_adapters", None) or {}).values())
    return [adapter for group in groups for adapter in list(group.values())]


def has_buffered_input(runner: Any, key: str) -> bool:
    """An adapter holds input for *key* that no turn has admitted yet (a pending message, an unflushed
    text batch, an in-flight dispatch) or the runner queued it: summarising now would race that turn."""
    for adapter in _adapters(runner):
        if any(key in (getattr(adapter, name, None) or {}) for name in _BUFFERS):
            return True
        # Text batches are keyed by each adapter's own batch key (a sender or topic suffix, or the
        # bare chat id), not the session key: match the buffered event's session instead.
        batches = list((getattr(adapter, "_pending_text_batches", None) or {}).values())
        if any(getattr(event, "source", None) is not None and runner._session_key_for_source(event.source) == key
               for event in batches):
            return True
    state = (runner.__dict__.get("_sessions") or {}).get(key)
    return bool(state is not None and state.conversation.queued_events)


def any_buffered_input(runner: Any, *, admitted: frozenset | set = frozenset()) -> bool:
    """:func:`has_buffered_input` for every chat at once: a process stop now would drop that input. The
    base adapter's buffers are read here; an adapter with buffers of its own (Telegram's albums, photo
    bursts and held updates) answers ``holds_unadmitted_input()`` for them. Session-keyed input of an
    ``admitted`` key (its turn already runs) is the caller's to judge by that turn, so it is skipped."""
    held = ("_pending_text_batches", "_pending_text_batch_tasks", "_text_debounce")
    for adapter in _adapters(runner):
        own = getattr(adapter, "holds_unadmitted_input", None)
        keyed = any(key not in admitted for name in _BUFFERS for key in (getattr(adapter, name, None) or ()))
        if keyed or any(getattr(adapter, name, None) for name in held) or (own is not None and own()):
            return True
    return any(state.conversation.queued_events for key, state in list((runner.__dict__.get("_sessions") or {}).items())
               if key not in admitted)


def idle_due(runner: Any, key: str, agent: Any, now: float) -> bool:
    """*agent* (cached for *key*, no turn running) has been idle for its chat's policy and this idle
    stretch was not handled yet. Claiming latches the stretch on the agent's last activity, so a chat
    the gates refused, or whose summary failed, is not tried again until it has new activity."""
    idle_after = idle_policy_seconds(agent)
    last = getattr(agent, "_last_activity_ts", None)
    if idle_after <= 0 or not isinstance(last, (int, float)) or now - last < idle_after:
        return False
    stretches = runner.__dict__.setdefault("_idle_compaction_stretches", {})
    if stretches.get(key) == last or has_buffered_input(runner, key):
        return False
    stretches[key] = last
    return True


def forget_stretches(runner: Any, live_keys: set) -> None:
    """Drop the latch of every chat no longer cached (its next agent starts a new stretch)."""
    stretches = runner.__dict__.get("_idle_compaction_stretches") or {}
    for key in [k for k in stretches if k not in live_keys]:
        stretches.pop(key, None)


def idle_admitted(agent: Any, history: list) -> bool:
    """The turn-start idle gates (``idle_compaction_admission``) on the stored transcript: above the
    post-compaction floor, grown since the last compaction, no failure cooldown. The gap is measured
    from the transcript, so a row another process wrote since the claim counts as activity."""
    from agent.compaction.turn_context_compaction import (
        _codex_native_auto_compaction, idle_compaction_admission, idle_reference_timestamp,
    )

    # A Codex app-server thread compacts itself unless ``codex_app_server_auto: hermes``; the gateway's
    # compaction path would force it, as ``/compress`` does.
    if _codex_native_auto_compaction(agent):
        return False
    reference = idle_reference_timestamp(history, None) or getattr(agent, "_last_activity_ts", None) or time.time()
    gap = time.time() - reference
    system_prompt = getattr(agent, "_cached_system_prompt", None) or ""
    return idle_compaction_admission(agent, history, system_prompt, gap) is not None


# Only initially published open GUI routes. These limits apply per serving authority;
# the existing runner semaphore and one cold job at a time still bound aggregate load.
_SAMPLE = 32
_ATTEMPTS = 3
_WINDOW = 24 * 3600


def _policy(authority, source, config) -> int:
    if (config.get('compression') or {}).get('enabled', True) is not True:
        return 0
    seconds = authority.runner._idle_compact_after_for_source(source, config)
    return seconds if 0 < seconds <= _WINDOW else 0


@dataclass(frozen=True)
class _Candidate:
    owner_id: str
    target_id: str
    route: str
    last_active: float
    seconds: int


def _open_for_recovery(row) -> bool:
    return row is not None and row.ended_at is None and not row.archived and not row.hidden


def recovery_sample(authority, prepared, pending, closes):
    """Rank the eligible subset of the existing restore batch off-loop. No transcript scan."""
    from gateway.session_policy import profile_config

    def eligible():
        now, config = time.time(), None
        for sid, ((_, source, route, entry, policy), _) in prepared.items():
            if pending[sid] or sid in closes or policy.source != 'gui' or policy.safe_mode or policy.ignore_user_config:
                continue
            if config is None:
                config = profile_config(authority)
            try:
                seconds = _policy(authority, source, config)
                if seconds:
                    sessions = authority.persistence.sessions
                    last = sessions.last_active(entry.session_id)
                    if last and 0 <= now - last <= _WINDOW and _open_for_recovery(sessions.list_row(entry.session_id)):
                        yield _Candidate(sid, entry.session_id, route, last, seconds)
            except AuthorityRefusal:
                continue  # Concurrent deletion during the startup snapshot.

    try:
        return nlargest(_SAMPLE, eligible(), key=lambda item: item.last_active)
    except Exception:  # health: allow BLE001 -- optional maintenance must not block owner recovery
        logger.debug('Skipping idle recovery for unavailable profile policy', exc_info=True)
        return ()


@dataclass
class IdleRecovery:
    """Owned by a SessionAuthority, so retirement/hot replacement cannot leak a queue."""
    queue: deque[RecoveredIdle] = field(default_factory=deque)
    initialized: bool = False
    attempts: int = 0
    last_poll: float = 0
    active_route: str | None = None

    def publish(self, owner, published, sample):
        self.initialized = True
        for item in sample:
            if item.owner_id in published:
                live = owner.sessions[item.owner_id]
                if live.route == item.route:
                    self.queue.append(RecoveredIdle(owner, live.source, item, item.last_active + item.seconds))

    def next_ready(self, now, occupied):
        for _ in range(len(self.queue)):
            item = self.queue.popleft()
            if item.ready_at > now:
                self.queue.append(item)
            elif item.route not in occupied and item.available():
                self.last_poll = time.monotonic()
                self.active_route = item.route
                return item
        return None


def idle_recovery_for(authority) -> IdleRecovery:
    recovery = getattr(authority, 'idle_recovery', None)
    if not isinstance(recovery, IdleRecovery):
        recovery = IdleRecovery()
        authority.idle_recovery = recovery
    return recovery


def add_recovered(runner, jobs, due, slots, capacity) -> None:
    """Warm work takes precedence. Rotate serving profiles even when one has a full queue."""
    from gateway.session_authorities import serving_authorities

    occupied = set(jobs).union(key for key, _, _ in due)
    if slots.locked() or len(occupied) >= capacity:
        return
    queues = [queue for a in serving_authorities(runner)
              if isinstance(queue := getattr(a, 'idle_recovery', None), IdleRecovery)]
    if any(q.active_route in jobs for q in queues):
        return
    now = time.time()
    for queue in sorted(queues, key=lambda q: q.last_poll):
        if queue.attempts >= _ATTEMPTS:
            queue.queue.clear()
            continue
        item = queue.next_ready(now, occupied)
        if item is not None:
            due.append((item.route, item, IDLE_ACTION))
            return


def _user_at(history):
    from agent.context_compressor import is_user_originated_turn
    from agent.compaction.turn_context_compaction import idle_reference_timestamp

    user = idle_reference_timestamp([m for m in history if is_user_originated_turn(m)], None)
    return user if user and math.isfinite(user) else None


def _worth_building(history, config) -> bool:
    """Cheap transcript-only lower bar, not a substitute for the actual model's admission."""
    from agent.model_metadata import estimate_messages_tokens_rough

    cfg = config.get('compression') or {}
    # Never probe a provider to resolve an unknown window. Use a small window for the
    # coarse rejection, lowered further when the user configured a smaller token cap.
    model = config.get('model')
    window = model.get('context_length') if isinstance(model, dict) else None
    if isinstance(window, int) and window > 0:
        estimate = window * float(cfg.get('threshold', 0.50))
    else:
        estimate = 4096
    cap = min(estimate, int(cfg.get('threshold_tokens') or estimate))
    floor = cap * max(0.1, min(0.8, float(cfg.get('target_ratio', 0.2))))
    return estimate_messages_tokens_rough(history) > floor


@dataclass
class RecoveredIdle:
    authority: Any
    source: Any
    item: _Candidate
    ready_at: float
    dispatched: bool = False
    deferred: bool = False

    @property
    def session_id(self):
        return self.item.target_id

    @property
    def route(self):
        return self.item.route

    def available(self) -> bool:
        owner, key = self.authority, self.route
        runner = owner.runner
        live = owner.sessions.get(self.item.owner_id)
        adapter = runner._adapter_for_source(self.source)
        return (not owner.retiring and not owner.retired and not runner._draining
                and getattr(adapter, 'authority', None) is owner
                and live is not None and live.source is self.source and live.route == key
                and self.item.owner_id not in owner.pending_closes and not live.task
                and key not in runner._agent_cache and not runner._is_session_running(key)
                and not has_buffered_input(runner, key))

    def _ready(self, history, agent=None) -> bool:
        from agent.compaction.turn_context_compaction import idle_reference_timestamp
        from gateway.session_policy import policy_for_source, profile_config

        owner, item = self.authority, self.item
        store = owner.persistence
        try:
            policy = policy_for_source(owner.runner, self.source)
            if policy is None or policy.source != 'gui' or policy.ignore_user_config or policy.safe_mode:
                return False
            config = profile_config(owner)
            seconds = _policy(owner, self.source, config)
            if not seconds or not self._unchanged():
                return False
            self.ready_at = item.last_active + seconds
            if time.time() < self.ready_at:
                self.deferred = True
                return False
            if agent is not None:
                agent.compression_idle_compact_after_seconds = seconds
                return idle_admitted(agent, history)
            user = _user_at(history)
            summary = idle_reference_timestamp([m for m in history if m.get('_compressed_summary')], None)
            return bool(user and (not summary or user > summary)
                        and unattempted_user(store.state_meta.get(IDLE_ATTEMPT_PREFIX + self.session_id), user)
                        and _worth_building(history, config))
        except AuthorityRefusal:
            return False

    def _unchanged(self) -> bool:
        store, sid = self.authority.persistence, self.item.owner_id
        entry = self.authority.runner.session_store.lookup_by_session_key(self.route)
        row = store.sessions.list_row(self.session_id)
        return (entry is not None and entry.session_id == self.session_id and entry.origin is self.source
                and _open_for_recovery(row)
                and store.bindings.receipt(sid).current_target == self.session_id
                and not store.runtime.viewer_close(sid) and not store.admissions.ledger_busy(sid, self.session_id)
                and store.sessions.last_active(self.session_id) == self.item.last_active)

    def admit_dispatch(self, history, agent) -> bool:
        # Re-read after waiting for the executor. The policy or owner can change
        # between building the temporary agent and actually running the job.
        return self.available() and self._ready(history, agent) and self.available()

    async def admits(self, history) -> bool:
        if not self.available():
            return False
        ready = await asyncio.to_thread(self._ready, history)
        return ready and self.available()

    def requeue_if_deferred(self) -> None:
        """Only the gateway loop mutates the queue, whichever check saw a longer delay."""
        if self.deferred:
            self.deferred = False
            if self.available():
                self.authority.idle_recovery.queue.append(self)


def claim_idle_dispatch(runner, source, entry, target, history, recovered) -> bool:
    """Executor-side, immediately before compress_now. Only a real attempt spends a slot.

    An unsuccessful summary leaves no row to distinguish it from a never-attempted turn.
    Persist only the last human timestamp, under the physical target's deletion fence.
    """
    if entry.session_id != target or (recovered and entry.origin is not source):
        return False
    if source.platform != Platform.LOCAL:
        return recovered is None
    adapter = runner._adapter_for_source(source)
    owner = getattr(adapter, 'authority', None)
    policy = getattr(adapter, 'policies', {}).get(source.chat_id)
    if owner is None or getattr(policy, 'source', None) != 'gui':
        return recovered is None
    # The executor may have been queued behind other work since the loop's last check.
    if recovered and (owner is not recovered.authority or target != recovered.session_id or not recovered.available()):
        return False
    user = _user_at(history)
    if not user:
        return recovered is None
    try:
        last = recovered.item.last_active if recovered else owner.persistence.sessions.last_active(target)
        if owner.retiring or owner.retired or not owner.persistence.bindings.claim_idle(
                epoch=owner.epoch, session_id=source.chat_id, target_id=target, last_active=last, user_at=user,
                require_visible=recovered is not None):
            return False
    except AuthorityRefusal:
        return False
    if recovered:
        recovered.dispatched = True
        owner.idle_recovery.attempts += 1
    return True
