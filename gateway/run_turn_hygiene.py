"""Gateway turn hygiene phases; inherited by GatewayTurnMixin."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING
import asyncio
import dataclasses
import inspect
import json
import os
import queue
import threading
import time
from types import SimpleNamespace
from agent.codex_headers import is_official_codex_base_url
from agent.codex_responses_adapter import native_responses_replay_items
from agent.compaction.modes.native import apply_live_compaction_settings
from agent.compaction.modes.prepared import hand_over, release_for_agent
from agent.compaction.persistence.locks import deferred_session, is_in_place_fenced
from agent.compaction.ui.display import breakdown_replay_route
from agent.i18n import t
from agent.redact_phone_policy import redact_for_chat_egress
from agent.session_activity import format_iteration_progress
from bisect import bisect_left
from contextlib import nullcontext, suppress
from contextvars import copy_context
from functools import partial
from gateway.config import Platform
from gateway.run_compression_hold import (
    DetachedHygiene, compression_active_for_decision, confirmed_holder, detached_marker,
    hold_for_inflight_compression, note_turn_hold_observed, read_lock_bounded, register_detached_hygiene,
)
from gateway.media_repair import repair_explicit_computer_use_media_paths
from gateway.platforms.base import BasePlatformAdapter
from gateway.platforms.event import MessageEvent
from gateway.session import (
    AsyncSessionStore, SessionSource, _session_key_namespace, build_channel_continuity_note,
    build_session_context,
)
from gateway.session_transcript import TranscriptReadError
from gateway.turn_context import TurnContext
from gateway.turn_lease import DEFAULT_LEASE_WAIT, TurnLeaseTimeoutError
from hermes_constants import get_hermes_home_override
from hermes_cli.route_identity import normalize_route_base_url
from pathlib import Path
from session_rules.checkpoints import has_compaction_checkpoint
from typing import Any, Callable, Dict, List, Optional, Tuple
from utils import base_url_hostname

if TYPE_CHECKING:  # string annotations only; never imported at runtime (cycle)
    from gateway.run import GatewayRunner
    from gateway.run_turn_runner import TurnRunner

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.run")
# Hygiene warns when a turn would still carry this share of the route plan's window after compressing.
_HYGIENE_WARN_RATIO = 0.95


def _attempt_committed(future, agent, session_id) -> bool:
    """Whether a finished detached attempt changed the session: compacted in place or rotated to a child."""
    if future.cancelled() or future.exception() is not None:
        return False
    return (bool(getattr(agent, "_last_compaction_in_place", False))
            or getattr(agent, "session_id", session_id) != session_id)


def _local_viewer_status(runner, source, kind: str, text: str) -> None:
    """Publish a status of the detached compressor to a local (Desktop/TUI) session's viewers, as a live turn's
    own compaction does. The compressor has no turn, so a compaction of minutes was invisible (#177891).
    Only the compaction's start, heartbeat and end: a warning quotes the summary service's error.
    Called from the compressor's worker thread; never fails it."""
    from agent.compaction.conversation_compression import compaction_status_kind
    kind = compaction_status_kind(kind, text)
    if source.platform != Platform.LOCAL or kind not in ("compacting", "compacted"):
        return
    try:
        from gateway.session_authorities import active_authority
        authority = active_authority(runner)
        live = authority.sessions.get(source.chat_id) if authority is not None else None
        if live is not None:
            live.event_stream.publish(source.chat_id, {"kind": kind, "text": str(text)}, event_type="status.update")
    except Exception:
        logger.debug("hygiene status to local viewer failed", exc_info=True)


def _route(hs) -> tuple[str | None, str | None, str | None]:
    return hs.model, hs.provider, hs.base_url


def _fits_snapshot(hs, plan, history, event, reserve: int = 0) -> bool:
    """Provisional only: no row clipping, explicit policy, media or pressure near overflow."""
    from agent.model_metadata import estimate_messages_tokens_rough
    cfg = hs.data.get("compression", {}) if isinstance(hs.data, dict) else None
    if (not isinstance(cfg, dict) or "hygiene_max_turn_hold_seconds" in cfg
            or not hs.compression_enabled or len(history) > hs.hard_msg_limit
            or getattr(event, "media_urls", None) or not isinstance(event.text, str)):
        return False
    fresh = estimate_messages_tokens_rough(history)
    return 0 < max(fresh, plan.approx_tokens) + len(event.text.encode()) + reserve < plan.warn_token_threshold


def compaction_agent_scope(source: Optional[SessionSource], session_key: str) -> dict[str, Any]:
    """Constructor kwargs that tell a temporary compaction agent's memory provider the truth: the
    conversation's own platform and identity (so a checkpoint lands in that user's/chat's scope) and
    ``agent_context="flush"`` (a host helper running no turns, never a new primary session)."""
    from gateway.run import _platform_config_key
    scope: dict[str, Any] = {"gateway_session_key": session_key, "memory_agent_context": "flush"}
    if source is not None:
        if source.platform:
            scope["platform"] = _platform_config_key(source.platform)
        for name in ("user_id", "user_id_alt", "user_name", "chat_id", "chat_name", "chat_type", "thread_id"):
            scope[name] = getattr(source, name, None)
    return scope


# Setup/prefix rows rather than conversation: the agent rebuilds its own system prompt, and a
# transcript meta row is logging-only — neither reaches the model, but both are the head a
# fail-closed payload keeps.
_HYGIENE_SETUP_ROLES = ("system", "session_meta")


def _handoff_rows(history: list[Any], end: int, marked: list[int]) -> set[int]:
    """Indices of the newest *marked* row before *end*, with what it needs to stand alone: a row in a
    tool round keeps the whole round, an assistant row keeps the user row before it (#121880)."""
    position = bisect_left(marked, end)
    if not position:
        return set()
    index = marked[position - 1]
    while index > 0 and history[index].get("role") == "tool":
        index -= 1
    keep = {index}
    if history[index].get("role") == "assistant":
        keep.update([i for i in range(index) if history[i].get("role") == "user"][-1:])
        for i in range(index + 1, len(history)):
            if history[i].get("role") != "tool":
                break
            keep.add(i)
    return keep


def _bound_with_handoff(history: list[Any], head_end: int, room: int) -> list[Any] | None:
    """*history* cut to *room* rows after its setup head, keeping the compaction summary and provider
    checkpoint the cut would drop, the newest user row, and the newest rows. None when none of them fits.

    The kept rows open on a user row, so the tail may resume at any whole tool round: a chat that is one
    long tool loop keeps its recent work instead of losing it to the search for a later user row.
    """
    from session_rules.checkpoints import has_compaction_checkpoint
    from session_rules.turns import _is_context_summary_message

    summaries = [i for i, row in enumerate(history) if _is_context_summary_message(row)]
    checkpoints = [i for i, row in enumerate(history) if has_compaction_checkpoint(row.get("codex_reasoning_items"))]
    newest_user = max((i for i, row in enumerate(history) if row.get("role") == "user"), default=None)
    for wanted in ((summaries, checkpoints), (summaries,), (checkpoints,)):
        if not any(wanted):
            continue
        for start in range(max(head_end, len(history) - room), len(history)):
            if history[start].get("role") == "tool":
                continue
            keep = set().union(*(_handoff_rows(history, start, marked) for marked in wanted))
            if not keep:
                if history[start].get("role") == "user":
                    break  # the plain cut starts here and drops no handoff
                continue
            if newest_user is not None and newest_user < start:
                keep.add(newest_user)
            keep = {i for i in keep if head_end <= i < start}
            if len(keep) > room * 3 // 4:
                break  # too large to leave room for recent work: try a smaller handoff
            if len(keep) + len(history) - start <= room and history[min(keep, default=start)].get("role") == "user":
                return history[:head_end] + [history[i] for i in sorted(keep)] + history[start:]
    return None


def bound_model_input_without_hygiene(history: list[Any], limit: int) -> list[Any]:
    """Fail-closed in-context bound for a turn where hygiene has not landed (#111988).

    Keeps leading setup rows, the compaction summary/checkpoint the cut would drop (see
    ``_bound_with_handoff``) and the newest tail, total <= ``limit``. Without a summary the tail starts at
    a ``user`` turn (setup rows only when no user turn fits). Deterministic and payload-only; returns
    ``history`` unchanged when nothing needs dropping.
    """
    if len(history) <= limit:
        return history
    head_end = 0
    while (head_end < len(history) and isinstance(history[head_end], dict)
           and history[head_end].get("role") in _HYGIENE_SETUP_ROLES):
        head_end += 1
    head_end = min(head_end, limit - 1)
    if (bounded := _bound_with_handoff(history, head_end, limit - head_end)) is not None:
        return bounded
    tail_start = len(history) - (limit - head_end)
    # Start the kept tail at a user turn: never open on a tool result or assistant(tool_calls) (#121880).
    while (tail_start < len(history) and isinstance(history[tail_start], dict)
           and history[tail_start].get("role") != "user"):
        tail_start += 1
    return history[:head_end] + history[tail_start:]


class GatewayTurnHygieneMixin:
    async_session_store: AsyncSessionStore

    @dataclasses.dataclass
    class _HygieneAttempt:
        """One detached hygiene compression attempt. ``cleanup_deferred`` is shared mutable state: wait
        handlers set it on raise paths; the owning ``finally`` reads it to decide on cleanup now."""
        agent: Any
        meta: Any
        commit_fence: Any = None
        future: Any = None
        wait_started: float = 0.0
        cleanup_deferred: bool = False
        history: Any = None
        early_key: Optional[str] = None
        detached_holder: Optional[str] = None

    @dataclasses.dataclass
    class _HygieneSettings:
        """Resolved session-hygiene configuration for one inbound turn."""
        model: str
        threshold_pct: float
        compression_enabled: bool
        hard_msg_limit: int
        timeout_seconds: float
        total_ceiling_seconds: float
        max_turn_hold_seconds: float
        failure_cooldown_seconds: float
        config_context_length: Optional[int]
        provider: Optional[str]
        base_url: Optional[str]
        api_key: Optional[str]
        data: Any
        api_mode: Optional[str] = None

    @dataclasses.dataclass
    class _HygienePlan:
        """Hygiene pre-check outcome for one turn."""

        needs_compress: bool
        approx_tokens: int
        msg_count: int
        warn_token_threshold: int

    @staticmethod
    def _hmwa_hygiene_read_config(hs, data):
        """Apply model / compression knobs from the gateway config onto ``hs`` (invalid values keep the defaults)."""
        # Resolve model name (same logic as run_sync)
        from hermes_cli.model_switch_providers import expand_default_alias
        _model_cfg = expand_default_alias(data).get("model", {})
        if isinstance(_model_cfg, str):
            hs.model = _model_cfg
        elif isinstance(_model_cfg, dict):
            hs.model = _model_cfg.get("default") or _model_cfg.get("model") or hs.model
            _raw_ctx = _model_cfg.get("context_length")
            if _raw_ctx is not None:
                with suppress(TypeError, ValueError):
                    hs.config_context_length = int(_raw_ctx)
            hs.provider = _model_cfg.get("provider") or None
            hs.base_url = _model_cfg.get("base_url") or None

        # Hygiene keeps its own higher threshold, independent of the agent's local trigger.
        _comp_cfg = data.get("compression", {})
        if not isinstance(_comp_cfg, dict):
            return
        hs.compression_enabled = str(_comp_cfg.get("enabled", True)).lower() in {"true", "1", "yes"}

        def _knob(key, current, cast, allow_zero=False):
            raw = _comp_cfg.get(key)
            if raw is None:
                return current
            try:
                parsed = cast(raw)
            except (TypeError, ValueError):
                return current
            return parsed if (parsed >= 0 if allow_zero else parsed > 0) else current

        hs.hard_msg_limit = _knob("hygiene_hard_message_limit", hs.hard_msg_limit, int)
        hs.timeout_seconds = _knob("hygiene_timeout_seconds", hs.timeout_seconds, float)
        hs.total_ceiling_seconds = _knob("hygiene_total_ceiling_seconds", hs.total_ceiling_seconds, float)
        # The ceiling can never be tighter than one idle window, or the extension loop would be dead code.
        hs.total_ceiling_seconds = max(hs.total_ceiling_seconds, hs.timeout_seconds)
        hs.max_turn_hold_seconds = _knob("hygiene_max_turn_hold_seconds", hs.max_turn_hold_seconds, float)
        hs.failure_cooldown_seconds = _knob(
            "hygiene_failure_cooldown_seconds", hs.failure_cooldown_seconds, float, allow_zero=True,
        )

    def _hygiene_default_settings(self):
        return self._HygieneSettings(
            model="anthropic/claude-sonnet-4.6", threshold_pct=0.85, compression_enabled=True,
            hard_msg_limit=5000, timeout_seconds=30.0, total_ceiling_seconds=600.0,
            max_turn_hold_seconds=10.0, failure_cooldown_seconds=300.0, config_context_length=None,
            provider=None, base_url=None, api_key=None, data={},
        )

    def _hygiene_turn_hold_budget(self) -> float:
        """``compression.hygiene_max_turn_hold_seconds`` alone: the knob read without the model and
        credential resolution the full hygiene settings pay for."""
        from gateway.run import _load_gateway_config
        hs = self._hygiene_default_settings()
        data = _load_gateway_config()
        if isinstance(data, dict):
            self._hmwa_hygiene_read_config(hs, data)
        return hs.max_turn_hold_seconds

    async def _hmwa_hygiene_settings(self, source, session_key):
        """Resolve model/provider/context-length + hygiene knobs (fail-soft: errors keep defaults).

        The 0.85 threshold is deliberately HIGHER than the agent's compressor (0.50): a safety net
        for sessions that grew between turns. ``max_turn_hold_seconds`` bounds the TURN wait
        (compressor keeps running detached, commit fenced); kept below transport idle-timeouts."""
        from gateway.run import _load_gateway_config
        hs = self._hygiene_default_settings()
        try:
            hs.data = _load_gateway_config()
            if hs.data:
                self._hmwa_hygiene_read_config(hs, hs.data)
            configured_model, configured_provider, configured_base_url = hs.model, hs.provider, hs.base_url

            with suppress(Exception):
                # Off the event loop: the auth-store lock and config/pool reads would stall every session.
                hs.model, _hyg_runtime = await asyncio.to_thread(
                    self._resolve_session_agent_runtime, source=source, session_key=session_key,
                    user_config=hs.data if isinstance(hs.data, dict) else None,
                )
                hs.provider = _hyg_runtime.get("provider") or hs.provider
                hs.base_url = _hyg_runtime.get("base_url") or hs.base_url
                hs.api_key = _hyg_runtime.get("api_key") or hs.api_key
                hs.api_mode = _hyg_runtime.get("api_mode")
                if not hs.api_mode and hs.provider == "openai-codex" and is_official_codex_base_url(hs.base_url or ""):
                    hs.api_mode = "codex_responses"

            if hs.config_context_length is not None:
                try:
                    from hermes_cli.route_identity import should_clear_context_pin_async

                    if await should_clear_context_pin_async(
                        configured_model, hs.model, configured_base_url, hs.base_url,
                        configured_provider, hs.provider,
                    ):
                        hs.config_context_length = None
                except Exception:
                    hs.config_context_length = None

            # custom_providers per-model context_length fallback (as in run_agent.py); needs base_url.
            if hs.config_context_length is None and hs.base_url:
                with suppress(TypeError, ValueError):
                    try:
                        from hermes_cli.config import (
                            get_compatible_custom_providers as _gw_gcp,
                            get_custom_provider_context_length as _gw_gccl,
                        )
                        _hyg_custom_providers = _gw_gcp(hs.data)
                    except Exception:
                        _hyg_custom_providers = hs.data.get("custom_providers")
                        if not isinstance(_hyg_custom_providers, list):
                            _hyg_custom_providers = []
                    _hyg_custom_ctx = _gw_gccl(
                        model=hs.model, base_url=hs.base_url, custom_providers=_hyg_custom_providers,
                    )
                    if _hyg_custom_ctx:
                        hs.config_context_length = int(_hyg_custom_ctx)
        except Exception:
            pass
        return hs

    def _hygiene_replay_probe(self, hs, session_key):
        """Apply this turn's config to a detached route, retaining only matching live verdicts."""
        from gateway.run import _cached_agent_for_hygiene

        probe = SimpleNamespace(
            api_mode=getattr(hs, "api_mode", None), provider=hs.provider, model=hs.model, base_url=hs.base_url,
            runtime_capabilities=None, capabilities={}, _native_compaction_rejected=False,
        )
        if not probe.api_mode and not probe.provider and is_official_codex_base_url(probe.base_url or ""):
            probe.provider, probe.api_mode = "openai-codex", "codex_responses"
        raw_data = getattr(hs, "data", None)
        compression = raw_data.get("compression") if isinstance(raw_data, dict) else None
        apply_live_compaction_settings(probe, compression if isinstance(compression, dict) else {})
        live = _cached_agent_for_hygiene(self, session_key) if session_key is not None else None
        if (live is not None
                and all(getattr(live, key, None) == getattr(probe, key) for key in ("api_mode", "provider", "model"))
                and normalize_route_base_url(getattr(live, "base_url", None)) == normalize_route_base_url(hs.base_url)):
            for key in ("_native_compaction_rejected", "_codex_reasoning_replay_enabled",
                        "runtime_capabilities", "capabilities", "request_overrides", "service_tier",
                        "_fast_until", "_fast_mode_unavailable_models"):
                value = getattr(live, key, None)
                if value is not None:
                    setattr(probe, key, value)
        return probe

    def _hygiene_estimate_messages(self, hs, history, session_key):
        """A stored checkpoint only shortens the prompt if it survives wire conversion."""
        if not any(isinstance(m, dict) and has_compaction_checkpoint(m.get("codex_reasoning_items")) for m in history):
            return history
        replay = breakdown_replay_route(self._hygiene_replay_probe(hs, session_key))
        items = native_responses_replay_items(replay, history)
        return items if items is not None and has_compaction_checkpoint(items) else history

    def _hygiene_local_tokens(self, hs, history, session_id, session_key=None) -> tuple[int, str]:
        """``(tokens, source)`` without a provider reading at hand: the anchor persisted on the session row
        (real count + delta of what was appended since, survives gateway restarts), else the rough estimate
        (runs 30-50% high, which only fires hygiene early — safe). Do NOT compensate with a threshold multiplier."""
        from agent.compaction.context_accounting import image_cost_context, learned_image_token_cost, persisted_anchor_tokens
        from agent.model_metadata import estimate_messages_tokens_rough
        store = getattr(self, "persistence", None)
        # Images in any local delta/estimate are priced at the cost learned from this model's usage.
        with image_cost_context(learned_image_token_cost(hs.model, hs.base_url)):
            anchored = persisted_anchor_tokens(store, session_id, history, persistence=store)
            if anchored is not None:
                return anchored, "anchored"
            messages = self._hygiene_estimate_messages(hs, history, session_key)
            return estimate_messages_tokens_rough(messages), "estimated"

    async def _hmwa_hygiene_plan(self, hs, history, session_entry, session_key):
        """Decide whether hygiene compression fires this turn (token/message thresholds, DB-backed
        failure cooldown, in-flight compression)."""
        from agent.compaction.route_plan import hypothetical_route_plan
        from agent.model_metadata import get_model_context_length_async
        _hyg_context_length = await get_model_context_length_async(
            hs.model, base_url=hs.base_url or "", api_key=hs.api_key or "",
            config_context_length=hs.config_context_length, provider=hs.provider or "",
        )
        # No agent exists yet: the pre-agent plan for this route at hygiene's own (higher) ratio, so the
        # trigger is decided by the same resolver as the agent's and is never above the window.
        _hyg_plan = hypothetical_route_plan(context_window=_hyg_context_length, threshold_percent=hs.threshold_pct)
        _compress_token_threshold = _hyg_plan.threshold_tokens
        _warn_token_threshold = int(_hyg_plan.context_window * _HYGIENE_WARN_RATIO)
        _msg_count = len(history)

        # Real usage decides: the API-reported prompt count, else a local figure for the whole history.
        if session_entry.last_prompt_tokens > 0:
            _approx_tokens, _token_source = session_entry.last_prompt_tokens, "actual"
        else:  # a store read, then hashing or counting every message: off the loop
            _approx_tokens, _token_source = await asyncio.to_thread(
                self._hygiene_local_tokens, hs, history, session_entry.session_id, session_key)

        # Hard safety valve: force compression at an extreme message count regardless of tokens,
        # breaking the disconnect → no token data → no compression spiral. 5000 clears 1M+ sessions.
        _needs_compress = _approx_tokens >= _compress_token_threshold or _msg_count >= hs.hard_msg_limit

        if _needs_compress:
            # DB-backed cooldown (shared with context_compressor.py): survives gateway restarts, so a
            # failing compression is not re-triggered on every restart.
            # The in-memory dict was reset on every restart, re-triggering the same failing compression and
            # wedging session storage (#74136).
            _store = getattr(self, "persistence", None)
            if _store is not None:
                _cooldown, _now = None, time.time()
                with suppress(Exception):
                    _cooldown = _store.messages.read_compression_cooldown(session_entry.session_id, _now)
                if _cooldown is not None and _cooldown.until - _now > 0:
                    logger.info(
                        "Session hygiene: skipping compression for %s; "
                        "previous failure cooldown active for %.1fs",
                        session_entry.session_id, _cooldown.until - _now,
                    )
                    _needs_compress = False

        if _needs_compress:
            # Only a clear lock permits another attempt: a prior worker can outlive /stop.
            active = await compression_active_for_decision(self, session_key)
            if active is not False:
                reason = "another compression is already in flight" if active else "compression check timed out"
                logger.info("Session hygiene: skipping compression for %s; %s", session_entry.session_id, reason)
                _needs_compress = False

        if _needs_compress:
            logger.info(
                "Session hygiene: %s messages, ~%s tokens (%s) — auto-compressing "
                "(threshold: %s%% of %s = %s tokens)",
                _msg_count, f"{_approx_tokens:,}", _token_source,
                int(hs.threshold_pct * 100), f"{_hyg_plan.context_window:,}", f"{_compress_token_threshold:,}",
            )
        return self._HygienePlan(_needs_compress, _approx_tokens, _msg_count, _warn_token_threshold)

    async def _hmwa_hygiene_wait_for_summary(self, attempt, hs, session_entry):
        """Progress-aware inline wait for the detached hygiene compressor. Returns the compressed
        transcript; raises ``HygieneTurnHoldExceeded`` (turn-hold budget) or
        ``asyncio.TimeoutError`` (idle/ceiling/fence cancel) for the caller's handlers. Idle timeout
        (fence ticks per streamed token) + hard ceiling (moved back by prompt reading) + turn-hold cap."""
        from agent.compaction.persistence.locks import effective_ceiling
        from gateway.run import HygieneTurnHoldExceeded, hygiene_wait_should_extend
        fence = attempt.commit_fence
        while True:
            if fence.is_cancelled:
                raise TimeoutError
            # Charge the idle budget from the LAST PROGRESS event, else silence can approach 2x timeout.
            _hyg_waited = time.monotonic() - attempt.wait_started
            _ceiling = effective_ceiling(fence, hs.total_ceiling_seconds, attempt.wait_started)
            _slice = min(max(hs.timeout_seconds - fence.seconds_since_progress(), 0.005),
                         max(_ceiling - _hyg_waited, 0.005))
            # Cap the slice at the remaining turn-hold budget so a continuously-streaming worker can't
            # hold the turn until the ceiling. Budget exhausted → immediate timeout → abandonment.
            _turn_hold_remaining = hs.max_turn_hold_seconds - (time.monotonic() - attempt.wait_started)
            _slice = 0.005 if _turn_hold_remaining <= 0 else min(_slice, max(_turn_hold_remaining, 0.005))
            # Short poll so a /stop or /restart cancel is not stuck behind a full idle window.
            _idle_left = max(hs.timeout_seconds - fence.seconds_since_progress(), 0.005)
            _slice = min(_slice, 0.25)
            try:
                _compressed, _ = await asyncio.wait_for(asyncio.shield(attempt.future), timeout=_slice)
                return _compressed
            except TimeoutError:
                if fence.is_cancelled:
                    raise
                _hyg_waited = time.monotonic() - attempt.wait_started
                _ceiling = effective_ceiling(fence, hs.total_ceiling_seconds, attempt.wait_started)
                _idle = fence.seconds_since_progress()
                # Never hold the TURN past the budget even while the summary streams: proceed on the
                # uncompressed transcript so the wire never trips a transport idle-timeout.
                if _hyg_waited >= hs.max_turn_hold_seconds:
                    logger.info(
                        "Session hygiene compression for session %s exceeded the turn-hold "
                        "budget (%.1fs >= %.1fs) — abandoning inline wait, proceeding "
                        "without compression this turn",
                        session_entry.session_id, _hyg_waited, hs.max_turn_hold_seconds,
                    )
                    raise HygieneTurnHoldExceeded(
                        f"turn-hold budget {hs.max_turn_hold_seconds:.1f}s "
                        f"elapsed after {_hyg_waited:.1f}s"
                    )
                key = getattr(attempt, "early_key", None)
                holder = getattr(attempt.agent, "_active_compression_lock_holder", None) if key else None
                if key and holder and fence.commit_watermark_fenced and not attempt.future.done():
                    attempt.early_key = None  # one durable probe; a failed check keeps the normal deadline
                    if await confirmed_holder(self, key, holder, hs.max_turn_hold_seconds - _hyg_waited):
                        if not fence.is_cancelled and not attempt.future.done():
                            attempt.detached_holder = holder
                            raise HygieneTurnHoldExceeded("eligible background compression")
                if hygiene_wait_should_extend(
                    idle=_idle, timeout=hs.timeout_seconds, waited=_hyg_waited,
                    ceiling=_ceiling, fence_cancelled=fence.is_cancelled,
                ):
                    if _slice >= _idle_left - 1e-9:
                        logger.info(
                            "Session hygiene compression for session %s still streaming after "
                            "%.0fs (last progress %.1fs ago) — extending wait (ceiling %.0fs)",
                            session_entry.session_id, _hyg_waited, _idle, _ceiling,
                        )
                    continue
                raise

    async def _hmwa_hygiene_cancel_or_adopt(self, attempt, context):
        """Cancel the worker at the commit fence; on success release its lease and defer agent
        cleanup, returning ``None``. When the worker already crossed into its commit, consume and
        return the compressed transcript instead (a successful compaction is never a timeout; the
        turn may be held past the budget by up to the commit duration — by design). The lock-free
        ``commit_in_flight`` marker keeps the poll from spinning on a hung commit."""
        fence = attempt.commit_fence
        while not fence.commit_in_flight:
            cancelled = fence.try_cancel_before_commit()
            if cancelled is None:
                await asyncio.sleep(0.025)
            elif cancelled:
                fence.release_cancelled_compression_lock()
                self._hmwa_hygiene_defer_cleanup(attempt, context)
                return None
            else:
                break
        _compressed, _ = await attempt.future
        return _compressed

    def _hmwa_hygiene_defer_cleanup(self, attempt, context):
        """Hand the agent's cleanup to the still-running worker future and mark it deferred."""
        self._defer_agent_cleanup_until_future_done(attempt.future, attempt.agent, context=context)
        attempt.cleanup_deferred = True

    @staticmethod
    def _hmwa_hygiene_stamp(agent, desc, provenance_name, debug_label):
        from agent.session_activity import ActivityProvenance
        from gateway.run import _stamp_hygiene_compression_provenance
        _stamp_hygiene_compression_provenance(agent, desc, getattr(ActivityProvenance, provenance_name), debug_label)

    async def _hmwa_hygiene_notify(self, source, meta, message, what):
        """Best-effort user notice on the hygiene thread; failure is logged, never raised."""
        from gateway.bot_peer_notices import automatic_notices_allowed
        try:
            _adapter = self._delivery_adapter_for(source) if automatic_notices_allowed(source) else None
            if _adapter and source.chat_id:
                await _adapter.emit_warning(source.chat_id, message, metadata=meta,
                                            logical_platform=source.platform)
        except Exception as _werr:
            logger.warning("Failed to deliver %s to user: %s", what, _werr)

    async def _hmwa_hygiene_record_failure_cooldown(self, hs, session_key, session_id, reason):
        """Escalate the failure streak (off-loop) and persist the cooldown, when enabled."""
        from gateway.run import _hygiene_cooldown_for_failure, _record_hygiene_cooldown
        if hs.failure_cooldown_seconds < 0:
            return
        _hyg_cooldown = await asyncio.to_thread(
            _hygiene_cooldown_for_failure, self, session_key, hs.failure_cooldown_seconds,
        )
        _record_hygiene_cooldown(self, session_id, _hyg_cooldown, reason)

    async def _hmwa_hygiene_on_turn_hold(self, attempt, hs, session_entry, session_key, source, exc,
                                         reserve: int | None = None):
        """``except HygieneTurnHoldExceeded`` body: keep or cancel the worker's commit admission,
        notify the user, and re-raise; returns the compressed transcript only when the worker
        was already committing.

        Turn-hold expiry is an availability boundary, not a failure: the streak must NOT advance,
        only flat retry spacing is recorded. A watermark-fenced commit (rows appended after
        compression start survive as cloned tail) KEEPS admission: the turn proceeds uncompressed
        now and the summary is adopted at the worker's fenced commit — always cancelling burned
        every attempt for thinking summary models. Without the fence a late commit could clobber
        newer turns, so cancel."""
        from gateway.run import (
            _HYGIENE_TURNHOLD_RETRY_SECONDS, _record_hygiene_cooldown, _reset_hygiene_failure_streak
        )
        fence = attempt.commit_fence
        _hyg_keep_admission = bool(getattr(fence, "commit_watermark_fenced", False)) and not fence.is_cancelled
        if _hyg_keep_admission:
            self._hmwa_hygiene_defer_cleanup(attempt, "session hygiene turn-hold")
            # Charge the attempt only for the time this turn waited while it held the lock (from its
            # acquisition, not from the worker launch), so the next fresh turn waits just the rest.
            _hyg_holder = getattr(attempt.agent, "_active_compression_lock_holder", None)
            _hyg_since = getattr(attempt.agent, "_active_compression_lock_acquired_at", None)
            if isinstance(_hyg_since, (int, float)) and not isinstance(_hyg_since, bool):
                _hyg_since = max(_hyg_since, attempt.wait_started)
            note_turn_hold_observed(self, session_key, _hyg_holder, _hyg_since, time.monotonic())
            # NO retry-after here (it would also block the agent-side preflight compressor); spacing
            # comes from the durable compression lock. The done-callback records the flat retry-after
            # ONLY if the worker ends without committing anything.
            _sid, _skey, _agent = session_entry.session_id, session_key, attempt.agent

            def _hyg_adopt_or_space_retry(_fut, _gw=self, _sid=_sid, _skey=_skey, _agent=_agent):
                if _attempt_committed(_fut, _agent, _sid):
                    logger.info(
                        "Session hygiene compression for session %s finished after the "
                        "turn-hold was released — summary adopted at the watermark-fenced "
                        "commit boundary (#97963)", _sid,
                    )
                    try:
                        _reset_hygiene_failure_streak(_gw, _skey)
                    except Exception as _rs_err:
                        logger.debug("hygiene streak reset after deferred adoption failed: %s", _rs_err)
                else:
                    # Nothing to adopt (summary failed / fence refused / superseded): flat spacing so
                    # sustained traffic doesn't spawn and abandon a compressor every turn.
                    _record_hygiene_cooldown(
                        _gw, _sid, _HYGIENE_TURNHOLD_RETRY_SECONDS,
                        "hygiene compression deferred: turn-hold budget expired and the "
                        "detached attempt did not commit",
                    )

            attempt.future.add_done_callback(_hyg_adopt_or_space_retry)
            if attempt.detached_holder and reserve is not None:
                job = DetachedHygiene(
                    detached_marker(_sid, attempt.detached_holder, attempt.future, fence), _route(hs), reserve,
                )
                deferred_session.set(job.marker)
                register_detached_hygiene(self, session_key, job, attempt.future)
                raise exc
            _log_suffix = (
                " — the watermark-fenced worker keeps its commit admission and the summary "
                "will be adopted when it finishes"
            )
        else:
            _adopted = await self._hmwa_hygiene_cancel_or_adopt(attempt, "session hygiene turn-hold")
            if _adopted is not None:
                return _adopted
            # Short flat retry-after, else every turn re-spawns, holds and cancels a compressor.
            _record_hygiene_cooldown(
                self, session_entry.session_id, _HYGIENE_TURNHOLD_RETRY_SECONDS,
                "hygiene compression deferred: turn-hold budget expired while the "
                "summary was still streaming",
            )
            _log_suffix = ""
        self._hmwa_hygiene_stamp(
            attempt.agent, "session hygiene compression turn-hold",
            "AGENT_COMPRESSION_TURNHOLD", "hygiene compression turn-hold activity stamp failed",
        )
        logger.info(
            "Session hygiene compression for session %s exceeded turn-hold budget (%.1fs); "
            "proceeding without compression this turn%s",
            session_entry.session_id, time.monotonic() - attempt.wait_started, _log_suffix,
        )
        await self._hmwa_hygiene_notify(
            source, attempt.meta, t("gateway.compress.turnhold_deferred"), "compression-turnhold notice",
        )
        raise exc

    async def _hmwa_hygiene_on_timeout(self, attempt, hs, session_entry, session_key, source, exc):
        """``except asyncio.TimeoutError`` body: cancel at the commit fence, record the failure
        cooldown, warn the user, and re-raise; returns the compressed transcript only when the
        worker crossed the commit boundary first."""
        from gateway.run import _hygiene_compression_timeout_message
        fence = attempt.commit_fence
        _hyg_total_exhausted = fence.deadline_exceeded  # armed with the ceiling before the wait began
        if _hyg_total_exhausted:
            # The worker checks this deadline between digest calls; keep its lease until it exits so
            # an unchanged session cannot overlap a retry (the release below is then a no-op).
            fence.retain_compression_lock_until_worker_done()
        # Capture fence state BEFORE try_cancel (which itself sets is_cancelled).
        _hyg_fence_cancelled = fence.is_cancelled
        _adopted = await self._hmwa_hygiene_cancel_or_adopt(attempt, "session hygiene timeout")
        if _adopted is not None:
            return _adopted
        await self._hmwa_hygiene_record_failure_cooldown(
            hs, session_key, session_entry.session_id,
            "session hygiene compression " + (
                "cancelled at commit fence" if _hyg_fence_cancelled
                else "total ceiling exhausted" if _hyg_total_exhausted
                else "timed out with no output from the summary model"
            ),
        )
        self._hmwa_hygiene_stamp(
            attempt.agent,
            "session hygiene compression cancelled at commit fence" if _hyg_fence_cancelled
            else "session hygiene compression timed out",
            "AGENT_COMPRESSION_TIMEOUT", "hygiene compression timeout activity stamp failed",
        )
        if _hyg_fence_cancelled:
            logger.warning(
                "Session hygiene compression for session %s was cancelled at the "
                "commit fence; continuing without compression", session_entry.session_id,
            )
            raise exc
        _hyg_elapsed = time.monotonic() - attempt.wait_started
        if _hyg_total_exhausted:
            logger.warning(
                "Session hygiene compression for session %s reached its total ceiling after "
                "%.1fs (progress observed=%s); continuing without compression",
                session_entry.session_id, _hyg_elapsed, fence.progress_observed,
            )
        else:
            logger.warning(
                "Session hygiene compression for session %s made no progress for %.1fs "
                "(total wait %.1fs, ceiling %.1fs); continuing without compression",
                session_entry.session_id, fence.seconds_since_progress(), _hyg_elapsed, hs.total_ceiling_seconds,
            )
        await self._hmwa_hygiene_notify(
            source, attempt.meta,
            _hygiene_compression_timeout_message(
                total_exhausted=_hyg_total_exhausted, elapsed=_hyg_elapsed,
                idle_timeout=hs.timeout_seconds, progress_observed=fence.progress_observed,
            ),
            "compression-timeout warning",
        )
        raise exc

    def _hmwa_hygiene_on_unwind(self, attempt, hs, session_entry, session_key):
        """``except BaseException`` body (caller re-raises): revoke commit admission BEFORE the host
        unwinds so the detached worker can never commit later, and record a cooldown — otherwise
        the next turn re-arms hygiene and waits up to 600s behind a fence that refuses again."""
        from gateway.run import _hygiene_cooldown_for_failure, _record_hygiene_cooldown
        attempt.commit_fence.revoke_commit_admission()
        if not attempt.cleanup_deferred:
            self._hmwa_hygiene_defer_cleanup(attempt, "session hygiene unwind")
        if hs.failure_cooldown_seconds >= 0:
            try:
                _record_hygiene_cooldown(
                    self, session_entry.session_id,
                    _hygiene_cooldown_for_failure(self, session_key, hs.failure_cooldown_seconds),
                    "session hygiene compression cancelled at commit fence",
                )
            except Exception as _cd_err:
                logger.debug("hygiene unwind cooldown record failed: %s", _cd_err)

    async def _hmwa_hygiene_adopt_transcript(
        self, attempt, _compressed, history, plan, *, session_entry, source, _quick_key, run_generation,
    ):
        """Adopt a finished compression (in-place / adopted continuation / refused); publishes the transcript to
        continue with on ``attempt.history``. Returns ``(rotated, in_place, new_count, new_tokens)``.

        Compaction itself never changes the session id; a NEW id means the agent adopted a live continuation an
        older build or mixed-version worker published, which is persisted and repointed here. In-place compaction already soft-archived the
        old rows and rewrite_transcript() would DELETE them; neither rotation nor in-place signals
        FAILURE and an unconditional rewrite would leave only the summary. Write-before-repoint:
        a repoint-then-failed-rewrite would point the live entry at an empty session."""
        from gateway.run_turn import hygiene_no_commit_reason
        from agent.model_metadata import estimate_messages_tokens_rough
        _hyg_agent = attempt.agent
        # A NEW session_id: _compress_context adopted a continuation an older build already published.
        _hyg_new_sid = _hyg_agent.session_id
        _hyg_rotated = _hyg_new_sid != session_entry.session_id
        _hyg_in_place = bool(getattr(_hyg_agent, "_last_compaction_in_place", False))
        # Anti-growth guard: refuse a compression that did not shrink the transcript (seen 427K→598K).
        _hyg_in_toks = estimate_messages_tokens_rough(history)
        _hyg_out_toks = estimate_messages_tokens_rough(_compressed)
        if _hyg_rotated and _hyg_out_toks > _hyg_in_toks:
            logger.warning(
                "Gateway hygiene compression for session %s would grow transcript (~%s -> ~%s "
                "tokens); keeping the original transcript unchanged",
                session_entry.session_id, f"{_hyg_in_toks:,}", f"{_hyg_out_toks:,}",
            )
            _hyg_rotated = False
            _compressed = history
        # Only persist a child transcript when rotation produced a NEW session id. In-place compaction does NOT
        # need a rewrite: archive_and_compact() has already soft-archived the previous active rows and
        # inserted the compacted messages as the new active set inside _compress_context(). Calling
        # rewrite_transcript() after in-place compaction would invoke replace_messages(active_only=False)
        # which DELETEs ALL rows — including the archived turns that archive_and_compact() deliberately
        # preserved (silent data loss, #61145). The danger this guards against (mirrors the /compress fix
        # #44794/#39704): if _compress_context returns a summary but neither rotates nor completes
        # archive_and_compact(), the session_id is unchanged for a FAILURE reason, and an unconditional
        # rewrite_transcript() would DELETE the original messages and replace them with only the compressed
        # summary (permanent data loss, #21301). Write-before-repoint (mirrors manual /compress): if we
        # repointed session_entry onto the child SID and rewrite_transcript then failed (lock/ENOSPC), the
        # live entry would already reference a brand-new empty session while the turn continues — the
        # conversation silently vanishes. Persist the child transcript first; only then rebind the live
        # entry.
        if _hyg_rotated:
            # Published child is already durable; a rewrite would drop rows cloned at publish.
            if not await self.async_session_store.persist_rotated_compression_child(
                    session_entry.session_id, _hyg_new_sid, _compressed):
                logger.error(
                    "Session hygiene: failed to persist compressed transcript for rotated session "
                    "%s → %s; keeping the live entry on the original session so the "
                    "conversation is not dropped", session_entry.session_id, _hyg_new_sid,
                )
                # Fail closed: treat like no rotation.
                _hyg_rotated = False
                _hyg_in_place = False
            else:
                session_entry.session_id = _hyg_new_sid
                # The held turn lease follows the rotation (alias keys still serialize on this turn).
                self._rebind_turn_lease(_quick_key, run_generation, _hyg_new_sid)
                await self.async_session_store._save()
                await asyncio.to_thread(
                    self._sync_telegram_topic_binding, source, session_entry, reason="hygiene-compression",
                )

        if _hyg_rotated or _hyg_in_place:
            # Persisted (rotation) or persisted by archive_and_compact() (in-place): reset token count.
            session_entry.last_prompt_tokens = 0
            attempt.history = _compressed
            _new_count = len(_compressed)
            _new_tokens = estimate_messages_tokens_rough(_compressed)
        else:
            # No rewrite happened — post-compression counts equal the pre-compression ones.
            _new_count = plan.msg_count
            _new_tokens = plan.approx_tokens
            logger.warning(
                "Gateway hygiene compression for session %s did not rotate or compact in place (%s) — "
                "preserving the original transcript instead of overwriting it with the summary (#21301).",
                session_entry.session_id, hygiene_no_commit_reason(_hyg_agent),
            )

        logger.info(
            "Session hygiene: compressed %s → %s msgs, ~%s → ~%s tokens",
            plan.msg_count, _new_count, f"{plan.approx_tokens:,}", f"{_new_tokens:,}",
        )
        if _new_tokens >= plan.warn_token_threshold:
            logger.warning("Session hygiene: still ~%s tokens after compression", f"{_new_tokens:,}")
        return _hyg_rotated, _hyg_in_place, _new_count, _new_tokens

    async def _hmwa_hygiene_apply_result(
        self, attempt, hs, _compressed, history, plan, *,
        session_entry, session_key, source, _quick_key, run_generation,
    ):
        """Adopt a finished hygiene compression, rebind the session + turn lease, record
        streak/cooldown, and warn the user on abort."""
        from gateway.run import _reset_hygiene_failure_streak, hygiene_compaction_recovered
        _hyg_rotated, _hyg_in_place, _new_count, _new_tokens = await self._hmwa_hygiene_adopt_transcript(
            attempt, _compressed, history, plan, session_entry=session_entry, source=source,
            _quick_key=_quick_key, run_generation=run_generation,
        )
        # Summary failure aborts the compressor (nothing dropped). Warn the user visibly — agent.log
        # is invisible on TG/Discord — so they know the chat is "frozen" and can /compress or /reset.
        from agent.compaction.host_views import agent_engine
        from agent.compaction.ui.display import engine_outcome
        _outcome = engine_outcome(agent_engine(attempt.agent))
        _hyg_aborted = _outcome.aborted
        # A fence-cancelled _compress_context returns the original transcript with
        # _last_compress_aborted False: treat that no-op as an abort so hygiene records a cooldown
        # instead of retrying into the 600s wait. A committed rotate/in-place is never an abort.
        _hyg_fence_cancelled = bool(attempt.commit_fence.is_cancelled and not _hyg_rotated and not _hyg_in_place)
        if _hyg_fence_cancelled:
            _hyg_aborted = True
        # Recovery decision lives in the unit-tested predicate: the "neither rotated nor in place"
        # path reuses pre-compression counts, so a numbers-only check would read a no-op as success.
        if not _hyg_aborted and hygiene_compaction_recovered(
            aborted=_hyg_aborted, rotated=_hyg_rotated, in_place=_hyg_in_place,
            msg_count=plan.msg_count, new_count=_new_count, approx_tokens=plan.approx_tokens,
            new_tokens=_new_tokens,
        ):
            await asyncio.to_thread(_reset_hygiene_failure_streak, self, session_key)
        if _hyg_aborted:
            await self._hmwa_hygiene_record_failure_cooldown(
                hs, session_key, session_entry.session_id,
                "session hygiene compression cancelled at commit fence" if _hyg_fence_cancelled
                else _outcome.failure_text,
            )
            self._hmwa_hygiene_stamp(
                attempt.agent, "session hygiene compression aborted",
                "AGENT_COMPRESSION_COOLDOWN", "hygiene compression abort activity stamp failed",
            )
            if not _hyg_fence_cancelled:
                # Force-redact: provider exception text may contain credentials; this reaches users.
                from agent.redact import redact_sensitive_text
                _err = redact_sensitive_text(_outcome.failure_text or t("gateway.shared.unknown_error"), force=True)
                logger.warning("Session hygiene compression aborted: %s", _err)
                await self._hmwa_hygiene_notify(
                    source, attempt.meta, t("gateway.compress.hygiene_failed"), "compression-failure warning",
                )
        # Configured aux model failed, recovered on the main model: only the user can fix that config.
        elif _outcome.aux_fallback_model:
            _aux_err = redact_for_chat_egress(_outcome.aux_fallback_error or t("gateway.shared.unknown_error"))
            await self._hmwa_hygiene_notify(
                source, attempt.meta,
                t("gateway.compress.aux_failed", model=_outcome.aux_fallback_model, error=_aux_err),
                "aux-model-fallback notice",
            )

    async def _hmwa_hygiene_codex_compaction(self, hs, plan, history, session_entry, session_key, _hyg_runtime):
        """codex app-server runtime: the real context is the server-side thread, not the transcript
        mirror. The detached-agent path would only rewrite the mirror and its finally-eviction
        would destroy the live thread (next turn starts blank), so use the cached agent's
        thread/compact/start and KEEP it cached."""
        from gateway.run import run_codex_hygiene_compaction
        # codex app-server runtime: the model's real context is the app-server's server-side thread, not the
        # transcript mirror. See #73503.
        _hyg_codex_auto = "native"
        _hyg_comp_cfg = hs.data.get("compression") if isinstance(hs.data, dict) else None
        if isinstance(_hyg_comp_cfg, dict):
            _hyg_codex_auto = str(_hyg_comp_cfg.get("codex_app_server_auto", "native") or "native")
        _hyg_codex_outcome = await run_codex_hygiene_compaction(
            self, session_key, session_entry.session_id, auto_mode=_hyg_codex_auto, history=history,
            approx_tokens=plan.approx_tokens, timeout_seconds=hs.total_ceiling_seconds,
            failure_cooldown_seconds=hs.failure_cooldown_seconds,
            hard_limit_reached=plan.msg_count >= hs.hard_msg_limit,
        )
        logger.info(
            "Session hygiene (codex app-server): %s (session=%s, mode=%s, ~%s tokens)",
            _hyg_codex_outcome, session_entry.session_id, _hyg_codex_auto, f"{plan.approx_tokens:,}",
        )

    async def _hmwa_hygiene_build_agent(self, _hyg_model, _hyg_runtime, session_entry, source=None, session_key=""):
        """Build the detached hygiene ``AIAgent`` with the live session's system prompt. Returns
        ``(agent, storage interface handle)``."""
        from gateway.run import _GATEWAY_HYGIENE_PLATFORM, _seed_hygiene_system_prompt
        from agent.prompt_caching import refresh_auto_cache_ttl
        from run_agent import AIAgent
        try:
            _hyg_record = await self.persistence.aio.sessions.get(session_entry.session_id)
            _hyg_session_row = {"system_prompt": _hyg_record.system_prompt} if _hyg_record is not None else None
        except Exception as exc:
            _hyg_session_row = None
            logger.warning(
                "Session hygiene could not restore the system prompt for session %s: %s. "
                "Preserving an empty prompt so the live turn rebuilds it with its "
                "configured providers.", session_entry.session_id, exc, exc_info=True,
            )
        _hyg_session_db = getattr(self, "persistence", None)
        # With compression.checkpoint_required on, load the memory provider so the checkpoint exists
        # before any mutation; otherwise keep the fast path (no provider init).
        from hermes_cli.config import load_config as _load_cfg
        from utils import is_truthy_value as _is_truthy

        _hyg_checkpoint_required = _is_truthy(
            ((_load_cfg() or {}).get("compression") or {}).get("checkpoint_required"), default=False,
        )
        _hyg_agent = AIAgent(
            **_hyg_runtime, model=_hyg_model, max_iterations=4, quiet_mode=True,
            skip_memory=not _hyg_checkpoint_required, enabled_toolsets=["memory"],
            session_id=session_entry.session_id, persistence=_hyg_session_db,
            **compaction_agent_scope(source, session_key),
        )
        _seed_hygiene_system_prompt(_hyg_agent, _hyg_session_row)
        # The stamp only marks this agent as no real surface. Since #104414 Platform is not a
        # restore-identity field, so it no longer forces the next live turn to rebuild; the seed's
        # retain flag is what keeps the reduced-toolset build out of the session row (#122822).
        _hyg_agent.platform = _GATEWAY_HYGIENE_PLATFORM
        refresh_auto_cache_ttl(_hyg_agent)
        return _hyg_agent, _hyg_session_db

    async def _hmwa_hygiene_detached_attempt(
        self, attempt, hs, plan, history, _hyg_msgs, _hyg_model, _hyg_runtime,
        source, session_entry, session_key, _quick_key, run_generation,
    ):
        """Run one detached hygiene compression attempt end to end; publishes the transcript to
        continue with (compressed or original) on ``attempt.history``."""
        from gateway.run import HygieneTurnHoldExceeded
        from agent.compaction.conversation_compression import CompressionCommitFence
        _hyg_agent, _hyg_session_db = await self._hmwa_hygiene_build_agent(
            _hyg_model, _hyg_runtime, session_entry, source, session_key)
        attempt.agent = _hyg_agent
        _hyg_agent.status_callback = partial(_local_viewer_status, self, source)
        try:
            _hyg_engine = getattr(_hyg_agent, "context_compressor", None)
            _bind_hyg_state = getattr(_hyg_engine, "bind_session_state", None)
            if callable(_bind_hyg_state):
                from agent.compaction.conversation_compression import context_engine_persistence, context_engine_session_db

                # A plugin engine rebinds the SessionDB the agent bound it with, which the agent's close() closes.
                _bind_hyg_state(context_engine_session_db(_hyg_agent, _hyg_session_db), session_entry.session_id,
                                **context_engine_persistence(_bind_hyg_state, _hyg_session_db))
            # The cached live agent is evicted below: hand its prepared summary (compression.prepare_ahead)
            # to this compaction instead of paying for a second one and discarding the first.
            from gateway.run import _cached_agent_for_hygiene
            hand_over(_cached_agent_for_hygiene(self, session_key), _hyg_agent)
            # Never finalize on close() — that would end the live gateway session row.
            _hyg_agent._end_session_on_close = False
            _hyg_agent._print_fn = lambda *a, **kw: None

            loop = asyncio.get_running_loop()
            _hyg_commit_fence = CompressionCommitFence(total_ceiling_seconds=hs.total_ceiling_seconds)
            # Default executor (NOT self._get_executor): a hung summary must never occupy an
            # agent-work slot. MUST run in the caller's contextvars (multiplex secret scope).
            reserve = getattr(_hyg_engine, "max_tokens", None) or getattr(_hyg_agent, "max_tokens", None)
            fit_reserve = reserve if type(reserve) is int and reserve > 0 else None
            if fit_reserve is None or plan.approx_tokens + fit_reserve >= plan.warn_token_threshold:
                attempt.early_key = None
            attempt.commit_fence = _hyg_commit_fence
            attempt.future = loop.run_in_executor(
                None,
                # But it MUST run inside the caller's contextvars: under multiplex_profiles the profile
                # secret scope / HERMES_HOME override live in ContextVars, and a bare run_in_executor worker
                # starts with an empty Context — the summary model's get_secret(<PROVIDER>_API_KEY) then
                # fails closed (UnscopedSecretError) and every hygiene compaction silently degrades to a
                # lossy truncation (#100849 bundle).
                copy_context().run,
                # task_id = the live turn's dedup bucket (session row id), never "" (= reset every task).
                lambda: _hyg_agent._compress_context(
                    _hyg_msgs, "", approx_tokens=plan.approx_tokens, commit_fence=_hyg_commit_fence,
                    task_id=session_entry.session_id or "default", trigger="gateway_hygiene",
                ),
            )
            # Register the live worker with shutdown NOW, not only once it is deferred: the default
            # executor is outside self._executor's quiesce, so an untracked in-flight summary would let
            # stop() close/checkpoint state.db under its late write (mirrors run_codex_hygiene_compaction).
            self._track_deferred_agent_worker(attempt.future, _hyg_agent)

            def _hyg_local_end(_fut, _sid=session_entry.session_id):
                # A committed attempt sent its own ``compacted``; one that ended without a commit sends nothing.
                if not _attempt_committed(_fut, _hyg_agent, _sid):
                    _local_viewer_status(self, source, "compacted", "ready")
            attempt.future.add_done_callback(_hyg_local_end)
            attempt.wait_started = time.monotonic()
            try:
                _compressed = await self._hmwa_hygiene_wait_for_summary(attempt, hs, session_entry)
            except HygieneTurnHoldExceeded as exc:
                _compressed = await self._hmwa_hygiene_on_turn_hold(
                    attempt, hs, session_entry, session_key, source, exc, fit_reserve,
                )
            except TimeoutError as exc:
                _compressed = await self._hmwa_hygiene_on_timeout(attempt, hs, session_entry, session_key, source, exc)
            except BaseException:
                self._hmwa_hygiene_on_unwind(attempt, hs, session_entry, session_key)
                raise

            await self._hmwa_hygiene_apply_result(
                attempt, hs, _compressed, history, plan, session_entry=session_entry,
                session_key=session_key, source=source, _quick_key=_quick_key,
                run_generation=run_generation,
            )
        finally:
            # Evict the cached agent so the next turn rebuilds its system prompt.
            self._evict_cached_agent(session_key)
            if not attempt.cleanup_deferred:
                # A prepared summary this compaction took over but never used ends as the evicted agent's would.
                release_for_agent(_hyg_agent)
                await self._cleanup_agent_resources_off_loop(_hyg_agent, context="session hygiene")

    async def _hmwa_run_session_hygiene(
        self, event, source, session_entry, session_key, history, _quick_key, run_generation,
    ):
        """Auto-compress pathologically large transcripts before the agent starts so oversized
        histories don't cause repeated truncation/context failures. Token source: the API's
        prompt_tokens from the last turn, else a char/4 estimate."""
        from gateway.run import HygieneTurnHoldExceeded
        pending = vars(event).pop("_pending_hygiene_holder", None)
        if isinstance(pending, DetachedHygiene):
            marker = pending.marker
            hs = await self._hmwa_hygiene_settings(source, session_key)
            # Only the route the admission fit was computed for has a known output reservation.
            same_route = marker.session_id == session_entry.session_id and pending.route == _route(hs)
            if same_route and history and len(history) >= 4 and session_key == _quick_key:
                plan = await self._hmwa_hygiene_plan(hs, history, session_entry, session_key)
                if _fits_snapshot(hs, plan, history, event, pending.reserve) and marker.active() and (
                        await confirmed_holder(self, session_key, marker.holder, hs.max_turn_hold_seconds)
                ) and marker.active():
                    deferred_session.set(marker)
                    return history
            from gateway.run_turn_setup_guard import PreagentSetupStopped
            from gateway.turn_setup_io import run_store_setup
            if not await hold_for_inflight_compression(self, _quick_key, run_generation):
                raise PreagentSetupStopped
            history = await run_store_setup(self, self.async_session_store.load_transcript, session_entry.session_id)
            lock = await read_lock_bounded(self, session_key, hs.max_turn_hold_seconds)
            if lock is None or lock.active:
                if len(history) > hs.hard_msg_limit:
                    return None  # Compression may still shrink this history: never clip the turn.
                if same_route and lock is not None and lock.holder == marker.holder and marker.active():
                    deferred_session.set(marker)
            # A clear lock leaves no compression to defer to: the normal hygiene below owns the turn.
        if not history or len(history) < 4:
            return history

        hs = await self._hmwa_hygiene_settings(source, session_key)
        # Hygiene can never land with compression disabled; a sub-limit transcript is the identity (#111988).
        if not hs.compression_enabled:
            return self._bound_hygiene_payload(history, hs, session_entry)
        plan = await self._hmwa_hygiene_plan(hs, history, session_entry, session_key)
        # No compression this turn (under both thresholds, cooldown, or one already in flight): without
        # the bound the model would get the full uncompressed transcript.
        if not plan.needs_compress:
            return self._bound_hygiene_payload(history, hs, session_entry)

        attempt = self._HygieneAttempt(agent=None, meta=self._event_thread_metadata(event, source), history=history)
        try:
            _hyg_model, _hyg_runtime = await asyncio.to_thread(
                self._resolve_session_agent_runtime, source=source, session_key=session_key,
                user_config=hs.data if isinstance(hs.data, dict) else None,
            )
            if str(_hyg_runtime.get("api_mode") or "").lower() == "codex_app_server":
                await self._hmwa_hygiene_codex_compaction(hs, plan, history, session_entry, session_key, _hyg_runtime)
            elif _hyg_runtime.get("api_key"):
                # Pass the FULL transcript (tool results included) as the agent loop does: filtering
                # to user/assistant starved the compressor (tool results are the bulk of context).
                _hyg_msgs = [m for m in history if m.get("role") in {"user", "assistant", "tool"}]
                if len(_hyg_msgs) >= 4:
                    if _hyg_model == hs.model and _fits_snapshot(hs, plan, history, event):
                        attempt.early_key = session_key
                    await self._hmwa_hygiene_detached_attempt(
                        attempt, hs, plan, history, _hyg_msgs, _hyg_model, _hyg_runtime,
                        source, session_entry, session_key, _quick_key, run_generation,
                    )
        except HygieneTurnHoldExceeded:
            # Availability boundary, not a failure — already logged at INFO by the turn-hold handler.
            # Must not hit the generic "auto-compress failed" warning below: that log is how thinking-model
            # deployments read as permanently broken (#97963; surfaced by @686f6c61 in PR #99657).
            pass
        except Exception as e:
            logger.warning("Session hygiene auto-compress failed: %s", e)
        # A landed compression published a NEW transcript on attempt.history: leave it byte-identical.
        # Anything else (turn-hold, timeout, unwind, codex path) left the FULL uncompressed transcript
        # there — that is the fail-closed case (#111988).
        if attempt.history is history:
            return self._bound_hygiene_payload(history, hs, session_entry)
        return attempt.history

    @staticmethod
    def _bound_hygiene_payload(history, hs, session_entry):
        """``bound_model_input_without_hygiene`` over ``hs.hard_msg_limit``, with one INFO line when the
        cut is real. Below the limit this is the identity — no allocation, no behaviour change."""
        bounded = bound_model_input_without_hygiene(history, hs.hard_msg_limit)
        if bounded is not history:
            logger.info(
                "Session hygiene did not land for %s: bounding the model payload to %s of %s "
                "messages (hard limit %s) — the stored transcript is unchanged",
                session_entry.session_id, len(bounded), len(history), hs.hard_msg_limit,
            )
        return bounded
