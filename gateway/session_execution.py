"""Extracted gateway session_execution responsibility; consumed by TurnRunner."""
from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import queue
import re
import threading
import time
from contextlib import nullcontext, suppress
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from ruamel.yaml.error import YAMLError

from agent.command_token_source import CommandTokenSource
from agent.interrupt_compat import _accepts_keyword
from agent.compaction.modes.native import apply_live_compaction_settings
from agent.compaction.assembly import strip_stale_dangerous_confirmations
from gateway.config import Platform
from gateway.media_repair import repair_explicit_computer_use_media_paths
from gateway.platforms.base import BasePlatformAdapter
from gateway.session_api_turn import api_execution, api_runtime_locked, observed_status_callback
from gateway.session_policy import active_policy
from gateway.turn_context import TurnAbandoned, TurnContext, turn_abandoned
from gateway.user_device_bridge import turn_device
from hermes_cli.config import cfg_get
from hermes_cli.config_effective import load_user_config_effective
from hermes_cli.mcp_startup import wait_for_boot_mcp_discovery
from tools.user_device.descriptor import device_fingerprint, user_device_build_scope
from utils import is_truthy_value

if TYPE_CHECKING:  # string annotations only; never imported at runtime (cycle)
    from gateway.run import GatewayRunner

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.run")


def _stopped_before_build(turn: Any) -> bool:
    ctx, owner = turn._ctx, turn._approval_owner
    return (turn_abandoned(ctx) or not ctx._run_still_current()
            or (owner is not None and owner[0].pending_stops.get(owner[1]) == owner[2]))


def ready_to_build_agent(turn: Any) -> bool:
    """Ahead of the build: the boot warm-up, then the profile's MCP servers. False when the turn was stopped."""
    return turn._runner.wait_for_startup_warmup(lambda: _stopped_before_build(turn)) and wait_for_mcp_servers(turn)


def wait_for_mcp_servers(turn: Any) -> bool:
    """The agent's own wait for its profile's MCP servers, ahead of its build: only the turn can show a
    status, or be stopped, while no agent exists. False when it was stopped."""
    ctx, owner = turn._ctx, turn._approval_owner

    def show(text: str) -> None:
        status = ctx._status_callback_sync
        if owner is not None and api_execution.get() is not None:
            status = observed_status_callback(owner, status)
        if status is not None:
            try:
                status("lifecycle", text)
            except Exception:  # health: allow BLE001 -- a status that cannot be shown never costs the turn
                logger.debug("build status not shown", exc_info=True)

    return wait_for_boot_mcp_discovery(show, lambda: _stopped_before_build(turn))


def coding_score_floor(agent: Any, turn_config: dict, policy: Any) -> Any:
    """``openrouter.min_coding_score`` for a request made now. A local session's *turn_config* is the one it was
    created with, so its profile's current file answers. An unreadable file keeps the value *agent* has (None: a
    fresh agent, which takes *turn_config*'s)."""
    set_at_start = cfg_get(turn_config, "openrouter", "min_coding_score")
    if policy is None or policy.ignore_user_config:
        return set_at_start
    try:
        return cfg_get(load_user_config_effective(fail_closed=True), "openrouter", "min_coding_score")
    except (OSError, ValueError, TypeError, YAMLError):
        return getattr(agent, "openrouter_min_coding_score", set_at_start)


def _refresh_local_compaction(agent: Any) -> None:
    # Local sessions sign the cache with frozen launch config. A fresh agent reads the owning
    # profile's current compression settings; a reused one must see the same opt-out next turn.
    policy = active_policy()
    if policy is None or policy.ignore_user_config or policy.source not in ("cli", "tui", "gui"):
        return
    # The turn can restore a Responses primary or move onto a fallback after this cache hit.
    if agent.api_mode != "codex_responses" and not (
        getattr(agent, "_fallback_activated", False) or getattr(agent, "_fallback_chain", None)
    ):
        return
    try:
        section = load_user_config_effective(fail_closed=True).get("compression", {})
    except (OSError, ValueError, TypeError, YAMLError):
        logger.debug("Unreadable compression settings; keeping the last known policy")
        return
    if isinstance(section, dict):
        apply_live_compaction_settings(agent, section)


class GatewaySessionAgentMixin:
    # ── agent resolution (cache reuse vs fresh build) ───────────────────────────────────────

    @dataclasses.dataclass
    class _CachedAgentLookup:
        agent: Any = None
        reused: bool = False
        evicted: Any = None  # agent evicted under the lock; released off-lock on a daemon thread

    def _skip_context_files(self, platform_key) -> bool:
        """gateway.platforms.<plat>.skip_context_files: messaging platforms may opt out of
        filesystem-heavy context-file discovery (SOUL.md, AGENTS.md, .cursorrules)."""
        from gateway.session_policy import policy_for_source
        policy = policy_for_source(self._runner, self._ctx.source)
        if policy:
            return policy.ignore_rules
        platforms_cfg = (self._ctx.user_config.get("gateway") or {}).get("platforms") or {}
        # ``hermes gateway setup`` writes ``gateway.platforms`` as a LIST of enabled platform names,
        # not a dict; treat any non-dict shape as "no per-platform overrides" rather than crashing.
        if not isinstance(platforms_cfg, dict):
            return False
        return bool((platforms_cfg.get(platform_key) or {}).get("skip_context_files"))

    def _cached_sid_is_dead(self, cache_lock, cache) -> tuple:
        """(peeked cached session_id, is_dead) — checked OUTSIDE the cache lock. "cached sid != current
        sid" normally means an intentional switch (reuse), but the routing-key self-heal yields the same
        shape with an agent bound to a DEAD session; reusing it re-binds the dead sid and loops."""
        ctx = self._ctx
        peek_sid = None
        if cache_lock and cache is not None:
            with cache_lock:
                entry = cache.get(ctx.session_key)
            if entry and len(entry) > 3:
                peek_sid = entry[3]
        dead = False
        if peek_sid is not None and ctx.session_id is not None and peek_sid != ctx.session_id:
            # The cache is keyed by session_key, so the snapshot's row lives in that key's profile
            # store; its id is no longer in the routing index once the self-heal moved the key on.
            with suppress(Exception):
                dead = self._runner.session_store._is_session_ended_in_db(peek_sid, session_key=ctx.session_key)
        return peek_sid, dead

    def _current_message_count(self):
        """Cross-process write guard input: the session's current DB message_count (or None)."""
        ctx = self._ctx
        store = getattr(self._runner, "persistence", None)
        if store is None or not ctx.session_id:
            return None
        count = None
        with suppress(Exception):
            # run_sync is off-loop (executor); sync DB is fine. list_row: the count needs no usage flush.
            row = store.sessions.list_row(ctx.session_id)
            if row:
                count = row.message_count
        return count

    def _pop_cached_agent_for_eviction(self):
        """Evict under the lock but DEFER release (release_clients can block on memory-provider /
        socket teardown while the idle sweeper waits on this lock). The turn rebuilds a fresh agent, so
        the caller does a SOFT release that keeps sandbox / browser / bg processes."""
        from gateway.run import _AGENT_PENDING_SENTINEL
        evicted = self._runner._agent_cache.pop(self._ctx.session_key, None)
        agent = evicted[0] if isinstance(evicted, tuple) and evicted else None
        return agent if agent and agent is not _AGENT_PENDING_SENTINEL else None

    def _lookup_cached_agent(self, sig, cache_lock, cache, max_iterations, peek_sid, dead, msg_count):
        ctx = self._ctx
        out = self._CachedAgentLookup()
        if not (cache_lock and cache is not None):
            return out
        with cache_lock:
            if turn_abandoned(ctx):  # the worker may have waited for a newer cache owner
                raise TurnAbandoned(ctx.session_key)
            cached = cache.get(ctx.session_key)
            if not cached:
                return out
            if cached[1] != sig:
                # Another route (a one-turn /moa, a refreshed credential): the fresh build replaces
                # this entry, so release the displaced agent instead of orphaning its clients.
                out.evicted = self._pop_cached_agent_for_eviction()
                return out
            # cached[2] = message_count at cache time (stale when a second process appended rows);
            # cached[3] = the session_id the snapshot was taken for.
            cached_mc = cached[2] if len(cached) > 2 else None
            cached_sid = cached[3] if len(cached) > 3 else None
            # Same session_key, other conversation: the counts track DIFFERENT DB rows, so the
            # comparison is meaningless — REUSE rather than bust the prompt cache on every switch.
            sid_mismatch = cached_sid is not None and ctx.session_id is not None and cached_sid != ctx.session_id
            # Re-validate the outside-lock dead-session peek against the tuple read under THIS lock:
            # a stale "dead" verdict must never be applied to a different (possibly live) agent.
            if sid_mismatch and dead and cached_sid == peek_sid:
                logger.info(
                    "Agent cache invalidated for session %s: "
                    "cached agent's session_id %s is ended in "
                    "state.db (stale self-heal artifact, "
                    "#54878 x #54947) — discarding instead of "
                    "reusing across the routing recovery", ctx.session_key, cached_sid,
                )
            elif not sid_mismatch and cached_mc is not None and msg_count is not None and msg_count != cached_mc:
                logger.info(
                    "Agent cache invalidated for session %s: "
                    "message_count changed (%s -> %s), "
                    "possible cross-process write", ctx.session_key, cached_mc, msg_count,
                )
            else:
                out.agent = cached[0]
                # Refresh LRU order so cap enforcement evicts truly-oldest entries.
                if hasattr(cache, "move_to_end"):
                    with suppress(KeyError):
                        cache.move_to_end(ctx.session_key)
                self._runner._init_cached_agent_for_turn(out.agent, ctx._interrupt_depth)
                # Cached agent may have been created with old config.
                out.agent.max_iterations = max_iterations
                logger.debug("Reusing cached agent for session %s", ctx.session_key)
                out.reused = True
                return out
            out.evicted = self._pop_cached_agent_for_eviction()
        return out

    def _release_evicted_agent(self, agent) -> None:
        """Off-lock soft release on a daemon thread so teardown never blocks the gateway loop."""
        self._runner._spawn_release_thread(
            self._runner._release_evicted_agent_soft, (agent,), f"agent-xproc-evict-{str(self._ctx.session_key)[:24]}",
            inline_fallback=True, session_key=self._ctx.session_key,
        )

    def _build_fresh_agent(self, turn_route, platform_key, combined_ephemeral, max_iterations,
                           reasoning_config, pr, skip_context_files):
        from gateway.run import _checkpoint_agent_kwargs
        ctx = self._ctx
        runner = self._runner
        src = ctx.source
        from gateway.session_authorities import active_authority
        from gateway.session_policy import policy_for_source
        from gateway.session_worker_construct import session_prefill
        policy = policy_for_source(runner, src)
        agent = ctx.AIAgent(
            model=turn_route["model"], **turn_route["runtime"], **_checkpoint_agent_kwargs(ctx.user_config),
            max_iterations=max_iterations, quiet_mode=not bool(policy and policy.verbose), verbose_logging=False,
            enabled_toolsets=ctx.enabled_toolsets, disabled_toolsets=ctx.disabled_toolsets,
            ephemeral_system_prompt=combined_ephemeral or None,
            prefill_messages=(session_prefill(active_authority(runner), policy, src.chat_id) if policy
                              else runner._prefill_messages) or None,
            reasoning_config=reasoning_config, service_tier=turn_route.get("service_tier"),
            request_overrides=turn_route.get("request_overrides"),
            providers_allowed=pr.get("only"), providers_ignored=pr.get("ignore"), providers_order=pr.get("order"),
            provider_sort=pr.get("sort"), provider_require_parameters=pr.get("require_parameters", False),
            provider_data_collection=pr.get("data_collection"),
            session_id=ctx.session_id, platform=platform_key,
            user_id=src.user_id, user_id_alt=src.user_id_alt, user_name=src.user_name,
            chat_id=src.chat_id, chat_name=src.chat_name, chat_type=src.chat_type, thread_id=src.thread_id,
            gateway_session_key=ctx.session_key, persistence=getattr(runner, "persistence", None),
            # Reload from disk — do not reuse the startup snapshot.
            # See #60955.
            fallback_model=None if api_runtime_locked() else self._runner._refresh_fallback_model(),
            skip_context_files=skip_context_files,
            # Keep the persona even with minimal context: soul identity is one small file.
            load_soul_identity=not bool(policy and policy.ignore_rules),
            skip_memory=bool(policy and policy.ignore_rules),
            skip_memory_prompt=bool(policy and policy.ignore_rules),
            pass_session_id=bool(policy and policy.pass_session_id),
            # A local session's frozen budget (`--run-budget` / its profile's agent.run_budget_seconds);
            # None leaves the agent reading the owner's config, as before.
            run_budget_seconds=policy.run_budget_seconds if policy else None,
        )
        if policy is not None and policy.credential_ref is not None:
            from gateway.session_policy import launch_key
            from persistence.core.errors import AuthorityRefusal
            with suppress(AuthorityRefusal):  # revoked by restart: the route no longer runs on it
                agent._launch_api_key = launch_key(active_authority(runner), policy)
        return agent

    def _resolve_turn_agent(self, turn_route, platform_key, combined_ephemeral, max_iterations, reasoning_config, pr):
        """Reuse this session's cached AIAgent (frozen system prompt + tool schemas → prompt cache
        hits) or build a fresh one. Returns (agent, reused_cached_agent)."""
        ctx = self._ctx
        runner = self._runner
        skip_context_files = self._skip_context_files(platform_key)
        # The session's user computer (gateway/user_device_bridge.py): its tools and prompt block are
        # built into the agent, so turning it on/off or another device attaching rebuilds it.
        device = turn_device(self)
        cache_keys = runner._extract_cache_busting_config(ctx.user_config)
        if device:
            cache_keys = {**cache_keys, "user_device.fingerprint": device_fingerprint(device)}
        sig = runner._agent_config_signature(
            turn_route["model"], turn_route["runtime"], ctx.enabled_toolsets, combined_ephemeral,
            cache_keys=cache_keys,
            user_id=getattr(ctx.source, "user_id", None),
            user_id_alt=getattr(ctx.source, "user_id_alt", None),
            skip_context_files=skip_context_files,
        )
        cache_lock = getattr(runner, "_agent_cache_lock", None)
        cache = getattr(runner, "_agent_cache", None)
        if turn_abandoned(ctx):
            raise TurnAbandoned(ctx.session_key)
        peek_sid, dead = self._cached_sid_is_dead(cache_lock, cache)
        msg_count = self._current_message_count()
        found = self._lookup_cached_agent(sig, cache_lock, cache, max_iterations, peek_sid, dead, msg_count)
        agent = found.agent
        # Lock released — refresh the reused agent's fallback chain from disk OUTSIDE the cache lock
        # (disk I/O under the lock stalls the idle-sweep watcher and Discord heartbeats). A chain
        # configured after caching must reach the next turn; per-session serialization keeps it safe.
        locked = api_runtime_locked() is not None
        if found.reused and agent is not None and locked and getattr(agent, "_fallback_activated", False):
            # A cached agent already moved onto a fallback provider cannot serve a confirmed lock.
            found.evicted, found.reused, agent = agent, False, None
            with cache_lock:
                if turn_abandoned(ctx):
                    raise TurnAbandoned(ctx.session_key)
                cache.pop(ctx.session_key, None)
        if found.reused and agent is not None:
            # The primary may be restored *after* lookup. Its retained source, not the active
            # fallback's key, must see a helper rotation before the next primary request.
            if isinstance(turn_route["runtime"].get("api_key"), CommandTokenSource):
                source = agent._primary_runtime["api_key"]
                if isinstance(source, CommandTokenSource):
                    source.invalidate()
            self._runner._apply_fallback_chain_to_agent(agent, None if locked else runner._refresh_fallback_model())
            _refresh_local_compaction(agent)
        self._displaced_agent = found.evicted  # the turn runner's notice dedupe reads it
        if found.evicted is not None:
            self._release_evicted_agent(found.evicted)
        if agent is None:
            from agent.subagents.config import gateway_delegation_inline, gateway_delegation_inline_scope
            # delegation.gateway_mode from this turn's own (profile-scoped) config and the chat's resolved interim
            # setting (never muted for a heartbeat turn, which shares the user's session and its cached agent);
            # read once, by the agent's first tool build, then carried by its delegate_task schema and pin.
            inline = gateway_delegation_inline(
                ctx.user_config, platform_key, interim_enabled=ctx.interim_assistant_messages_enabled)
            with gateway_delegation_inline_scope(inline), user_device_build_scope(device):
                agent = self._build_fresh_agent(
                    turn_route, platform_key, combined_ephemeral, max_iterations, reasoning_config, pr,
                    skip_context_files,
                )
            with cache_lock or nullcontext():
                abandoned = turn_abandoned(ctx)
                if not abandoned and cache_lock and cache is not None:
                    # Record the snapshot's session_id with message_count so the cross-process guard
                    # can skip the meaningless count comparison if the active session_id switches.
                    cache[ctx.session_key] = (agent, sig, msg_count, ctx.session_id)
                    runner._enforce_agent_cache_cap()
            if abandoned:  # closed mid-build: the slot (and maybe a newer agent) belongs to the next turn
                self._release_evicted_agent(agent)
                raise TurnAbandoned(ctx.session_key)
            logger.debug("Created new agent for session %s (sig=%s)", ctx.session_key, sig)
        # Read every turn, onto the reused agent too: it is a request option, so an edit must not rebuild the
        # agent (that would drop the cached prompt).
        agent.openrouter_min_coding_score = coding_score_floor(agent, ctx.user_config, active_policy())
        # The chat's idle policy (a channel override, else the global key), read every turn: a cached
        # agent keeps whatever its build saw, and the background idle run reads this value.
        agent.compression_idle_compact_after_seconds = runner._idle_compact_after_for_source(ctx.source, ctx.user_config)
        return agent, found.reused
