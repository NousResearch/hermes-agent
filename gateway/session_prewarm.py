"""Prepare a local chat's next turn before its user sends it.

When a CLI, TUI or Desktop client opens a local session, and after each turn of one, the owner
builds that session's agent through the turn's own resolution (``TurnRunner.run_sync`` with
``TurnContext.prewarm``: same scopes, same route, cached under the same signature), renders its
system prompt once (which loads every cache the render reads: skills index, context files, plugins,
model metadata) and opens a connection to its provider, so the turn the user sends next skips all
of it. Nothing here writes to the session, and a finite ``-z`` run, a running turn and every other
route (messaging, cron, API, ACP) are left alone.

The next turn takes the agent only while the config, the tool registry and the availability checks
it was built from are unchanged (``take_prewarmed``); anything else is a fresh build, as on main.
The prompt itself is rendered again by the turn from the files as they are then (memory, skills,
SOUL.md, project context, the clock), so the request carries the bytes a fresh agent would send.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from contextlib import suppress
from typing import Any

logger = logging.getLogger(__name__)

# A finite run submits within milliseconds of opening; it builds its own agent (no prewarm races it).
_OPEN_DELAY_S = 0.25
# After a turn: its settlement and any queued follow-up claim first.
_AFTER_TURN_DELAY_S = 1.0
_SURFACES = frozenset({"cli", "tui", "gui"})
_TASKS: dict = {}
_BUILDING: set = set()  # keys of prewarms past their delay, building or warming


def _stat(path: Any) -> tuple:
    try:
        st = path.stat()
    except OSError:
        return ()
    return st.st_mtime_ns, st.st_size, st.st_ino


def _key(user_config: Any) -> tuple:
    """What an agent build reads that may change before the turn: the turn's config and the profile's
    config.yaml and .env as files (a build also reads them directly: model, tools, toolsets, plugins,
    MCP servers, memory settings, credentials), the tool registry generation (MCP and plugin tools
    registering) and the availability-check epoch. Taken before the build, so an edit landing during
    it is a change too."""
    from hermes_constants import get_hermes_home
    from tools.registry import check_fn_cache_epoch, registry
    home = get_hermes_home()
    digest = hashlib.sha256(json.dumps(user_config, sort_keys=True, default=str).encode()).hexdigest()
    return digest, _stat(home / "config.yaml"), _stat(home / ".env"), registry._generation, check_fn_cache_epoch()


def prewarmed(agent: Any, reused: bool, key: tuple) -> dict:
    """``TurnRunner`` stop for a prewarm: mark a freshly built agent, warm its caches and connection."""
    if not reused:
        agent._prewarm_key = key
        with suppress(Exception):
            agent._build_system_prompt(None)  # loads what the render reads; the turn renders again
    _warm_connection(agent)
    return {"prewarmed": not reused}


def take_prewarmed(turn: Any, agent: Any, ctx: Any) -> bool:
    """Whether *turn* may reuse the cached *agent* (under the agent-cache lock): always one a turn
    already ran, a prewarmed one only while ``_key`` still matches; the caller rebuilds otherwise."""
    if getattr(ctx, "prewarm", ()) or "_prewarm_key" not in getattr(agent, "__dict__", ()):
        return True
    if agent.__dict__.pop("_prewarm_key") != _key(ctx.user_config):
        return False
    turn._agent_origin = "prewarmed"
    return True


def fresh_prompt_state(agent: Any) -> None:
    """The prompt state a freshly built agent starts from: memory read from disk, plugin sections,
    pinned skills and the workspace snapshot unrendered, no prompt; the turn renders it as main does."""
    agent._invalidate_system_prompt()
    agent.__dict__.pop("_plugin_system_prompt_sections_previous", None)
    agent.__dict__.pop("_bot_chat_timeless_prompt", None)
    agent._auto_load_skills_resolved = False
    agent._frozen_workspace_snapshot = None


def _warm_connection(agent: Any) -> None:
    """Open the provider connection the next request will reuse when the shared pool holds none idle.
    An unauthenticated HEAD to the base URL: no credential leaves, no model call is made."""
    http = getattr(getattr(agent, "client", None), "_client", None)
    base = str(getattr(agent, "base_url", "") or "")
    if http is None or not base.lower().startswith("https://"):
        return
    with suppress(Exception):
        import httpcore
        url = http.build_request("HEAD", base).url
        origin = httpcore.Origin(b"https", url.raw_host, url.port or 443)
        pool = getattr(getattr(http, "_transport", None), "_pool", None)
        if pool is not None and any(c.is_idle() and c.can_handle_request(origin) for c in pool.connections):
            return
        http.request("HEAD", base, timeout=5.0)


def _local_chat(authority: Any, ref: Any) -> Any:
    """The session's live record when it is a CLI/TUI/Desktop chat, else None."""
    from gateway.config import Platform
    from gateway.session_policy import policy_for_source
    live = authority.sessions.get(ref.session_id)
    if live is None or getattr(live.source, "platform", None) != Platform.LOCAL:
        return None
    from gateway.session_managed_worker import policy_if_managed
    policy = policy_for_source(authority.runner, live.source)
    if policy is None or policy.source not in _SURFACES or policy_if_managed(policy) is not None:
        return None  # a safe / config-only / managed session executes out of process: nothing to warm here
    return live


def _idle_local(authority: Any, ref: Any) -> Any:
    """``_local_chat`` while no turn runs or waits on it."""
    live = _local_chat(authority, ref)
    busy = live is not None and ((live.task is not None and not live.task.done())
                                 or authority.runner._is_session_running(live.route))
    return None if busy else live


def schedule_prewarm(authority: Any, ref: Any, *, after_turn: bool = False) -> None:
    """Prepare *ref*'s next turn soon (one prewarm per session at a time); never raises."""
    with suppress(Exception):
        key = (ref.profile_id, ref.session_id)
        if ((task := _TASKS.get(key)) is not None and not task.done()) or _local_chat(authority, ref) is None:
            return
        task = asyncio.get_running_loop().create_task(
            _prewarm(authority, ref, _AFTER_TURN_DELAY_S if after_turn else _OPEN_DELAY_S))
        _TASKS[key] = task
        task.add_done_callback(lambda done: _TASKS.pop(key, None) if _TASKS.get(key) is done else None)


async def settle_prewarm(ref: Any) -> None:
    """Before a turn resolves its agent: drop a prewarm not yet building, or wait for one that is (its
    build is the one the turn would run), so the turn never races a half-prepared agent or has its own
    cached agent replaced by a late prewarm."""
    key = (getattr(ref, "profile_id", None), getattr(ref, "session_id", None))
    task = _TASKS.get(key)
    if task is None or task.done():
        return
    if key not in _BUILDING:
        task.cancel()
        return
    await asyncio.wait({task})


async def _prewarm(authority: Any, ref: Any, delay: float) -> None:
    await asyncio.sleep(delay)
    try:
        if (live := _idle_local(authority, ref)) is None:
            return
        from gateway.run_agent_cache import _tuple_agent
        cached = _tuple_agent(authority.runner._agent_cache.get(live.route))
        if cached is not None:
            await asyncio.to_thread(_warm_connection, cached)  # the agent and its prompt are already kept
            return
        _BUILDING.add(key := (ref.profile_id, ref.session_id))
        try:
            await _build(authority, ref, live)
        finally:
            _BUILDING.discard(key)
    except Exception:  # health: allow BLE001 -- a prewarm that fails leaves the turn to build, as on main
        logger.debug("Prewarm of session %s skipped", ref.session_id, exc_info=True)


async def _build(authority: Any, ref: Any, live: Any) -> None:
    from gateway.session_ancillary import physical_target
    from gateway.session_ingress import _execution_scope
    from run_agent import AIAgent
    runner = authority.runner
    with await _execution_scope(authority, None), runner._profile_scope_for_source(live.source):
        disp = await asyncio.to_thread(runner._run_agent_display_settings, live.source)
        if (disp.user_config.get("memory") or {}).get("provider"):
            return  # an external memory provider opens its session at build: only a turn may do that
        session_id = await asyncio.to_thread(physical_target, authority, ref)
        _ctx, turn_runner, _cleanup = runner._run_agent_build_turn_context(
            disp, AIAgent, message="", source=live.source, session_key=live.route, run_generation=None,
            context_prompt="", history=None, session_id=session_id, prewarm=_key(disp.user_config))
        result = await asyncio.to_thread(turn_runner.run_sync)
    logger.info("Prewarmed session %s: agent %s", ref.session_id,
                "built" if (result or {}).get("prewarmed") else "already cached")
