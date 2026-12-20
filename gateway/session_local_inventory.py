"""Main's banner / status-bar inventory for a canonical local session.

``tui_gateway/server.py::_session_info`` on main put the session's tools (by toolset), skills (by
category), MCP servers, version / release date, update notice, git branch, project and provider on
every ``session.info`` / create / resume ``info``; the Ink banner (``components/branding.tsx``) and
the classic CLI banner (``hermes_cli/banner.py::build_welcome_banner``) render them. A canonical
session's agent is built on its first turn, so the inventory is computed here from the session's
frozen policy (the toolsets that turn will run with), with main's own builders, in the owner
process. Every builder does I/O (skills tree walk, tool ``check_fn`` probes, git), so callers run
:func:`session_inventory` off the owner loop (:func:`snapshot_info`).
"""
from __future__ import annotations

import asyncio
import collections
import contextlib
import copy
import dataclasses
import logging
import os
import sys
import time
from pathlib import Path

from persistence.core.answering import awaited_task, to_thread
from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)

_update_prefetch_started = False


def _start_update_prefetch():
    """Main's TUI gateway started the passive update check at import; the owner starts it once,
    on the first snapshot, so ``update_behind`` reports like main's banner instead of staying null."""
    global _update_prefetch_started
    if _update_prefetch_started:
        return
    _update_prefetch_started = True
    from hermes_cli.banner import prefetch_update_check
    prefetch_update_check()


def _grouped(tools):
    """``{toolset: [tool names]}`` exactly as main's ``_session_info`` grouped ``agent.tools``."""
    from tools.schemas import get_toolset_for_tool
    grouped: dict[str, list[str]] = {}
    for tool in tools or []:
        name = tool["function"]["name"]
        grouped.setdefault(get_toolset_for_tool(name) or "other", []).append(name)
    return grouped


def _policy_tools(policy, config):
    """The tool list the session's next agent build loads (``agent/agent_init.py`` tool snapshot):
    the policy's toolsets minus the configured, platform-gated and one-shot disabled ones."""
    from tools import schemas as tool_schemas
    from agent.skill_utils import parse_config_string_list
    from tools.toolsets import session_disabled_toolsets, session_platform_tool_drops
    enabled = list(policy.current_toolsets(config))
    disabled = session_disabled_toolsets(
        parse_config_string_list((config.get("agent") or {}).get("disabled_toolsets")) or None, policy.platform,
        oneshot=policy.source == "oneshot")
    tools = tool_schemas.get_tool_definitions(enabled_toolsets=enabled, disabled_toolsets=disabled, quiet_mode=True)
    drops = set(session_platform_tool_drops(policy.platform))
    return enabled, [tool for tool in tools or [] if tool["function"]["name"] not in drops]


def _project(cwd):
    """``tui_gateway/server.py::_project_info_for_cwd``: the named project owning *cwd*, or None."""
    if not str(cwd or "").strip():
        return None
    from hermes_cli import projects_db as pdb
    try:
        with pdb.connect_closing() as conn:
            project = pdb.project_for_path(conn, cwd)
    except Exception:  # health: allow BLE001 -- main's resolver: an unreadable projects.db names no project
        logger.debug("failed to resolve project for cwd", exc_info=True)
        return None
    return None if project is None else {
        "id": project.id, "slug": project.slug, "name": project.name, "primary_path": project.primary_path}


def _cli_startup_notices(enabled):
    """The lines main's HermesCLI printed under its banner, computed where the tools run: the toolset
    availability warning (``cli.py::_show_tool_availability_warnings``). The classic CLI renders them
    with its own console."""
    notices: dict = {"tool_availability_warnings": []}
    with contextlib.suppress(Exception):
        from hermes_cli.tool_availability_notices import (
            current_terminal_backend, filter_to_enabled_toolsets, tool_availability_warning_lines)
        from tools.schemas import check_tool_availability
        from tools.terminal_tool import terminal_backend_unavailable_reason
        from tools.toolsets import resolve_toolset
        _, unavailable = check_tool_availability()
        unavailable = filter_to_enabled_toolsets(unavailable, enabled or [], resolve_toolset)
        notices["tool_availability_warnings"] = tool_availability_warning_lines(
            unavailable, terminal_reason=terminal_backend_unavailable_reason(),
            terminal_backend=current_terminal_backend())
    return notices


def _unknown_toolsets(enabled, config):
    """Main's "Unknown toolsets" startup warning (``HermesCLI._init_toolsets``), judged where the plugins
    load: the session's toolset names the profile's registry, MCP servers, plugin toolsets and platform
    bundles cannot place (an uninstalled plugin's stale ``platform_toolsets`` entry)."""
    if "all" in enabled or "*" in enabled:
        return []
    with contextlib.suppress(Exception):
        from hermes_cli.toolset_validation import saved_toolset_resolver
        known = saved_toolset_resolver(config)
        return [name for name in enabled if not known(name)]
    return []


def _cli_skills():
    """``hermes_cli.banner.get_available_skills`` as main's classic CLI computed it: ``cmd_chat`` pins
    ``HERMES_KANBAN_BOARD`` before HermesCLI starts, so ``environments: [kanban]`` skills are offered.
    The owner never sets that env; the kanban relevance is scoped to this scan (a ContextVar) and the
    catalog cache entry it would poison is restored, so other surfaces keep their own view."""
    from tools import skills_tool
    from tools.kanban_toolset_context import scoped_kanban_toolset_selection
    key = ("filtered", False)
    saved = skills_tool._SKILLS_CACHE.pop(key, None)
    try:
        with scoped_kanban_toolset_selection(["kanban"]):
            found = skills_tool.find_all_skills()
    finally:
        skills_tool._SKILLS_CACHE.pop(key, None)
        if saved is not None:
            skills_tool._SKILLS_CACHE[key] = saved
    grouped: dict[str, list[str]] = {}
    for skill in found:
        grouped.setdefault(skill.get("category") or "general", []).append(skill["name"])
    return grouped


def _session_provider(view, config=None):
    from hermes_cli.runtime_provider_custom import session_provider_identity
    return session_provider_identity(getattr(view, "provider", None), getattr(view, "requested_provider", None),
                                     getattr(view, "base_url", None), getattr(view, "model", None), config=config)


_INVENTORY_CACHE_MAX = 32
_FRESH_INVENTORY_TTL_S = 30.0  # matches tools.registry._CHECK_FN_TTL_SECONDS for fresh opens / info polls
_RECONNECT_INVENTORY_TTL_S = 300.0  # bounded reuse window for live same-epoch WS reconnects (#165070)


def _policy_inventory_key(policy):
    if policy is None:
        return None
    if dataclasses.is_dataclass(policy) and not isinstance(policy, type):
        return (
            policy.source, policy.platform, policy.cwd, policy.model, policy.toolsets,
            policy.config_json, policy.request_json, policy.safe_mode, policy.ignore_user_config,
            policy.coding_posture, policy.editor_mcp_json,
        )
    return (
        id(policy), getattr(policy, 'source', None), getattr(policy, 'platform', None),
        getattr(policy, 'cwd', None), getattr(policy, 'model', None),
        tuple(getattr(policy, 'toolsets', None) or ()),
    )


def _context_window(agent) -> int:
    """The agent's route window as its ``ContextSnapshot`` (the route plan) reports it; 0 when unknown."""
    from agent.compaction.ui.display import context_snapshot
    snapshot = context_snapshot(agent)
    return snapshot.context_window if snapshot is not None else 0


def _agent_inventory_key(agent):
    if agent is None:
        return None
    tools = getattr(agent, 'tools', None)
    tool_names = tuple(
        t['function']['name'] for t in tools
        if isinstance(t, dict) and isinstance(t.get('function'), dict) and 'name' in t['function']
    ) if isinstance(tools, (list, tuple)) else None
    enabled = getattr(agent, 'enabled_toolsets', None)
    from agent.voice_turn_route import next_turn_view
    view = next_turn_view(agent)  # what ``session_inventory`` names the provider from
    # By content, never ``id(agent)``: an agent rebuilt with the same tools and prompt shows the same banner.
    return (
        getattr(view, 'provider', None), getattr(view, 'requested_provider', None),
        getattr(view, 'base_url', None), getattr(view, 'model', None),
        tool_names, getattr(agent, '_cached_system_prompt', '') or '',
        getattr(agent, 'provider', None), getattr(agent, 'requested_provider', None),
        getattr(agent, 'base_url', None), getattr(agent, 'model', None),
        _context_window(agent) or None,
        tuple(sorted(str(x) for x in enabled)) if isinstance(enabled, (list, tuple, set, frozenset)) else None,
    )


def _config_file_fingerprint(profile_id):
    if not profile_id:
        return None
    try:
        from hermes_cli.config_backend import config_cache_version
        return config_cache_version(Path(str(profile_id)) / 'config.yaml')
    except (FileNotFoundError, OSError, ImportError):
        return None


_EMPTY_MCP_RUNTIME_SIG = (frozenset(), frozenset(), frozenset(), frozenset())


def _mcp_runtime_signature():
    """Cheap in-memory signature of MCP server runtime state (never imports or probes MCP)."""
    manager = sys.modules.get('tools.mcp.manager')
    store = getattr(manager, '_store', None) if manager is not None else None
    if store is None:
        return _EMPTY_MCP_RUNTIME_SIG
    with store.lock:
        servers = frozenset(
            (
                key, server.session is not None,
                str(server._park_reason) if getattr(server, '_park_reason', None) is not None else None,
                getattr(server, '_auth_park', None) is not None,
                len(getattr(server, '_registered_tool_names', ())),
            )
            for key, server in store.servers.items()
        )
        return (
            servers,
            frozenset(store.connecting),
            frozenset((k, str(v)) for k, v in store.connect_errors.items()),
            frozenset((k, len(v)) for k, v in store.lazy_tool_names.items() if k in store.lazy_configs),
        )


def _inventory_cache_key(authority, policy, agent, cwd):
    from tools.registry import check_fn_cache_epoch, registry
    return (
        str(cwd or ''),
        _policy_inventory_key(policy),
        _agent_inventory_key(agent),
        registry._generation,
        check_fn_cache_epoch(),
        _config_file_fingerprint(getattr(authority, 'profile_id', None)),
        (os.environ.get('HERMES_KANBAN_TASK') or '') != '',
        _mcp_runtime_signature(),
    )


def _consume_unobserved(done: asyncio.Task) -> None:
    if not done.cancelled():
        done.exception()


def volatile_inventory(cwd) -> dict:
    """The banner fields that move without any config/tool/agent change (git branch, project,
    update notice): built fresh on every snapshot, cached inventory or not. Update fields degrade
    to main's empty values on their own; two assignments, as on main, so a failing command lookup
    still reports ``update_behind``."""
    from tui_gateway import git_probe
    fields: dict = {"branch": git_probe.branch(cwd) if cwd else "", "project": _project(cwd)}
    with contextlib.suppress(Exception):
        from hermes_cli.banner import get_update_result
        from hermes_cli.config import recommended_update_command
        _start_update_prefetch()
        fields["update_behind"] = get_update_result(timeout=0.5)
        fields["update_command"] = recommended_update_command()
    return fields


def session_inventory(authority, policy, agent, cwd):
    """Main's banner/status fields for one session. Each section degrades to main's empty value on
    its own, so one failing builder never blanks the others (main wrapped each in ``suppress``)."""
    from gateway.session_authorities import owner_scope
    info: dict = {"tools": {}, "skills": {}, "mcp_servers": [], "version": "", "release_date": "",
                  "update_behind": None, "update_command": "", "branch": "", "project": None}
    with owner_scope(authority):
        config = policy.config(authority, secrets=False) if policy is not None else {}
        if agent is not None:
            from agent.voice_turn_route import next_turn_view
            info["provider"] = _session_provider(next_turn_view(agent), config if policy is not None else None)
            info["tools"] = _grouped(getattr(agent, "tools", None))
            info["system_prompt"] = getattr(agent, "_cached_system_prompt", "") or ""
            if window := _context_window(agent):
                info["context_length"] = window
            enabled = list(getattr(agent, "enabled_toolsets", None) or [])
        else:
            info["provider"] = str((config.get("model") or {}).get("provider") or "")
            enabled = []
            if policy is not None:
                try:
                    enabled, tools = _policy_tools(policy, config)
                    info["tools"] = _grouped(tools)
                except Exception:  # health: allow BLE001 -- main's suppress: the banner shows no tools, not an error
                    logger.warning("session inventory: tool snapshot failed", exc_info=True)
        info["enabled_toolsets"] = sorted(enabled)
        with contextlib.suppress(Exception):
            # The classic CLI banner colours lazy (yellow) / disabled (red) tools from this.
            from hermes_cli.banner import compute_toolset_availability
            info["tool_availability"] = compute_toolset_availability(enabled)
        if policy is not None and policy.source == "cli":
            info.update(_cli_startup_notices(enabled), unknown_toolsets=_unknown_toolsets(enabled, config))
        with contextlib.suppress(Exception):
            if policy is not None and policy.source == "cli":
                info["skills"] = _cli_skills()
            else:
                from hermes_cli.banner import get_available_skills
                info["skills"] = get_available_skills()
        with contextlib.suppress(Exception):
            from tools.mcp.manager import get_mcp_status
            info["mcp_servers"] = get_mcp_status()
    with contextlib.suppress(Exception):
        from hermes_cli.version_info import get_version_info, release_date_text
        info.update(version=get_version_info().base_version, release_date=release_date_text())
    info.update(volatile_inventory(cwd))
    with contextlib.suppress(Exception):
        # Token-optimization indicators `tui_gateway/server.py::_session_info` adds; the TUI
        # banner renders them (ui-tui/src/components/branding.tsx).
        from agent.prompt_builder import parse_project_skill_config
        cfg = parse_project_skill_config()
        info["index_format"] = cfg.get("index_format", "full")
        info["skill_filter_active"] = bool(
            cfg.get("include") or cfg.get("exclude")
            or cfg.get("categories_include") or cfg.get("categories_exclude"))
        info["max_tokens"] = getattr(agent, "max_tokens", None)
        info["cost_awareness"] = bool(getattr(agent, "_cost_awareness", False))
    return info


async def _cached_session_inventory(authority, policy, agent, cwd, *, max_age_s: float = _FRESH_INVENTORY_TTL_S,
                                    serve_stale: bool = False) -> tuple[dict, bool]:
    """Reuse banner/toolset inventory within *max_age_s* and coalesce concurrent builds (#165070).
    *serve_stale*: an expired entry for the same key answers at once while the rebuild refreshes the
    cache in the background (#166279).

    Returns ``(inventory, from_cache)`` so callers can overlay cheap volatile fields on cache hits.
    """
    cache = getattr(authority, '_inventory_cache', None)
    if cache is None:
        cache = authority._inventory_cache = collections.OrderedDict()
    inflight = getattr(authority, '_inventory_inflight', None)
    if inflight is None:
        inflight = authority._inventory_inflight = {}
    key = _inventory_cache_key(authority, policy, agent, cwd)
    now = time.monotonic()
    entry = cache.get(key)
    if entry is not None:
        cached_at, cached_val = entry
        if now - cached_at < max_age_s:
            cache.move_to_end(key)
            return copy.deepcopy(cached_val), True
    loop = asyncio.get_running_loop()
    task = inflight.get(key)
    if task is not None and (task.get_loop() is not loop or task.done()):
        inflight.pop(key, None)
        task = None
    if task is None:
        schemas_loaded_before = 'tools.schemas' in sys.modules

        async def _build():
            try:
                result = await to_thread(session_inventory, authority, policy, agent, cwd)
                post_key = _inventory_cache_key(authority, policy, agent, cwd)
                if post_key == key or not schemas_loaded_before:
                    cache[post_key] = (time.monotonic(), copy.deepcopy(result))
                    cache.move_to_end(post_key)
                    while len(cache) > _INVENTORY_CACHE_MAX:
                        cache.popitem(last=False)
                return result
            finally:
                if inflight.get(key) is task:
                    inflight.pop(key, None)

        # Nobody awaits the rebuild behind a stale answer: it is not answering this client.
        task = loop.create_task(_build() if entry is not None and serve_stale else awaited_task(_build()))
        task.add_done_callback(_consume_unobserved)
        inflight[key] = task
    if entry is not None and serve_stale:
        return copy.deepcopy(entry[1]), True
    return copy.deepcopy(await asyncio.shield(task)), False


_ANSWER_WITHOUT_INVENTORY_AFTER_S = 0.2  # an ordinary build fits in; one slow tool check does not
_INVENTORY_PUBLISH_TRIES = 3
# What a late inventory carries. Never the route, folder or branch: a newer frame may have moved those since.
_LATE_INVENTORY_FIELDS = ('tools', 'skills', 'mcp_servers', 'enabled_toolsets', 'tool_availability', 'version',
                          'release_date')


async def _publish_inventory_when_built(authority, ref):
    """Send *ref*'s viewers the inventory a resume reply went out without, as ``session.info``. One built
    before the policy, agent, config or tool state moved is dropped and built again, never sent."""
    from gateway.session_local import publish_local_session_info
    from gateway.session_policy import policy_for_source

    def state(live):
        policy, agent = policy_for_source(authority.runner, live.source), authority.agent(ref)
        cwd = getattr(policy, 'cwd', None)
        return policy, agent, cwd, _inventory_cache_key(authority, policy, agent, cwd)

    for _ in range(_INVENTORY_PUBLISH_TRIES):
        live = authority.sessions.get(ref.session_id)
        if live is None or not live.subscribers:
            return
        policy, agent, cwd, key = state(live)
        inventory, _hit = await _cached_session_inventory(authority, policy, agent, cwd)
        if authority.sessions.get(ref.session_id) is live and state(live)[3] == key:
            late = {name: inventory[name] for name in _LATE_INVENTORY_FIELDS if name in inventory}
            await asyncio.to_thread(publish_local_session_info, authority, ref, late)
            return


def _publish_inventory_later(authority, ref) -> None:
    """One pending late inventory per session, whatever the number of viewers opening it."""
    pending = authority.__dict__.setdefault('_inventory_late', {})
    if ref.session_id in pending:
        return
    task = pending[ref.session_id] = asyncio.get_running_loop().create_task(
        _publish_inventory_when_built(authority, ref))

    def _done(done):
        pending.pop(ref.session_id, None)
        if not done.cancelled() and done.exception() is not None:  # a banner, never worth more than a line
            logger.debug('late session inventory failed for %s', ref.session_id, exc_info=done.exception())

    task.add_done_callback(_done)


def _quick_inventory(authority, policy, agent, cwd) -> dict:
    """What a reply without the full inventory still says: every field that needs no tool check, no skills
    walk and no MCP status."""
    if agent is not None:
        fields = agent_inventory(agent)
    else:
        config = policy.config(authority, secrets=False) if policy is not None else {}
        fields = {"provider": str((config.get("model") or {}).get("provider") or "")}
    return {**fields, **volatile_inventory(cwd)}


async def snapshot_info(authority, ref, *, live_reconnect: bool = False, resume: bool = False,
                        inventory_may_follow: bool = False):
    """``local_session_info`` plus main's inventory, every read off the owner loop. The inventory is
    cached and single-flight (:func:`_cached_session_inventory`); a cache hit still overlays fresh
    :func:`volatile_inventory`. *live_reconnect*: a live same-epoch WS reconnect, which reuses the
    inventory for the longer reconnect window (#165070). *resume*: never wait on a rebuild when an
    expired inventory for the same key exists (#166279). *inventory_may_follow*: the client needs no banner
    to show the chat or to send in it, so a slow build is left out here and follows as ``session.info``.

    A delete or prune can retire *ref* between the caller's ``authorize`` and the off-loop read; that
    answers ``not_found`` (a ``KeyError`` here would escape the RPC)."""
    from gateway.session_local import local_session_info
    from gateway.session_policy import policy_for_source
    from gateway.session_usage import snapshot_usage
    live = authority.sessions.get(ref.session_id)
    if live is None:
        raise AuthorityRefusal('not_found')
    policy = policy_for_source(authority.runner, live.source)
    agent = authority.agent(ref)

    def _read_local_and_usage():
        try:
            return local_session_info(authority, ref), snapshot_usage(authority, ref, agent)
        except KeyError:
            if ref.session_id not in authority.sessions:
                raise AuthorityRefusal('not_found') from None
            raise

    info, usage = await to_thread(_read_local_and_usage)
    cwd = info.get("cwd")
    max_age_s = _RECONNECT_INVENTORY_TTL_S if live_reconnect else _FRESH_INVENTORY_TTL_S
    build = _cached_session_inventory(authority, policy, agent, cwd, max_age_s=max_age_s, serve_stale=resume)
    if inventory_may_follow:
        build = asyncio.get_running_loop().create_task(awaited_task(build))
        build.add_done_callback(_consume_unobserved)
        await asyncio.wait({build}, timeout=_ANSWER_WITHOUT_INVENTORY_AFTER_S)
        if not build.done():
            _publish_inventory_later(authority, ref)
            quick = await to_thread(_quick_inventory, authority, policy, agent, cwd)
            return {**quick, **info, **({'usage': usage} if usage is not None else {})}
    inventory, from_cache = await build
    if from_cache:
        inventory.update(await asyncio.to_thread(volatile_inventory, cwd))
    if info.get('tool_count') is None:
        # A lazy session: the tools its first turn loads (the banner's own count).
        info['tool_count'] = sum(len(names) for names in (inventory.get('tools') or {}).values())
    if usage is not None:
        info['usage'] = usage
    return {**inventory, **info}


def agent_inventory(agent) -> dict:
    """The banner fields only a built agent knows (main's ``_session_info`` read them off it): the
    tools it loaded, its cached system prompt (the ``▸ System Prompt`` row), provider and context
    length. Cheap attribute reads, safe on the agent thread at turn end."""
    info: dict = {}
    with contextlib.suppress(Exception):
        from agent.voice_turn_route import next_turn_view
        info["provider"] = _session_provider(next_turn_view(agent))
    with contextlib.suppress(Exception):
        info["tools"] = _grouped(getattr(agent, "tools", None))
    info["system_prompt"] = getattr(agent, "_cached_system_prompt", "") or ""
    with contextlib.suppress(Exception):
        if window := _context_window(agent):
            info["context_length"] = window
    return info


def publish_settled_info(turn, agent) -> None:
    """Main's end-of-turn ``session.info`` (``session_workdir._emit_settled_session_info``) for a local
    viewer: the first turn builds the agent, so this is when the banner's ``▸ System Prompt`` row, the
    agent's tool list and provider first become known. Never breaks the turn.

    A ``model_override`` admission (``/model --once``, ``/moa``) built its agent on the one-turn
    route. That agent must not become the route Desktop, the TUI, and resume read. Drop it from
    the cache (released once this turn's running slot clears) and publish the model and provider
    of the policy route, both from one read of the profile."""
    if agent is None:
        return
    with contextlib.suppress(Exception):
        from gateway.session_cli_turn import cli_turn
        from gateway.session_contract import SessionRef
        from gateway.session_local import local_session_info
        from gateway.session_policy import policy_for_source
        authority, session_id, _generation = turn._approval_owner
        message_id = getattr(getattr(turn, "_ctx", None), "inbound_message_id", None)
        one_turn = bool(cli_turn(message_id).get("model_override"))
        live = None
        if one_turn:
            sessions = getattr(authority, "sessions", None)
            live = sessions.get(session_id) if hasattr(sessions, "get") else None
            evict = getattr(getattr(turn, "_runner", None), "_evict_cached_agent", None)
            if live is not None and callable(evict):
                try:
                    evict(live.route, release_after_turn=True)
                except Exception:
                    logger.debug("one-turn agent cache drop failed", exc_info=True)
        ref = SessionRef(authority.profile_id, session_id)
        info = {**agent_inventory(agent), **local_session_info(authority, ref)}
        if one_turn and live is not None:
            try:
                runner = getattr(authority, "runner", None) or turn._runner
                policy = policy_for_source(runner, live.source)
            except Exception:
                logger.debug("one-turn policy route unavailable", exc_info=True)
                policy = None
            if policy is not None:
                config, info["model"] = policy.effective(authority, secrets=False)
                section = config.get("model")
                provider = section.get("provider") if isinstance(section, dict) else None
                if provider:
                    info["provider"] = provider
        turn._publish_execution("session.info", info)
