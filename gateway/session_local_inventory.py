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
import hashlib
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


def _agent_inventory_key(agent):
    if agent is None:
        return None
    tools = getattr(agent, 'tools', None)
    tool_names = tuple(
        t['function']['name'] for t in tools
        if isinstance(t, dict) and isinstance(t.get('function'), dict) and 'name' in t['function']
    ) if isinstance(tools, (list, tuple)) else None
    compressor = getattr(agent, 'context_compressor', None)
    enabled = getattr(agent, 'enabled_toolsets', None)
    return (
        id(agent), tool_names, getattr(agent, '_cached_system_prompt', '') or '',
        getattr(agent, 'provider', None), getattr(agent, 'requested_provider', None),
        getattr(agent, 'base_url', None), getattr(agent, 'model', None),
        getattr(compressor, 'context_length', None) if compressor is not None else None,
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
            from agent.voice_turn_route import session_runtime_view
            info["provider"] = _session_provider(session_runtime_view(agent), config if policy is not None else None)
            info["tools"] = _grouped(getattr(agent, "tools", None))
            info["system_prompt"] = getattr(agent, "_cached_system_prompt", "") or ""
            compressor = getattr(agent, "context_compressor", None)
            if compressor is not None and getattr(compressor, "context_length", None):
                info["context_length"] = compressor.context_length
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
        from hermes_cli import __release_date__
        from hermes_cli.version_info import get_version_info
        info.update(version=get_version_info().base_version, release_date=__release_date__)
    info.update(volatile_inventory(cwd))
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


async def snapshot_info(authority, ref, *, live_reconnect: bool = False, resume: bool = False):
    """``local_session_info`` plus main's inventory, every read off the owner loop. The inventory is
    cached and single-flight (:func:`_cached_session_inventory`); a cache hit still overlays fresh
    :func:`volatile_inventory`. *live_reconnect*: a live same-epoch WS reconnect, which reuses the
    inventory for the longer reconnect window (#165070). *resume*: never wait on a rebuild when an
    expired inventory for the same key exists (#166279).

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
    inventory, from_cache = await _cached_session_inventory(authority, policy, agent, cwd, max_age_s=max_age_s,
                                                              serve_stale=resume)
    if from_cache:
        inventory.update(await asyncio.to_thread(volatile_inventory, cwd))
    if info.get('tool_count') is None:
        # A lazy session: the tools its first turn loads (the banner's own count).
        info['tool_count'] = sum(len(names) for names in (inventory.get('tools') or {}).values())
    if usage is not None:
        info['usage'] = usage
    result = {**inventory, **info}
    # After reading, if this snapshot did not deliver the live stream's current settled prompt
    # (evicted agent, empty prompt mid-refresh, or prompt changed concurrently), force the next
    # accepted settled ``session.info`` to include ``system_prompt``.
    snap_prompt = result.get('system_prompt')
    stream = live.event_stream
    with stream.lock:
        if not isinstance(snap_prompt, str) or not snap_prompt:
            stream.last_settled_prompt_digest = None
            stream.prompt_digest_generation += 1
        elif stream.last_settled_prompt_digest is not None:
            snap_digest = hashlib.blake2b(snap_prompt.encode('utf-8', errors='surrogatepass'), digest_size=16).digest()
            if snap_digest != stream.last_settled_prompt_digest:
                stream.last_settled_prompt_digest = None
                stream.prompt_digest_generation += 1
    return result


def agent_inventory(agent) -> dict:
    """The banner fields only a built agent knows (main's ``_session_info`` read them off it): the
    tools it loaded, its cached system prompt (the ``▸ System Prompt`` row), provider and context
    length. Cheap attribute reads, safe on the agent thread at turn end."""
    info: dict = {}
    with contextlib.suppress(Exception):
        from agent.voice_turn_route import session_runtime_view
        info["provider"] = _session_provider(session_runtime_view(agent))
    with contextlib.suppress(Exception):
        info["tools"] = _grouped(getattr(agent, "tools", None))
    info["system_prompt"] = getattr(agent, "_cached_system_prompt", "") or ""
    compressor = getattr(agent, "context_compressor", None)
    if compressor is not None and getattr(compressor, "context_length", None):
        info["context_length"] = compressor.context_length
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
        sessions = getattr(authority, "sessions", None)
        live = sessions.get(session_id) if hasattr(sessions, "get") else None
        if one_turn:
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
        stream = live.event_stream if live is not None else None
        # Omit unchanged ``system_prompt`` on repeat turn-end ``session.info`` frames (the prompt
        # is ~20-30 KB per turn; ``session.info`` is optional-key and merged by subscribers, and a
        # late joiner still gets it from ``snapshot_info`` while the cached agent is live). Reset
        # on ``one_turn`` (which evicts the cached agent) or non-string prompt values, and only
        # latch the digest when ``_publish_execution`` actually accepts the frame.
        next_digest: bytes | None = None
        digest_gen = 0
        if stream is not None:
            sp = info.get("system_prompt")
            if not one_turn and isinstance(sp, str) and sp:
                next_digest = hashlib.blake2b(sp.encode("utf-8", errors="surrogatepass"), digest_size=16).digest()
            with stream.lock:
                digest_gen = stream.prompt_digest_generation
                if next_digest is not None and stream.last_settled_prompt_digest == next_digest:
                    info.pop("system_prompt", None)
                published = turn._publish_execution("session.info", info)
                if published is not False and stream.prompt_digest_generation == digest_gen:
                    stream.last_settled_prompt_digest = next_digest
        else:
            turn._publish_execution("session.info", info)
