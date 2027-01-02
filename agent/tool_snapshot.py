"""Live-agent tool-list maintenance after MCP (re)discovery: refreshing an
AIAgent's tools/tool names, preserving the cached tools[] prefix across rebuilds,
and re-injecting post-build tools."""

import logging
import json
import sys
import threading
from collections import OrderedDict
from typing import Optional

from agent import agent_init_session, delegation_backends
from agent.subagents.peers import restore_peer_tool
from agent.memory_manager_tools import (
    memory_provider_tools_enabled,
    memory_provider_tools_exposed,
    memory_tool_name_reserved_by_registry,
    normalize_tool_schema,
    registry_reservation_sets,
)
from hermes_cli import left_core_migration, mcp_startup, plugins
from tools.toolsets import CLIENT_SURFACE_TOOLSETS
from tools.user_device.schema import apply_device_parameter, is_device_computer_use

logger = logging.getLogger("tools.mcp.client")

# Serializes in-place swaps of ``agent.tools`` / ``agent.valid_tool_names`` by
# the reload RPC, gateway reload and late-binding refresh thread; the run loop
# reads them during tool iteration and must never see a half-updated pair.
_agent_tools_lock = threading.Lock()

# (profile home, session id) -> (registry generation, toolset selection) of the tools[] this process last
# pinned for that session. A rebuild from the pin in the SAME process (agent-cache eviction, ``/model``, a
# fresh agent per turn) is the same conversation and gets the freeze test the between-turns refresh applies.
# Another process (``--resume`` there, a fresh worker) has no entry: its generation counter is unrelated, so
# it cannot tell a check_fn flip from a registration and appends as before. Bounded, oldest first.
_PINNED_SNAPSHOTS: "OrderedDict[tuple, tuple]" = OrderedDict()
_PINNED_SNAPSHOTS_MAX = 4096


def settle_tool_sources(agent) -> None:
    """Before an agent fixes its tools[]: everything that registers tools for this profile has run."""
    # A feature that left core (Home Assistant) is installed once per process before discovery, so its tools
    # are in this snapshot; outcomes wait for a turn someone sees (deliver_kept_startup_notices), maybe not ours.
    left_core_migration.recover_at_startup()
    # A multiplexed gateway may have switched HERMES_HOME since tools.schemas was imported;
    # make sure this profile's plugins are discovered before the tool snapshot.
    try:
        plugins.discover_plugins()
    except Exception:
        logger.warning("Plugin discovery failed during agent setup", exc_info=True)
    # A gateway serves before its MCP servers have connected.
    settle = getattr(mcp_startup, "settle_boot_mcp_discovery", None)
    if settle is None:  # a process from before an update holds the module without it
        ready, lacks = mcp_startup.wait_for_boot_mcp_discovery(lambda text: agent._emit_status(text)), []
    else:
        ready, lacks = settle(lambda text: agent._emit_status(text))
    if not ready:
        raise InterruptedError("the gateway stopped before this agent was ready")
    if lacks:
        agent._mcp_left_out = frozenset(lacks)
        # Said when the first turn starts: nothing can show it while the agent is being built.
        agent._mcp_left_out_notice = (f"No answer from MCP server {', '.join(lacks)}: this chat starts without its "
                                      "tools. /reload mcp or a new chat adds them.")


def _def_name(tool_def: dict) -> str:
    return (tool_def.get("function") or {}).get("name", "")


def _agent_tool_defs(agent) -> list:
    return list(getattr(agent, "tools", None) or [])


def _left_out_toolsets(agent) -> list[str]:
    """Toolsets of the MCP servers this chat started without (never connected before, no answer in time). They stay
    out of its tools[]: one that turns up mid-chat would change the cached prefix. ``/reload mcp`` adds them."""
    return [f"mcp-{name}" for name in sorted(getattr(agent, "_mcp_left_out", None) or ())]


def _down_mcp_tools(names) -> dict[str, str]:
    """``{tool: server}`` for those of *names* whose MCP server is down for now. An open chat keeps these tools: a call
    answers that the server is unreachable and wakes it, and tools[] does not move twice for one outage."""
    # Not imported: no MCP in this process, or a manager from before an update that cannot tell.
    lookup = getattr(sys.modules.get("tools.mcp.manager"), "lookup_parked_mcp_tool", None)
    return {name: server for name in names if (server := lookup(name))} if lookup else {}


def _tools_new_since_saved() -> set[str]:
    """What MCP servers have beyond the saved list an open chat may have started with: held out of its tools[]."""
    lookup = getattr(sys.modules.get("tools.mcp.manager"), "tools_new_since_saved", None)
    return lookup() if lookup else set()


def agent_tool_names(agent) -> list:
    """Names of ``agent.tools`` in wire order (unnamed entries skipped)."""
    return [name for name in map(_def_name, _agent_tool_defs(agent)) if name]


def _resolve_refresh_toolsets(agent, enabled_override, disabled_override):
    """Explicit reloads pass freshly-resolved toolsets (so a server just ENABLED in config is
    picked up) and the agent's selection is updated to match; automatic paths pass nothing
    and reuse the build-time selection."""
    enabled = getattr(agent, "enabled_toolsets", None)
    disabled = getattr(agent, "disabled_toolsets", None)
    if enabled_override is not None or disabled_override is not None:
        enabled = enabled_override if enabled_override is not None else enabled
        if disabled_override is not None:
            from agent.oneshot_footprint import agent_is_oneshot
            from tools.toolsets import session_disabled_toolsets
            agent._configured_disabled_toolsets = disabled_override
            disabled = session_disabled_toolsets(
                disabled_override, getattr(agent, "platform", None), oneshot=agent_is_oneshot(agent))
        agent.enabled_toolsets, agent.disabled_toolsets = enabled, disabled
    return enabled, disabled


def _tool_defs_content_changed(agent, new_defs: list) -> bool:
    """Byte-level diff of the serialized tool arrays (dynamic schemas change CONTENT under
    stable names); False if either side fails to serialize."""
    try:
        dump = lambda defs: json.dumps(defs, sort_keys=True, separators=(",", ":"), default=str)
        return dump(_agent_tool_defs(agent)) != dump(new_defs)
    except Exception:
        return False


def _drop_session_tools(agent, new_defs: list, new_names: set) -> tuple:
    # Drops only: runs after a merge, where a carried or pinned entry keeps the bytes already sent. The one-shot
    # schema variants (``tools.toolsets.agent_tool_surface``) shape fresh definitions, before any merge.
    from tools.toolsets import agent_tool_drops
    drops = agent_tool_drops(agent)
    if not drops:
        return new_defs, new_names
    return [entry for entry in new_defs if _def_name(entry) not in drops], new_names - drops


def _frozen_tool_names(registered: set) -> frozenset:
    """Names the tools[] freeze holds back: every name availability alone can bring into a build,
    the registered tools and the Tool Search bridge ``assemble_tool_defs`` adds once anything defers."""
    from session_rules.tool_call_entries import BRIDGE_TOOL_NAMES
    return frozenset(registered) | frozenset(BRIDGE_TOOL_NAMES)


def _publish_tool_snapshot(
    agent, new_defs: list, new_names: set, *, snapshot_generation: int, built_generation: int, selection: tuple,
    staged_engine_names: set, content_aware: bool, prefix_registered: Optional[set], built_backend: str,
    undo: Optional[dict], staged_memory_names: Optional[set] = None) -> tuple[set, bool]:
    """Single atomic read-diff-publish under ``_agent_tools_lock`` so ``added`` matches what
    was published and a stale (older-generation) rebuild can't overwrite a newer one. Returns
    the added names and whether the pin must be written: neither when nothing was published
    (unchanged, or a newer snapshot won)."""
    built_defs = new_defs
    with _agent_tools_lock:
        # A refresh that changes nothing, or loses to a newer snapshot, still settled on the one it found:
        # from here on an earlier refresh may no longer be undone.
        agent._tool_snapshot_owner = owner = object()
        # Tolerate an agent that never set the generation (or a non-int mock).
        published_gen = getattr(agent, "_tool_snapshot_generation", -1)
        published_gen = published_gen if isinstance(published_gen, int) else -1
        if snapshot_generation < published_gen:
            return set(), False  # a newer snapshot already won
        before = _tool_snapshot_state(agent)
        if prefix_registered is None:  # a rebuild takes every server that is there now
            agent._mcp_left_out, agent._mcp_left_out_notice = frozenset(), None
        current_defs = _agent_tool_defs(agent)
        current = {_def_name(t) for t in current_defs}
        if prefix_registered is not None:
            # Neither the registry (read after the build) nor the toolset selection moved since the last
            # snapshot: a name can only be new here because a check_fn flipped, and tools[] stays frozen
            # for that (#101367). A registration or a widened selection appends as before.
            recorded_selection = getattr(agent, "_tool_snapshot_selection", None)
            frozen = built_generation == published_gen and selection == recorded_selection
            held = _frozen_tool_names(prefix_registered) if frozen else _tools_new_since_saved()
            new_defs, new_names = _merge_preserving_prefix(current_defs, new_defs, prefix_registered, held)
        new_defs, new_names = _drop_session_tools(agent, new_defs, new_names)
        # Record the generation (the one read BEFORE the build: a registration that landed during it may
        # be missing from these definitions) and selection even when unchanged, so an in-flight older
        # caller can't clobber.
        agent._tool_snapshot_generation = max(published_gen, snapshot_generation)
        agent._tool_snapshot_selection = selection
        # Publish context-engine and memory-provider routing names atomically with the snapshot.
        # Under preserve_prefix, already-sent slots keep their prior schema bytes and owner.
        engine_names = getattr(agent, "_context_engine_tool_names", None)
        effective_engine = None
        if isinstance(engine_names, set):
            effective_engine = (
                ((engine_names & current & new_names) | (staged_engine_names & (new_names - current)))
                if prefix_registered is not None else (staged_engine_names & new_names)
            )
        memory_names = getattr(agent, "_memory_provider_tool_names", None) if staged_memory_names is not None else None
        effective_memory = None
        if isinstance(memory_names, set) and staged_memory_names is not None:
            effective_memory = (
                ((memory_names & current & new_names) | (staged_memory_names & (new_names - current)))
                if prefix_registered is not None else (staged_memory_names & new_names)
            )
        owner_changed = (
            (effective_engine is not None and effective_engine != engine_names)
            or (effective_memory is not None and effective_memory != memory_names)
        )
        # Same name set: nothing to publish, unless ownership changed or the caller is
        # content_aware (explicit reload, compaction) and the serialized schema bytes moved.
        changed = (
            new_names != current
            or owner_changed
            or (content_aware and _tool_defs_content_changed(agent, new_defs))
        )
        if changed:
            agent.tools = new_defs
            agent.valid_tool_names = new_names
            if effective_engine is not None and isinstance(engine_names, set):
                engine_names.clear()
                engine_names.update(effective_engine)
            if effective_memory is not None and isinstance(memory_names, set):
                memory_names.clear()
                memory_names.update(effective_memory)
        if prefix_registered is None:  # a rebuild: route on the backend its new delegate_task is from
            delegation_backends.adopt_built_backend(agent, built_defs, built_backend)
        after = _tool_snapshot_state(agent)
        if undo is not None:
            undo.update(owner=owner, before=before, after=after)
        # Two backends or two tool owners can build one schema: then only the owner moved, and it is pinned too.
        repin = changed or after.get("_delegation_backend") != before.get("_delegation_backend")
        return (new_names - current if changed else set()), repin


_TOOL_SNAPSHOT_FIELDS = (
    "tools", "valid_tool_names", "_tool_snapshot_generation", "_tool_snapshot_selection", "_delegation_backend",
    "_mcp_left_out",
)


def _tool_snapshot_state(agent) -> dict:
    """The published tool snapshot. Call with ``_agent_tools_lock`` held."""
    state = {name: vars(agent)[name] for name in _TOOL_SNAPSHOT_FIELDS if name in vars(agent)}
    engine_names = getattr(agent, "_context_engine_tool_names", None)
    state["engine_names"] = set(engine_names) if isinstance(engine_names, set) else None
    memory_names = getattr(agent, "_memory_provider_tool_names", None)
    state["memory_names"] = set(memory_names) if isinstance(memory_names, set) else None
    return state


def undo_tool_refresh(agent, undo: dict) -> None:
    """Take back the refresh that filled ``undo`` (its compaction did not commit). Nothing to do when it
    published nothing. Once another refresh has run, or any field it published has moved, the snapshot is no
    longer its own and stays. The refresh already pinned its tools, so the restored ones are pinned again."""
    if not undo:
        return
    before, after = undo["before"], undo["after"]
    with _agent_tools_lock:
        live = _tool_snapshot_state(agent)
        if (agent._tool_snapshot_owner is not undo["owner"] or live.get("tools") is not after.get("tools")
                or live != after):
            return
        for name in _TOOL_SNAPSHOT_FIELDS:
            if name in before:
                setattr(agent, name, before[name])
            else:
                vars(agent).pop(name, None)
        if before["engine_names"] is not None:
            agent._context_engine_tool_names.clear()
            agent._context_engine_tool_names.update(before["engine_names"])
        if before["memory_names"] is not None:
            agent._memory_provider_tool_names.clear()
            agent._memory_provider_tool_names.update(before["memory_names"])
    if (before.get("tools") is not after.get("tools")
            or before.get("_delegation_backend") != after.get("_delegation_backend")
            or before.get("memory_names") != after.get("memory_names")):
        persist_agent_tool_names(agent)


def refresh_agent_mcp_tools(
    agent, *, enabled_override=None, disabled_override=None, quiet_mode: bool = True,
    content_aware: bool = False, preserve_prefix: bool = False, undo: Optional[dict] = None) -> set:
    """Re-derive an already-built agent's tool snapshot from the live registry; returns the
    newly-added tool names (empty when unchanged). The agent snapshots ``agent.tools`` at build
    time, so servers that connect later (slow OAuth, ``/reload mcp``) are invisible until
    rebuilt. Shared by the TUI RPC, gateway reload, late-binding thread and between-turns
    refresh: respects the toolset filter, diffs by tool NAME (a count compare misses an
    equal-size swap) and, for ``content_aware`` callers, by serialized schema bytes, re-injects the memory-provider / context-engine tools ``agent_init``
    appends after ``get_tool_definitions`` plus guarded session capabilities, and publishes
    ``(tools, valid_tool_names)`` together.

    ``preserve_prefix``: for rebuilds inside a live conversation the tool array is a cached
    request prefix and any moved byte re-prefills the whole history — existing tools keep their
    slot and the schema bytes already sent (a refreshed description is rendered ahead of the
    conversation), a still-registered tool whose ``check_fn`` merely flapped is carried forward
    (``check_fn`` gates exposure, never invocation), and so is a tool of an MCP server that is down for
    now; any other deregistered tool is dropped, new tools append at the tail, unless neither the
    registry generation nor the toolset selection moved since the last snapshot: then only a
    ``check_fn`` flip can bring a name in, and tools[] stays frozen for it (bridge tools included).
    The caller owns the prompt-cache contract.

    With ``preserve_prefix`` off (explicit ``/reload mcp``, and a rebuild before the
    first turn) a same-name schema change is published. The caller has already
    accepted the cache break, or nothing has been cached yet.

    ``undo``: an empty dict, filled for ``undo_tool_refresh`` if this refresh published."""
    from tools.schemas import get_tool_definitions
    from tools.registry import registry
    from tools.toolsets import agent_tool_surface, tool_selection_key
    enabled, disabled = _resolve_refresh_toolsets(agent, enabled_override, disabled_override)
    # Generation captured BEFORE the slow get_tool_definitions call (a slower caller holding an
    # OLDER set must not clobber a newer one); definitions computed OUTSIDE the lock.
    snapshot_generation = registry._generation
    built_backend = delegation_backends.saved_backend()
    left_out = _left_out_toolsets(agent) if preserve_prefix else []
    new_defs = agent_tool_surface(agent, list(get_tool_definitions(
        enabled_toolsets=enabled, disabled_toolsets=[*(disabled or ()), *left_out] if left_out else disabled,
        quiet_mode=quiet_mode) or []))
    new_names = {_def_name(t) for t in new_defs}
    # Post-build families re-appended on LOCALS only; live attributes untouched until publish.
    staged_engine_names, staged_memory_names = _reinject_post_build_tools(agent, new_defs, new_names)
    _reinject_authorized_dynamic_tools(agent, new_defs, new_names)
    # Registry membership is read OUTSIDE ``_agent_tools_lock``: taking ``registry._lock``
    # under the tools lock would be the first nesting of the two.
    prefix_registered: Optional[set] = None
    if preserve_prefix:
        try:
            prefix_registered = {entry.name for entry in registry.get_all_entries()}
            prefix_registered |= _down_mcp_tools(set(agent_tool_names(agent)) - prefix_registered).keys()
        except Exception:
            pass  # fail open to the plain rebuild
    else:
        # Explicit reload and pre-first-turn rebuild. A same-name description
        # change has to publish; between-turns refresh keeps preserve_prefix.
        content_aware = True
    # Read after the build and the membership read: a registration that landed meanwhile counts as one.
    built_generation = registry._generation
    added, repin = _publish_tool_snapshot(
        agent, new_defs, new_names, snapshot_generation=snapshot_generation, built_generation=built_generation,
        selection=tool_selection_key(enabled, disabled), staged_engine_names=staged_engine_names,
        staged_memory_names=staged_memory_names,
        content_aware=content_aware, prefix_registered=prefix_registered, built_backend=built_backend, undo=undo)
    if repin:
        persist_agent_tool_names(agent)  # so a rebuild after agent-cache eviction restores this order
    return added


def reprobe_tool_availability() -> None:
    """Explicit ``/reload mcp`` hatch out of the tools[] freeze: drop the ``check_fn`` verdict
    cache AND the ``get_tool_definitions`` memo (keyed on registry generation, so it would
    otherwise replay the stale verdicts)."""
    from tools.schemas import _clear_tool_defs_cache
    from tools.registry import invalidate_check_fn_cache
    invalidate_check_fn_cache()
    _clear_tool_defs_cache()


def tool_pin_version() -> str:
    """The code identity a tools[] pin was built by (checkout/build sha, else the release version).
    Cached per process: an updated checkout only reaches a process through a restart."""
    from hermes_cli import __version__
    from hermes_cli.build_info import get_code_identity
    identity = get_code_identity()
    return identity.get("sha") or identity.get("version") or __version__


def persist_agent_tool_names(agent) -> None:
    """Best-effort: write ``agent.tools`` to the session row (freeze pin). One thread writes an agent's pin at
    a time, so an older pin never lands on a newer one. A caller that finds a write in flight leaves its pin to
    that writer, which writes again with what is live by then, and does not wait for the store."""
    with _agent_tools_lock:
        if vars(agent).get("_tool_pin_write"):
            agent._tool_pin_write = "again"
            return
        agent._tool_pin_write = "writing"
    try:
        while True:
            _write_tool_pin(agent)
            with _agent_tools_lock:
                if agent._tool_pin_write != "again":
                    agent._tool_pin_write = None
                    return
                agent._tool_pin_write = "writing"
    except BaseException:
        with _agent_tools_lock:
            agent._tool_pin_write = None
        raise


def _write_tool_pin(agent) -> None:
    """Write the live snapshot through the agent's storage interface, else through its store. The full
    definitions, keyed by the code that built them: another process or surface derives different bytes."""

    db = getattr(agent, "_session_db", None)
    if not db or not getattr(agent, "session_id", None):
        return
    try:
        version = tool_pin_version()
        with _agent_tools_lock:
            session_id = agent.session_id
            pin = {"version": version, "tools": _agent_tool_defs(agent)}
            backend = getattr(agent, "_delegation_backend", None)
            try:
                mem_claimed = agent._memory_provider_tool_names
            except AttributeError:
                mem_claimed = None
            mem_pin = sorted(mem_claimed) if isinstance(mem_claimed, (set, frozenset)) else None
            if left_out := getattr(agent, "_mcp_left_out", None):
                pin["mcp_left_out"] = sorted(left_out)
            built_against = (getattr(agent, "_tool_snapshot_generation", None),
                             getattr(agent, "_tool_snapshot_selection", None))
        if isinstance(backend, str) and backend:
            pin["delegation_backend"] = backend  # what its delegate_task was built from: the session routes on it
        if mem_pin is not None:
            pin["memory_provider_tool_names"] = mem_pin
        if (store := agent_init_session.agent_interface(agent)) is not None:
            store.sessions.update_tool_pin(session_id, pin)
        else:
            db.update_session_tool_names(session_id, pin)
    except Exception:
        logger.debug("tool_names persist skipped", exc_info=True)
        return
    _record_pinned_snapshot(session_id, *built_against)


def _pinned_snapshot_key(session_id) -> tuple:
    from hermes_constants import hermes_home_key
    return hermes_home_key(), str(session_id)


def _record_pinned_snapshot(session_id, generation, selection) -> None:
    """Remember what the pin just written was built against (see ``_PINNED_SNAPSHOTS``)."""
    key = _pinned_snapshot_key(session_id)
    with _agent_tools_lock:
        _PINNED_SNAPSHOTS.pop(key, None)
        if isinstance(generation, int) and isinstance(selection, tuple):
            _PINNED_SNAPSHOTS[key] = (generation, selection)
            while len(_PINNED_SNAPSHOTS) > _PINNED_SNAPSHOTS_MAX:
                _PINNED_SNAPSHOTS.popitem(last=False)


def _without_surface(against: Optional[tuple]) -> Optional[tuple]:
    """A (generation, ``tool_selection_key``) pair with the Desktop's own toolsets left out."""
    if against is None or against[1] is None or against[1][0] is None:
        return against
    generation, (enabled, disabled) = against
    return generation, (enabled - CLIENT_SURFACE_TOOLSETS, disabled)


def _pin_restore_held(agent, registered: set) -> tuple[bool, frozenset]:
    """(pinned here, held) for a restore from this session's pin: whether this process wrote the pin (the
    rebuild is the same conversation), and the names it holds back: those the freeze holds when neither the
    registry nor the agent's toolset selection has moved since."""
    from tools.registry import registry
    session_id = getattr(agent, "session_id", None)
    if not session_id:
        return False, frozenset()
    with _agent_tools_lock:
        pinned_against = _PINNED_SNAPSHOTS.get(_pinned_snapshot_key(session_id))
    built_against = (registry._generation, getattr(agent, "_tool_snapshot_selection", None))
    if _desktop_joined(agent):  # joining is not a new selection: a tool whose check_fn flips meanwhile stays out too
        pinned_against, built_against = _without_surface(pinned_against), _without_surface(built_against)
    if pinned_against != built_against:
        return pinned_against is not None, frozenset()
    return True, _frozen_tool_names(registered)


def _desktop_joined(agent) -> bool:
    """Whether the Desktop answers this turn of a chat another interface created
    (``gateway.session_policy.turn_surface_toolsets``)."""
    return getattr(agent, "platform", None) != "desktop" and "desktop_ui" in (
        getattr(agent, "enabled_toolsets", None) or ())


def joined_surface_names(agent) -> set:
    """Names this build has only because the Desktop joined the chat: its tools that Tool Search leaves in
    tools[], and the bridge itself when nothing else defers. A restore holds them back until the next
    compaction, which rebuilds tools[]."""
    if not _desktop_joined(agent):
        return set()
    # health: allow PLC0415 -- importing it loads every tool; at module top every importer of this module would
    from tools.schemas import get_tool_definitions
    enabled = agent.enabled_toolsets
    own, joined = ({_def_name(t) for t in get_tool_definitions(
        enabled_toolsets=toolsets, disabled_toolsets=getattr(agent, "disabled_toolsets", None), quiet_mode=True)}
        for toolsets in ([t for t in enabled if t not in CLIENT_SURFACE_TOOLSETS], enabled))
    return joined - own


def _config_permitted_names(agent) -> set:
    """Tool names this agent's toolset selection allows before ``check_fn``: all a pin may carry
    forward. A client-surface toolset counts as allowed (only its client can add it, so its absence
    here is no config choice); ``disabled_toolsets`` still strips it."""
    from agent.oneshot_footprint import ONESHOT_DISABLED_TOOLSETS, agent_is_oneshot
    from tools.toolsets import _select_tool_names
    enabled = getattr(agent, "enabled_toolsets", None)
    if enabled is not None:
        enabled = [*enabled, *CLIENT_SURFACE_TOOLSETS]
    disabled = getattr(agent, "disabled_toolsets", None)
    if disabled and agent_is_oneshot(agent):  # the one-shot gate is no config choice either: a pinned clarify stays,
        configured = set(getattr(agent, "_configured_disabled_toolsets", None) or ())  # unless config disables it
        disabled = [name for name in disabled if name not in ONESHOT_DISABLED_TOOLSETS or name in configured]
    return _select_tool_names(enabled, disabled, True)


def _drop_gated_carried_tools(merged: list, carried: set) -> list:
    """A carried tool also passes the session-level schema gates the fresh build applied
    (``browser_exec`` needs ``terminal`` in the same array), judged on the merged array."""
    from tools.schemas import _DYNAMIC_SCHEMA_REWRITERS
    available = {_def_name(t) for t in merged}
    return [t for t in merged if _def_name(t) not in carried or _def_name(t) not in _DYNAMIC_SCHEMA_REWRITERS
            or _DYNAMIC_SCHEMA_REWRITERS[_def_name(t)](t, available) is not None]


def _pinned_tool_defs(saved, fresh, keep_bytes=False) -> tuple:
    """(pinned, same_code, definitions) for a tools[] pin, either shape: a pin from the SAME code keeps
    its bytes; otherwise (``hermes update``, a legacy name list) each tool takes this process's
    definition (``fresh``, else its registry schema)."""
    pinned, version = (saved.get("tools") or [], saved.get("version")) if isinstance(saved, dict) else (saved, None)
    if not isinstance(pinned, list):
        return [], False, []
    from tools.registry import registry
    same_code = version is not None and version == tool_pin_version()

    def _pinned_def(item):
        name = item if isinstance(item, str) else _def_name(item) if isinstance(item, dict) else None
        if isinstance(item, dict) and (same_code or keep_bytes):
            return item
        if name in fresh:
            return fresh[name]
        entry = registry.get_entry(name) if name else None
        return {"type": "function", "function": {**entry.schema, "name": entry.name}} if entry else None

    return pinned, same_code, [d for d in map(_pinned_def, pinned) if d]


def _refresh_name_dependent_defs(merged: list, dropped: set, fresh: dict) -> list:
    """A restore that drops a pinned tool has already moved tools[] (the cached prefix is broken
    there), so a surviving tool whose ``_DYNAMIC_SCHEMA_REWRITERS`` entry derives its text from the
    other tool names takes this build's definition: pinned bytes would still name what was dropped
    (execute_code's sandbox list, delegate_task's sibling line). A carried survivor this process did
    not build is rewritten from its registry schema against the final names. Nothing dropped: bytes untouched."""
    if not dropped:
        return merged
    from tools.schemas import _DYNAMIC_SCHEMA_REWRITERS
    from tools.registry import registry
    from tools.schema_sanitizer import sanitize_tool_schemas
    available = {_def_name(t) for t in merged}

    def _current(tool):
        name = _def_name(tool)
        rewrite = _DYNAMIC_SCHEMA_REWRITERS.get(name)
        if rewrite is None or name in fresh:
            return fresh.get(name, tool)
        entry = registry.definition_for(name)  # the build's steps short of check_fn: overrides, rewrite, sanitize
        rebuilt = rewrite(entry, available) if entry else None
        # None only for a gated tool, which _drop_gated_carried_tools already removed
        return sanitize_tool_schemas([rebuilt])[0] if rebuilt else tool

    return [_current(t) for t in merged]


def pinned_tool_defs(saved) -> list:
    """``saved``'s tool definitions as a fresh agent restores them, for an estimate with no agent built:
    pinned definitions keep their bytes, a legacy name list takes each tool's current registry schema."""
    # With no agent built yet (gateway warm-up off, failed or still running), nothing has run tool
    # discovery, so the registry would resolve no legacy name.
    # health: allow PLC0415 -- importing it loads every tool; at module top every importer of this module would
    import tools.schemas
    return _pinned_tool_defs(saved, {}, keep_bytes=True)[2]


def _reconcile_restored_memory_ownership(
    agent, saved, *, same_code: bool, merged: list, pinned_names: set, fresh: dict, registered_names: set,
) -> tuple[list, set, set, Optional[set]]:
    """Align restored tool schemas with their live execution owners (called outside ``_agent_tools_lock``).

    Returns ``(reconciled_defs, reconciled_names, reconciled_mem, saved_mem)``.
    """
    try:
        fresh_mem_raw = agent._memory_provider_tool_names
    except AttributeError:
        fresh_mem_raw = None
    fresh_mem = set(fresh_mem_raw) if isinstance(fresh_mem_raw, (set, frozenset)) else set()
    saved_mem_raw = saved.get("memory_provider_tool_names") if isinstance(saved, dict) else None
    saved_mem = {n for n in saved_mem_raw if isinstance(n, str)} if isinstance(saved_mem_raw, list) else None

    if not same_code:
        merged_names = {_def_name(t) for t in merged}
        return merged, merged_names, fresh_mem & merged_names, saved_mem

    try:
        mem_mgr = agent._memory_manager
    except AttributeError:
        mem_mgr = None
    mem_exposed = memory_provider_tools_exposed(agent) if mem_mgr is not None else False
    live_mem_schemas: dict[str, dict] = {}
    if saved_mem is None and mem_exposed and mem_mgr is not None:
        try:
            raw_schemas = mem_mgr.get_all_tool_schemas()
        except Exception:
            logger.debug("Memory-provider schema read skipped during pin restore", exc_info=True)
            raw_schemas = ()
        for raw in raw_schemas or ():
            norm = normalize_tool_schema(raw)
            if norm is not None:
                live_mem_schemas[norm["name"]] = {"type": "function", "function": norm}

    def _mem_has_live(tool_name: str) -> bool:
        if not (mem_exposed and mem_mgr is not None):
            return False
        try:
            return bool(mem_mgr.has_tool(tool_name))
        except Exception:
            logger.debug("Memory-provider availability check skipped during pin restore", exc_info=True)
            return False

    reconciled_defs: list = []
    reconciled_mem: set = set()
    for tool_def in merged:
        name = _def_name(tool_def)
        if name not in pinned_names:
            reconciled_defs.append(tool_def)
            if name in fresh_mem:
                reconciled_mem.add(name)
            continue
        if saved_mem is not None:
            pinned_is_mem = name in saved_mem
        else:
            live_schema = live_mem_schemas.get(name)
            pinned_is_mem = (
                (live_schema is not None and tool_def == live_schema)
                or (name not in registered_names and name in fresh_mem)
            )
        if pinned_is_mem:
            if _mem_has_live(name):
                reconciled_defs.append(tool_def)
                reconciled_mem.add(name)
            elif name in fresh and name not in fresh_mem:
                # Dead memory pin, live registry owner: advertise the live registry schema.
                reconciled_defs.append(fresh[name])
            # Else: memory owner gone and no live replacement; drop the unavailable binding.
        else:
            if name in registered_names or name not in fresh_mem:
                reconciled_defs.append(tool_def)
            elif _mem_has_live(name) and name in fresh:
                # Registry tool gone, fresh agent built live memory tool: match schema and owner.
                reconciled_defs.append(fresh[name])
                reconciled_mem.add(name)
    return reconciled_defs, {_def_name(t) for t in reconciled_defs}, reconciled_mem, saved_mem


def restore_agent_tool_prefix(agent, saved) -> bool:
    """Fold a freshly built agent's ``tools`` onto the session's pin; True if changed.
    A fresh AIAgent (gateway cache eviction, ``--resume`` in a new process, a surface hop) has no
    predecessor to preserve, so the pin stands in. Pinned by the SAME code, a tool still available
    here keeps its pinned BYTES, whatever this process derives for it (tool_search's per-surface
    catalog, per-surface dynamic parameters, the ``-q`` footprint): tools[] heads every request.
    Pinned by other code (``hermes update``, a legacy name list) a tool's contract may have moved,
    so each takes its current definition. A pinned tool this process did not build is carried
    only while its toolset config allows it here; deregistered tools drop (not those of an MCP server
    that is down for now), new tools append. In the
    process that wrote the pin a pinned Tool Search bridge tool keeps its slot (it is synthesized, never
    registered, exactly as the between-turns refresh keeps it) and a tool new only because its ``check_fn``
    flipped stays out (``_pin_restore_held``), and in any process so does one the Desktop adds by joining
    (``joined_surface_names``)."""
    pinned, same_code, pinned_defs = _pinned_tool_defs(saved, {_def_name(t): t for t in _agent_tool_defs(agent)})
    saved_left_out = set(saved.get("mcp_left_out") or ()) if isinstance(saved, dict) else set()
    if not pinned and not saved_left_out and not (same_code and _desktop_joined(agent)):  # a chat pinned with no tools keeps none there
        return False
    from tools.registry import registry
    fresh_defs = _agent_tool_defs(agent)
    fresh = {_def_name(t): t for t in fresh_defs}
    registered_names = {entry.name for entry in registry.get_all_entries()}
    down = _down_mcp_tools({_def_name(d) for d in pinned_defs} - registered_names)
    registered_names |= down.keys()
    # Desktop can attach or detach without changing the registry or toolset selection.
    # Follow the fresh surface for device-backed computer_use in both directions.
    carried = {_def_name(d) for d in pinned_defs if _def_name(d) not in fresh
               and _def_name(d) in registered_names and not is_device_computer_use(d)}
    parked = carried & down.keys()
    carried &= _config_permitted_names(agent) if carried else set()
    if parked:
        from tools.toolsets import is_parked_mcp_tool_selected  # health: allow PLC0415 -- new in an update: old workers
        carried |= {name for name in parked if is_parked_mcp_tool_selected(
            name, down[name], getattr(agent, "enabled_toolsets", None), getattr(agent, "disabled_toolsets", None))}
    pinned_here, held = _pin_restore_held(agent, registered_names)
    held |= _tools_new_since_saved()
    if same_code:
        held |= joined_surface_names(agent)
    left_out = saved_left_out | set(getattr(agent, "_mcp_left_out", None) or ())
    if left_out:
        agent._mcp_left_out = frozenset(left_out)
        held |= {name for toolset in _left_out_toolsets(agent) for name in registry.get_tool_names_for_toolset(toolset)}
        if (bridge := _frozen_tool_names(set())) & fresh.keys():  # nor the Tool Search bridge, if they alone need it
            from tools.schemas import get_tool_definitions  # health: allow PLC0415 -- as in refresh_agent_mcp_tools
            held |= bridge - {_def_name(t) for t in get_tool_definitions(
                enabled_toolsets=getattr(agent, "enabled_toolsets", None), quiet_mode=True,
                disabled_toolsets=[*(getattr(agent, "disabled_toolsets", None) or ()), *_left_out_toolsets(agent)])}
    if pinned_here:  # same conversation: the synthesized bridge keeps its slot, as in _merge_preserving_prefix
        from session_rules.tool_call_entries import BRIDGE_TOOL_NAMES
        carried |= {_def_name(d) for d in pinned_defs if _def_name(d) in BRIDGE_TOOL_NAMES}
    merged = [d for d in pinned_defs if _def_name(d) in fresh or _def_name(d) in carried]
    pinned_names = {_def_name(d) for d in merged}
    merged.extend(t for t in fresh_defs if _def_name(t) not in pinned_names
                  and (_def_name(t) not in held or is_device_computer_use(t)))
    merged = _drop_gated_carried_tools(merged, carried)
    merged_names = {_def_name(t) for t in merged}
    _reinject_authorized_dynamic_tools(agent, merged, merged_names)
    merged, merged_names = _drop_session_tools(agent, merged, merged_names)
    merged = _refresh_name_dependent_defs(merged, {_def_name(d) for d in pinned_defs} - merged_names, fresh)
    # A pin keeps its bytes, except the ``device`` parameter, which follows the device this agent was built for.
    merged = apply_device_parameter(agent, merged)
    merged, merged_names, reconciled_mem, saved_mem = _reconcile_restored_memory_ownership(
        agent, saved, same_code=same_code, merged=merged, pinned_names=pinned_names,
        fresh=fresh, registered_names=registered_names,
    )
    changed = merged != fresh_defs
    with _agent_tools_lock:
        if changed:
            agent.tools = merged
            agent.valid_tool_names = merged_names
            _eng = getattr(agent, "_context_engine_tool_names", None)
            if isinstance(_eng, set):
                _eng &= merged_names
        _mem = getattr(agent, "_memory_provider_tool_names", None)
        if isinstance(_mem, set):
            _mem.clear()
            _mem.update(reconciled_mem)
    if isinstance(saved, dict) and saved.get("delegation_backend"):
        delegation_backends.adopt_built_backend(agent, pinned, saved["delegation_backend"])
    from tools.delegate_task_tool import adopt_session_delegation_mode
    adopt_session_delegation_mode(agent)  # the restored delegate_task decides joined vs background from here on
    if not same_code or merged != list(pinned) or left_out != saved_left_out or (saved_mem is not None and saved_mem != reconciled_mem):
        persist_agent_tool_names(agent)
    return changed


def _merge_preserving_prefix(current_defs: list, new_defs: list, registered_names: set,
                             held: frozenset | set = frozenset()) -> tuple[list, set]:
    """Fold a fresh tool snapshot into a live one without moving existing bytes. Ordered by
    ``current_defs`` (the cached request prefix): a name already sent keeps its slot and the
    schema bytes already sent; a name only in the live list is kept if still registered
    (``check_fn`` flapped), else dropped; a name only in the fresh list is appended at the tail
    unless it is in ``held`` (a name that can only be new because a ``check_fn`` flipped).

    A refreshed schema is not substituted in place. Tool JSON is rendered ahead of the
    conversation, so one changed description means the next prompt no longer starts with the
    previous one and a local prefix cache reads the whole prompt again. An explicit reload
    (``preserve_prefix`` off) still takes the fresh schemas.

    The carried entry freezes the whole schema (description and parameters), not just prose: if a
    server changes a live tool's input schema under the same name, the model keeps calling with
    the old shape and the server rejects those calls until ``/reload mcp`` or compaction.

    The bridge tools are synthesized by ``assemble_tool_defs``, never registered, and a fresh
    snapshot omits them when the deferred set shrinks under the activation threshold: they
    keep their slot regardless (search reads the live catalog at dispatch)."""
    from session_rules.tool_call_entries import BRIDGE_TOOL_NAMES
    fresh = {_def_name(entry): entry for entry in new_defs if _def_name(entry)}
    merged = []
    for entry in current_defs:
        name = _def_name(entry)
        replacement = fresh.pop(name, None)
        if replacement is not None or name in BRIDGE_TOOL_NAMES or (name and name in registered_names):
            merged.append(entry)
    merged.extend(entry for name, entry in fresh.items() if name not in held)
    return merged, {_def_name(t) for t in merged}


def _reinject_authorized_dynamic_tools(agent, tools_list: list, name_set: set) -> None:
    """``message_agent`` is injected by an auth gate, never registered, so a registry-derived
    rebuild drops it. Scrub any stale copy from the STAGED pair and re-add it only when the live
    gate re-authorizes, so the publisher exposes a coherent ``(tools, valid_tool_names)``. A batch
    child's ``message_peer`` is restored the same way."""
    from tools.message_agent_tool import MESSAGE_AGENT_TOOL_NAME, message_agent_authorized, message_agent_tool_schema

    tools_list[:] = [entry for entry in tools_list if _def_name(entry) != MESSAGE_AGENT_TOOL_NAME]
    name_set.discard(MESSAGE_AGENT_TOOL_NAME)
    if message_agent_authorized(agent):
        tools_list.append(message_agent_tool_schema())
        name_set.add(MESSAGE_AGENT_TOOL_NAME)
    restore_peer_tool(agent, tools_list, name_set)


def _reinject_post_build_tools(agent, tools_list: list, name_set: set) -> tuple[set, set]:
    """Append memory-provider and context-engine tools onto the caller's staged ``tools_list``
    / ``name_set`` (never the live agent attributes), mirroring ``agent_init``'s post-build
    injection. Idempotent and fail-soft. Returns ``(staged_engine_names, staged_memory_names)``
    appended by THIS rebuild: a name already owned by a registry/plugin tool is not claimed,
    matching agent_init."""
    def _add(schema) -> bool:
        name = schema.get("name", "") if isinstance(schema, dict) else ""
        if not name or name in name_set:
            return False
        tools_list.append({"type": "function", "function": schema})
        name_set.add(name)
        return True

    def _schema_getter(attr: str, method: str):
        getter = getattr(getattr(agent, attr, None) or None, method, None)
        return getter if callable(getter) else None

    enabled = getattr(agent, "enabled_toolsets", None)
    disabled = getattr(agent, "disabled_toolsets", None)
    staged_memory_names: set = set()
    try:
        get_mem_schemas = _schema_getter("_memory_manager", "get_all_tool_schemas")
        if get_mem_schemas is not None:
            if memory_provider_tools_enabled(enabled, disabled, memory_tool_present="memory" in name_set):
                mem_mgr = agent._memory_manager
                selected_names, disabled_names, all_disabled = registry_reservation_sets(enabled, disabled)
                for raw_schema in get_mem_schemas():
                    schema = normalize_tool_schema(raw_schema)
                    if (
                        schema is not None
                        and not memory_tool_name_reserved_by_registry(
                            schema["name"],
                            mem_mgr,
                            selected_names=selected_names,
                            disabled_names=disabled_names,
                            all_disabled=all_disabled,
                        )
                        and _add(schema)
                    ):
                        staged_memory_names.add(schema["name"])
    except Exception:
        logger.debug("Memory-provider tool re-injection skipped", exc_info=True)

    # The `context_engine` toolset is intentionally empty, so lcm_* tools exist only via this
    # append. Honor the enabled_toolsets gate agent_init uses, or a restricted-toolset platform
    # would re-leak tools the build excluded.
    # See #5544.
    staged_engine_names: set = set()
    try:
        get_schemas = _schema_getter("context_compressor", "get_tool_schemas")
        if (enabled is None or "context_engine" in enabled) and get_schemas is not None:
            # Claim the routing name only when WE appended the schema.
            staged_engine_names.update(s["name"] for s in get_schemas() if _add(s))
    except Exception:
        logger.debug("Context-engine tool re-injection skipped", exc_info=True)
    return staged_engine_names, staged_memory_names
