"""Child toolset resolution for delegate_task: what a child may and may never use."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

from tools.toolsets import (
    RETIRED_CORE_BUNDLES, TOOLSET_SESSION_PLATFORMS, TOOLSETS, _get_plugin_toolset_names, get_toolset,
    get_toolset_names, resolve_toolset,
)
from agent.subagents.config import _get_inherit_mcp_toolsets, _get_shared_board

logger = logging.getLogger("agent.subagents.spawn")  # log-record parity with the origin module

# Tools that children must never have access to
DELEGATE_BLOCKED_TOOLS = frozenset(
    [
        "delegate_task",  # no recursive delegation
        "clarify",  # no user interaction
        "memory",  # no writes to shared MEMORY.md
        "send_message",  # no cross-platform side effects
        "cronjob_manage",  # no scheduling more work in the parent's name
        "desktop_project",  # the commanding session decides its own working directory
    ]
)
DEFAULT_TOOLSETS = ["terminal", "file", "web"]

def _is_mcp_toolset_name(name: str) -> bool:
    """Return True for canonical MCP toolsets and their registered aliases."""
    if not name:
        return False
    if str(name).startswith("mcp-"):
        return True
    try:
        from tools.registry import registry
        target = registry.get_toolset_alias_target(str(name))
    except Exception:
        target = None
    return bool(target and str(target).startswith("mcp-"))

def _expand_parent_toolsets(parent_toolsets: set) -> set:
    """Add every toolset whose tools are a subset of the parent's tools: a parent on a composite like ``hermes-cli``
    must still let a child request ``web``/``terminal``; bare name intersection would reject them. Both sides use
    the RESOLVED static surface: a composite's ``includes`` (``debugging`` -> ``web``/``file``, ``safe``) are tools
    the parent genuinely holds, and the child never gains a tool the parent lacks."""
    # A ``hermes-<platform>`` bundle of a platform that left core is in no listing but still resolves for a saved
    # selection (``get_toolset``, read once so a plugin reload cannot drop it mid-way): the parent holds its tools
    # and its ``includes``. An MCP alias named ``hermes-*`` is not one and never counts toward a built-in toolset.
    left_core = [spec for name in parent_toolsets if name not in TOOLSETS and name.startswith("hermes-")
                 and not _is_mcp_toolset_name(name) and (spec := get_toolset(name)) is not None]
    parent_tool_names = {
        t for ts_name in parent_toolsets if ts_name in TOOLSETS for t in resolve_toolset(ts_name, include_registry=False)
    } | {t for spec in left_core for t in spec["tools"]} | {
        t for spec in left_core for part in spec["includes"] for t in resolve_toolset(part)}
    expanded = set(parent_toolsets) | {part for spec in left_core for part in spec["includes"]}
    if parent_tool_names:
        expanded.update(
            # A retired ``hermes-<platform>`` bundle counts like a built-in one: on main it was in TOOLSETS.
            ts_name for ts_name in (*TOOLSETS, *RETIRED_CORE_BUNDLES)
            if ts_name not in expanded
            and (resolved := resolve_toolset(ts_name, include_registry=False))
            and set(resolved).issubset(parent_tool_names)
        )
    return expanded

def _strip_blocked_tools(toolsets: list[str]) -> list[str]:
    """Remove toolsets whose tools are ALL blocked (derived from DELEGATE_BLOCKED_TOOLS so the two can't drift) plus
    composite toolsets children must never get (``delegation``, ``kanban``)."""
    blocked_toolset_names = {"delegation", "kanban"} | {
        name
        for name in TOOLSETS
        if (resolved_tools := resolve_toolset(name, include_registry=False))
        and all(tool in DELEGATE_BLOCKED_TOOLS for tool in resolved_tools)
    }
    return [t for t in toolsets if t not in blocked_toolset_names]

def _blocked_toolsets_for_role(role: str) -> list[str]:
    """One-tool deny toolsets for the role; passed as ``disabled_toolsets`` so
    blocked names inside mixed bundles are subtracted AFTER composite expansion."""
    blocked_names = set(DELEGATE_BLOCKED_TOOLS)
    if role == "orchestrator":
        blocked_names.discard("delegate_task")
    return sorted(
        name for name, defn in TOOLSETS.items() if defn.get("tools") and set(defn.get("tools", ())).issubset(blocked_names)
    )

def _expand_wildcards(toolsets: list[str]) -> list[str]:
    """``all``/``*`` as the toolsets they stand for (the rule of ``resolve_toolset``)."""
    if not {"all", "*"} & set(toolsets):
        return toolsets
    named = [name for name in toolsets if name not in {"all", "*"}]
    return list(dict.fromkeys(named + [name for name in get_toolset_names() if name not in TOOLSET_SESSION_PLATFORMS]))


def _other_mcp_spelling(name: str) -> Optional[str]:
    """The other name that selects nothing beyond *name*'s MCP server, if there is one. A server may share its bare
    name with a built-in or plugin toolset: ``file`` then covers ``mcp-file``, but never the reverse."""
    plugin_toolsets = _get_plugin_toolset_names()
    if not name.startswith("mcp-"):
        return None if name in plugin_toolsets else f"mcp-{name}"
    bare = name.removeprefix("mcp-")
    return None if bare in plugin_toolsets or get_toolset(bare, include_registry=False) else bare


@dataclass(frozen=True)
class ProfileToolLimits:
    """What a routed profile's own config lets its child use. ``toolsets`` is None when the profile never saved a
    tool list (no cap beyond the parent's); ``disabled`` is its ``agent.disabled_toolsets``."""

    toolsets: Optional[list[str]]
    disabled: list[str]

    @property
    def may_delegate(self) -> bool:
        return "delegation" not in self.disabled and (self.toolsets is None or "delegation" in self.toolsets)

    def narrow(self, child_toolsets: list[str]) -> list[str]:
        """The part of *child_toolsets* the profile has too, whichever side holds the wider bundle."""
        if self.toolsets is None:
            return child_toolsets

        def covered_by(toolsets: list[str]) -> set[str]:
            return _expand_parent_toolsets(set(toolsets)) | {
                other for name in toolsets if (other := _other_mcp_spelling(name))}
        child, profile = _expand_wildcards(child_toolsets), _expand_wildcards(self.toolsets)
        profile_has, child_has = covered_by(profile), covered_by(child)
        return list(dict.fromkeys([t for t in child if t in profile_has] + [t for t in profile if t in child_has]))


def profile_tool_limits() -> ProfileToolLimits:
    """The bound profile's limits (call inside a profile route's scope). The list is the one saved for this
    session's platform, else the ``cli`` one, the same list a kanban worker of that profile gets."""
    from agent.skill_utils import parse_config_string_list
    from gateway.session_context import get_session_env
    from hermes_cli.config import load_config_readonly
    from hermes_cli.tools_config import _platform_toolsets_explicitly_saved
    from tools.toolsets import _get_platform_tools
    from utils import is_truthy_value

    cfg = dict(load_config_readonly() or {})
    agent_cfg = cfg.get("agent")
    disabled = parse_config_string_list(agent_cfg.get("disabled_toolsets")) if isinstance(agent_cfg, dict) else []
    session_platform = "cron" if is_truthy_value(get_session_env("HERMES_CRON_SESSION", "")) \
        else get_session_env("HERMES_SESSION_PLATFORM", "")
    saved = next((p for p in (session_platform, "cli") if _platform_toolsets_explicitly_saved(cfg, p)), None)
    return ProfileToolLimits(None if saved is None else sorted(_get_platform_tools(cfg, saved)), disabled)


def _shared_board_admitted(inherited_disabled: list[str], limits: Optional[ProfileToolLimits]) -> bool:
    """Whether the shared delegation board is admitted to the child being resolved.

    Explicit opt-in policy: ``delegation.shared_board`` must be on (default false), the parent must
    not have disabled the ``delegation_board`` toolset (an inherited disable is respected, never
    stripped), and a routed profile's own config must allow it — the profile must not disable the
    toolset and, when it saved a tool list (``limits.toolsets``), that list must name it. With the
    knob off, child toolsets are exactly what they were before the board existed.
    """
    if not _get_shared_board():
        return False
    if "delegation_board" in inherited_disabled:
        return False
    if limits is not None:
        if "delegation_board" in limits.disabled:
            return False
        if limits.toolsets is not None and "delegation_board" not in limits.toolsets:
            return False
    return True


def _resolve_child_toolsets(
    parent_agent, toolsets: Optional[list[str]], effective_role: str, limits: Optional[ProfileToolLimits] = None,
) -> tuple[list[str], list[str]]:
    """``(enabled_toolsets, disabled_toolsets)`` for a child. Children never gain tools the parent lacks: explicit
    ``toolsets`` are intersected with the parent's (composite-expanded) set, else the parent's enabled set is
    inherited. Blocked tools are stripped twice — whole blocked toolsets here, and exact one-tool deny toolsets via
    ``disabled_toolsets`` so blocked names inside mixed bundles (hermes-cli) are subtracted AFTER composite
    expansion and survive registry refreshes. Orchestrators get ``delegation`` re-added unconditionally
    (role-granted, not inherited). ``delegation_board`` is opt-in and child-only: appended only when
    :func:`_shared_board_admitted` allows it (the ``delegation.shared_board`` knob, no inherited or profile
    disable, profile cap naming it), never inherited from the parent's list, and removed when not admitted.
    ``limits`` (a profile route's own config) narrows the result once more, inherited MCP servers included,
    and its disabled toolsets join the parent's."""
    # enabled_toolsets=None means "all tools", so derive from loaded tool names.
    parent_enabled = getattr(parent_agent, "enabled_toolsets", None)
    if parent_enabled is not None:
        parent_toolsets = set(parent_enabled)
    elif parent_agent and hasattr(parent_agent, "valid_tool_names"):
        from tools import schemas as tool_schemas
        parent_toolsets = {
            ts for name in parent_agent.valid_tool_names if (ts := tool_schemas.get_toolset_for_tool(name)) is not None
        }
    else:
        parent_toolsets = set(DEFAULT_TOOLSETS)

    if toolsets:
        expanded_parent = _expand_parent_toolsets(parent_toolsets)
        child_toolsets = [t for t in toolsets if t in expanded_parent]
        if _get_inherit_mcp_toolsets():
            # Append any parent MCP toolsets missing from the narrowed child.
            child_toolsets += [
                name for name in sorted(parent_toolsets) if _is_mcp_toolset_name(name) and name not in child_toolsets
            ]
    elif parent_agent and parent_enabled is not None:
        child_toolsets = parent_enabled
    else:
        child_toolsets = sorted(parent_toolsets) or DEFAULT_TOOLSETS
    if limits is not None:
        child_toolsets = limits.narrow(child_toolsets)
    child_toolsets = _strip_blocked_tools(child_toolsets)

    raw_parent_disabled = getattr(parent_agent, "disabled_toolsets", None)
    inherited_disabled = (
        [str(name) for name in raw_parent_disabled] if isinstance(raw_parent_disabled, (list, tuple, set)) else []
    )
    if effective_role == "orchestrator":
        inherited_disabled = [name for name in inherited_disabled if name != "delegation"]
        if "delegation" not in child_toolsets:
            child_toolsets.append("delegation")
    # The shared delegation board is opt-in and child-only (see _shared_board_admitted): it is
    # appended explicitly, never inherited from the parent's list, so a parent wildcard ("all"/"*")
    # or implicit all-tools selection cannot expose it; an inherited disable stays in place.
    if _shared_board_admitted(inherited_disabled, limits):
        if "delegation_board" not in child_toolsets:
            child_toolsets.append("delegation_board")
    else:
        child_toolsets = [name for name in child_toolsets if name != "delegation_board"]
    child_disabled_toolsets = list(
        dict.fromkeys(inherited_disabled + (limits.disabled if limits else [])
                      + _blocked_toolsets_for_role(effective_role) + ["kanban"])
    )
    return child_toolsets, child_disabled_toolsets


def child_role(tool_list: Optional[list[str]], *, orchestrator_enabled: bool, child_depth: int, max_spawn: int) -> str:
    """The role a child is built with: an orchestrator when orchestration is on and depth remains, unless it is
    built from an explicit tool list (a route's cap, or a continued child's saved toolsets) that leaves out the
    delegation toolset. One rule for the cap check and the child build."""
    if tool_list and "delegation" not in tool_list:
        return "leaf"
    return "orchestrator" if orchestrator_enabled and child_depth < max_spawn else "leaf"


def route_cap_error(parent_agent, cap: list[str]) -> Optional[str]:
    """Why a route's toolset cap leaves a child of ``parent_agent`` no tool (None when it keeps one): the same
    narrowing and deny subtraction the child gets, so a cap naming only toolsets the parent lacks or disables
    is refused before any child is built."""
    from agent.subagents.config import _get_max_spawn_depth, _get_orchestrator_enabled
    from tools.registry import registry
    from tools.toolsets import _select_tool_names
    role = child_role(cap, orchestrator_enabled=_get_orchestrator_enabled(),
                      child_depth=getattr(parent_agent, "_delegate_depth", 0) + 1, max_spawn=_get_max_spawn_depth())
    enabled, disabled = _resolve_child_toolsets(parent_agent, cap, role)
    # Judge the cap's own toolsets: parent MCP toolsets appended by inherit_mcp_toolsets would otherwise let a cap
    # naming only absent or disabled toolsets pass while the child gets none of what it asked for. Same selection
    # and availability filter the child's tool list is built with (tools/schemas.py).
    capped = [name for name in enabled if name in set(cap)]
    if registry.get_definitions(_select_tool_names(capped, disabled, quiet_mode=True), quiet=True):
        return None
    return (f"none of this route's toolsets ({', '.join(cap)}) gives the subagent a tool in this session "
            "(the parent lacks or disables them, or they are unavailable here). Fix the route's toolsets or pick "
            "another route.")
