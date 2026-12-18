"""Child toolset resolution for delegate_task: what a child may and may never use."""

from __future__ import annotations

import difflib
import logging
from typing import List, Optional

from tools.toolsets import (
    RETIRED_CORE_BUNDLES, TOOLSETS, _get_registry_toolset_aliases, _select_tool_names, get_all_toolsets, get_toolset,
    resolve_toolset, validate_toolset,
)
from agent.subagents.config import _get_inherit_mcp_toolsets
from agent.tool_executor import _tool_search_scoped_names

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
    # An MCP server's bare alias (`netfetch`) and its canonical toolset (`mcp-netfetch`) are one set of tools:
    # holding either holds both, so a child naming the other spelling is not broadening.
    for alias, target in _get_registry_toolset_aliases().items():
        if alias in expanded or target in expanded:
            expanded.update((alias, target))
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

def _resolve_child_toolsets(
    parent_agent, toolsets: Optional[list[str]], effective_role: str, exact: bool = False
) -> tuple[list[str], list[str]]:
    """``(enabled_toolsets, disabled_toolsets)`` for a child. Children never gain tools the parent lacks: explicit
    ``toolsets`` are intersected with the parent's (composite-expanded) set, else the parent's enabled set is
    inherited. Blocked tools are stripped twice — whole blocked toolsets here, and exact one-tool deny toolsets via
    ``disabled_toolsets`` so blocked names inside mixed bundles (hermes-cli) are subtracted AFTER composite
    expansion and survive registry refreshes. Orchestrators get ``delegation`` re-added unconditionally
    (role-granted, not inherited). ``exact`` (a plugin's ``allowed_toolsets``) skips the parent-MCP append, so
    the child gets only the listed toolsets; an MCP toolset it needs is named in the list."""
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
        if not exact and _get_inherit_mcp_toolsets():
            # Append any parent MCP toolsets missing from the narrowed child.
            child_toolsets += [
                name for name in sorted(parent_toolsets) if _is_mcp_toolset_name(name) and name not in child_toolsets
            ]
    elif parent_agent and parent_enabled is not None:
        child_toolsets = parent_enabled
    else:
        child_toolsets = sorted(parent_toolsets) or DEFAULT_TOOLSETS
    child_toolsets = _strip_blocked_tools(child_toolsets)

    raw_parent_disabled = getattr(parent_agent, "disabled_toolsets", None)
    inherited_disabled = (
        [str(name) for name in raw_parent_disabled] if isinstance(raw_parent_disabled, (list, tuple, set)) else []
    )
    if effective_role == "orchestrator":
        inherited_disabled = [name for name in inherited_disabled if name != "delegation"]
        if "delegation" not in child_toolsets:
            child_toolsets.append("delegation")
    child_disabled_toolsets = list(
        dict.fromkeys(inherited_disabled + _blocked_toolsets_for_role(effective_role) + ["kanban"])
    )
    return child_toolsets, child_disabled_toolsets


def explicit_toolsets_error(parent_agent, requested: list[str], effective_role: str = "leaf") -> Optional[str]:
    """Why an explicit child tool list cannot run as written (None when it can), checked before any child is
    built so a mistake costs no model call. Unknown names get the closest real name; names the parent does not
    hold (after composite expansion) are broadening; and when the parent's tool list is frozen
    (``valid_tool_names``), a list whose own toolsets leave the child none of those tools is refused, because the
    child would otherwise run on inherited MCP toolsets alone."""
    unknown = [name for name in requested if not validate_toolset(name)]
    if unknown:
        known = sorted({*get_all_toolsets(), *(getattr(parent_agent, "enabled_toolsets", None) or ())})
        hints = [name + (f" (did you mean '{close[0]}'?)" if (close := difflib.get_close_matches(name, known, 1))
                         else "") for name in unknown]
        return f"Unknown toolsets: {', '.join(hints)}. Nothing was started."
    enabled, disabled = _resolve_child_toolsets(parent_agent, requested, effective_role)
    if missing := [name for name in requested if name not in enabled]:
        if never := [name for name in missing if not _strip_blocked_tools([name])]:
            return f"Subagents are never given toolsets: {', '.join(never)}. Nothing was started."
        return (f"Requested toolsets would broaden parent permissions: this session lacks {', '.join(missing)}. "
                "Nothing was started.")
    frozen = getattr(parent_agent, "valid_tool_names", None)
    if not isinstance(frozen, (set, frozenset, list, tuple)):
        return None
    # The parent holds its frozen tools[] plus what Tool Search defers behind the tool_call bridge. Judge the
    # request's own toolsets: MCP toolsets appended by inherit_mcp_toolsets are not what was asked for.
    held = set(frozen) | _tool_search_scoped_names(parent_agent)
    if _select_tool_names(list(requested), disabled, quiet_mode=True) & held:
        return None
    return (f"The requested toolsets ({', '.join(requested)}) give a subagent no tool in this session: it disables "
            "or lacks every tool in them. Nothing was started.")
