"""Per-turn temporary model routing for matching tool loops (``tool_routes``).

Allows an agent to temporarily switch to a specialized model (for example, a fast GUI or
computer-use model) while executing matching tool loops, then restore the session's
primary model and reasoning effort cleanly once the tool work finishes, exits, fails open,
or the turn ends.

Lifecycle hooks (invoked on the main conversation loop thread):
- ``begin_turn(agent)``: clears per-turn route state at turn start.
- ``after_tool_round(agent, executed_tool_names, messages, system_prompt=...)``: updates
  matching / non-matching counters, activates a matching route once ``min_calls`` is
  reached and context fits, or restores on ``exit_tools`` / sustained non-matching rounds.
- ``maybe_fail_open_for_smaller_window(agent, ...)``: fails open to the primary model when
  mid-turn compaction would trigger solely because the active tool route has a smaller
  context window than the primary model.
- ``on_route_error(agent, exc)``: fails open to the primary model on API/429/overflow
  errors, disables that route for the rest of the turn, and signals a clean retry on the
  primary model without walking the primary fallback chain.
- ``restore_at_turn_end(agent)``: idempotently restores the primary runtime on every turn
  exit (normal finish, early return, interrupt, or exception).
"""

from __future__ import annotations

import fnmatch
import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from agent.temp_route import (
    TempRouteSnapshot,
    activate_temp_route,
    restore_temp_route,
)

logger = logging.getLogger(__name__)

_PASSTHROUGH_ROUTE_FIELDS: tuple[str, ...] = (
    "base_url",
    "api_key",
    "key_env",
    "api_mode",
    "reasoning_echo",
    "extra_body",
)


@dataclass(frozen=True)
class ToolRouteRule:
    """Validated entry from ``config.yaml``'s ``tool_routes`` list."""

    name: str
    enabled: bool
    provider: str
    model: str
    reasoning_effort: Optional[str] = None
    toolsets: tuple[str, ...] = ()
    mcp_servers: tuple[str, ...] = ()
    tools: tuple[str, ...] = ()
    exit_tools: tuple[str, ...] = ()
    min_calls: int = 2
    exit_after_non_matching_rounds: int = 3
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolRouteTurnState:
    """Mutable per-turn tracking state attached to ``agent._tool_route_state``."""

    rules: list[ToolRouteRule] = field(default_factory=list)
    matching_rounds: dict[str, int] = field(default_factory=dict)
    consecutive_non_matching_rounds: int = 0
    active_route: Optional[ToolRouteRule] = None
    disabled_routes: set[str] = field(default_factory=set)


def _coerce_str_tuple(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)):
        return ()
    out: list[str] = []
    for item in raw:
        if isinstance(item, str):
            val = item.strip()
            if val:
                out.append(val)
    return tuple(out)


def _coerce_int(raw: Any, default: int, *, minimum: int) -> int:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return max(minimum, value)


def _coerce_bool(raw: Any, default: bool = True) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        lowered = raw.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
    return bool(raw)


def parse_tool_routes(raw: Any) -> list[ToolRouteRule]:
    """Parse and validate ``tool_routes`` config entries; invalid entries are skipped."""
    if not isinstance(raw, list):
        return []
    rules: list[ToolRouteRule] = []
    seen_names: set[str] = set()
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            logger.debug("Skipping non-mapping tool_routes[%d]", idx)
            continue
        name = str(item.get("name") or "").strip()
        if not name or name in seen_names:
            logger.debug("Skipping tool_routes[%d] with missing or duplicate name %r", idx, name)
            continue
        provider = str(item.get("provider") or "").strip().lower()
        model = str(item.get("model") or "").strip()
        base_url = str(item.get("base_url") or "").strip()
        if not provider and base_url:
            provider = "custom"
        if not (provider and model):
            logger.debug("Skipping tool_routes[%d] (%s): provider and model are required", idx, name)
            continue
        enabled = _coerce_bool(item.get("enabled"), default=True)
        raw_effort = item.get("reasoning_effort")
        if raw_effort is False:
            effort_str: Optional[str] = "none"
        elif isinstance(raw_effort, str) and raw_effort.strip():
            effort_str = raw_effort.strip().lower()
        else:
            effort_str = None
        toolsets = _coerce_str_tuple(item.get("toolsets"))
        mcp_servers = _coerce_str_tuple(item.get("mcp_servers"))
        tools = _coerce_str_tuple(item.get("tools"))
        exit_tools = _coerce_str_tuple(item.get("exit_tools"))
        min_calls = _coerce_int(item.get("min_calls"), default=2, minimum=1)
        exit_after = _coerce_int(item.get("exit_after_non_matching_rounds"), default=3, minimum=0)
        extra = {k: item[k] for k in _PASSTHROUGH_ROUTE_FIELDS if k in item and item[k] not in (None, "")}
        seen_names.add(name)
        rules.append(
            ToolRouteRule(
                name=name,
                enabled=enabled,
                provider=provider,
                model=model,
                reasoning_effort=effort_str,
                toolsets=toolsets,
                mcp_servers=mcp_servers,
                tools=tools,
                exit_tools=exit_tools,
                min_calls=min_calls,
                exit_after_non_matching_rounds=exit_after,
                extra=extra,
            )
        )
    return rules


def load_tool_routes(config: Optional[dict[str, Any]] = None) -> list[ToolRouteRule]:
    """Load validated ``tool_routes`` from *config* or the active profile's ``config.yaml``."""
    if isinstance(config, dict):
        return parse_tool_routes(config.get("tool_routes"))
    try:
        from hermes_cli.config import load_config_readonly

        cfg = load_config_readonly()
    except Exception:
        return []
    return parse_tool_routes(cfg.get("tool_routes") if isinstance(cfg, dict) else None)


def _resolve_rule_toolset_tools(rule: ToolRouteRule) -> set[str]:
    """Resolve *rule.toolsets* dynamically through Hermes's toolset registry."""
    if not rule.toolsets:
        return set()
    try:
        from tools.toolsets import resolve_toolset
    except Exception:
        return set()
    resolved: set[str] = set()
    for ts_name in rule.toolsets:
        try:
            resolved.update(resolve_toolset(ts_name))
        except Exception:
            logger.debug("tool_routes: failed to resolve toolset %r", ts_name, exc_info=True)
    return resolved


def _mcp_server_prefixes(server_slug: str) -> tuple[str, ...]:
    """Wire prefixes (``mcp__<slug>__``) matching a configured MCP server slug."""
    raw = str(server_slug or "").strip()
    if not raw:
        return ()
    try:
        from tools.mcp.schema import MCP_TOOL_NAME_PREFIX, sanitize_mcp_name_component

        sanitized = sanitize_mcp_name_component(raw)
        prefix_base = MCP_TOOL_NAME_PREFIX
    except Exception:
        sanitized = raw.replace("-", "_")
        prefix_base = "mcp__"
    candidates = {f"{prefix_base}{raw}__".lower()}
    if sanitized:
        candidates.add(f"{prefix_base}{sanitized}__".lower())
    return tuple(candidates)


def rule_matches_tool(
    rule: ToolRouteRule,
    tool_name: str,
    *,
    resolved_toolset_tools: Optional[set[str]] = None,
) -> bool:
    """True when *tool_name* matches *rule* via ``toolsets``, ``mcp_servers``, or ``tools``."""
    name = str(tool_name or "").strip()
    if not name:
        return False
    ts_tools = _resolve_rule_toolset_tools(rule) if resolved_toolset_tools is None else resolved_toolset_tools
    if name in ts_tools:
        return True
    if rule.mcp_servers:
        lowered = name.lower()
        for server in rule.mcp_servers:
            if any(lowered.startswith(prefix) for prefix in _mcp_server_prefixes(server)):
                return True
    if rule.tools:
        for pattern in rule.tools:
            if name == pattern or fnmatch.fnmatchcase(name, pattern):
                return True
    return False


def rule_matches_any_tool(rule: ToolRouteRule, tool_names: Sequence[str]) -> bool:
    """True when at least one tool in *tool_names* matches *rule*."""
    if not tool_names:
        return False
    ts_tools = _resolve_rule_toolset_tools(rule)
    return any(rule_matches_tool(rule, name, resolved_toolset_tools=ts_tools) for name in tool_names)


def rule_matches_exit_tool(rule: ToolRouteRule, tool_names: Sequence[str]) -> bool:
    """True when at least one tool in *tool_names* matches *rule.exit_tools*."""
    if not rule.exit_tools or not tool_names:
        return False
    for raw_name in tool_names:
        name = str(raw_name or "").strip()
        if not name:
            continue
        for pattern in rule.exit_tools:
            if name == pattern or fnmatch.fnmatchcase(name, pattern):
                return True
    return False


def _reasoning_effort_label(reasoning_config: Any) -> Optional[str]:
    if isinstance(reasoning_config, dict):
        if reasoning_config.get("enabled") is False:
            return "none"
        effort = str(reasoning_config.get("effort") or "").strip()
        return effort or None
    return None


def _route_descriptor(provider: Any, model: Any, reasoning_config: Any) -> dict[str, Any]:
    return {
        "provider": str(provider or "").strip(),
        "model": str(model or "").strip(),
        "reasoning_effort": _reasoning_effort_label(reasoning_config),
    }


def _emit_model_route_status(
    agent: Any,
    *,
    route_name: str,
    action: str,
    from_info: dict[str, Any],
    to_info: dict[str, Any],
    reason: str,
) -> None:
    """Emit structured ``status_callback("model_route", summary, payload={...})``.

    Never emits under ``kind="fallback"``. Falls back to 2-argument invocation for legacy
    callbacks that do not accept a ``payload`` keyword argument.
    """
    payload = {
        "kind": "tool_route",
        "route": route_name,
        "action": action,
        "from": dict(from_info),
        "to": dict(to_info),
        "reason": reason,
    }
    target_model = to_info.get("model") or ""
    target_effort = to_info.get("reasoning_effort")
    model_label = f"{target_model} ({target_effort})" if target_effort else target_model
    if action == "activated":
        summary = f"Switched to {model_label} for {route_name}"
    elif action == "failed_open":
        summary = f"Restored {model_label} after {route_name} failed open ({reason})"
    else:
        summary = f"Restored {model_label} after {route_name}"

    cb = getattr(agent, "status_callback", None)
    if not callable(cb):
        return
    try:
        from agent.context_compressor_summary import accepts_keyword_argument

        if accepts_keyword_argument(cb, "payload"):
            cb("model_route", summary, payload=payload)
        else:
            cb("model_route", summary)
    except Exception:
        logger.debug("status_callback error emitting model_route (%s)", action, exc_info=True)


def _build_route_target(rule: ToolRouteRule) -> dict[str, Any]:
    base_url = str(rule.extra.get("base_url") or "").strip()
    provider = rule.provider
    try:
        from hermes_cli.runtime_provider_custom import expand_direct_api_alias

        provider, expanded_url = expand_direct_api_alias(provider, base_url or None)
        base_url = expanded_url or ""
    except Exception:
        pass
    target: dict[str, Any] = {
        **rule.extra,
        "provider": provider,
        "model": rule.model,
        "base_url": base_url,
    }
    return target


def _ensure_turn_state(agent: Any) -> ToolRouteTurnState:
    state = getattr(agent, "_tool_route_state", None)
    if isinstance(state, ToolRouteTurnState):
        return state
    override = getattr(agent, "_tool_routes_override", None)
    if override is not None:
        rules = parse_tool_routes(override) if isinstance(override, list) else list(override)
    else:
        rules = load_tool_routes()
    state = ToolRouteTurnState(rules=[r for r in rules if r.enabled])
    agent._tool_route_state = state
    return state


def begin_turn(agent: Any) -> None:
    """Reset per-turn tool-route tracking state at turn start."""
    agent._tool_route_state = None
    agent._suppress_next_route_change_offload = False


def _restore_active_tool_route(
    agent: Any,
    state: Optional[ToolRouteTurnState],
    *,
    action: str,
    reason: str,
    disable_route: bool = False,
) -> bool:
    """Restore an active ``tool_route`` snapshot back to the primary model."""
    active = getattr(agent, "_active_temp_route", None)
    if not (isinstance(active, TempRouteSnapshot) and active.kind == "tool_route"):
        if state is not None:
            state.active_route = None
            state.consecutive_non_matching_rounds = 0
        return False

    route_name = active.name
    from_info = _route_descriptor(
        getattr(agent, "provider", ""),
        getattr(agent, "model", ""),
        getattr(agent, "reasoning_config", None),
    )
    if state is not None:
        if disable_route:
            state.disabled_routes.add(route_name)
        state.active_route = None
        state.consecutive_non_matching_rounds = 0
        state.matching_rounds[route_name] = 0

    restored = restore_temp_route(agent, expected_kind="tool_route")
    if restored is None:
        return False

    to_info = _route_descriptor(
        getattr(agent, "provider", ""),
        getattr(agent, "model", ""),
        getattr(agent, "reasoning_config", None),
    )
    _emit_model_route_status(
        agent,
        route_name=route_name,
        action=action,
        from_info=from_info,
        to_info=to_info,
        reason=reason,
    )
    logger.info(
        "Tool route %r %s (%s): %s (%s) -> %s (%s)",
        route_name,
        action,
        reason,
        from_info["model"],
        from_info["provider"],
        to_info["model"],
        to_info["provider"],
    )
    return True


def _is_already_on_target(agent: Any, target: dict[str, Any], rule: ToolRouteRule) -> bool:
    same_provider = str(getattr(agent, "provider", "") or "").strip().lower() == str(target["provider"]).lower()
    same_model = str(getattr(agent, "model", "") or "").strip() == str(target["model"]).strip()
    target_url = str(target.get("base_url") or "").strip().rstrip("/")
    current_url = str(getattr(agent, "base_url", "") or "").strip().rstrip("/")
    same_url = (not target_url) or (target_url == current_url)
    if not (same_provider and same_model and same_url):
        return False
    if rule.reasoning_effort is None:
        return True
    return _reasoning_effort_label(getattr(agent, "reasoning_config", None)) == rule.reasoning_effort


def after_tool_round(
    agent: Any,
    executed_tool_names: Sequence[str],
    messages: list[dict[str, Any]],
    *,
    system_prompt: str = "",
) -> Optional[str]:
    """Main-loop hook invoked after ``run_tool_round`` returns and before ``prepare_iteration``.

    Returns ``"activated"``, ``"restored"``, or ``None``.
    """
    names = [str(n).strip() for n in (executed_tool_names or ()) if isinstance(n, str) and n.strip()]
    if not names:
        return None

    state = _ensure_turn_state(agent)
    if not state.rules:
        return None

    # ── Active route handling ──
    if state.active_route is not None:
        rule = state.active_route
        if rule_matches_exit_tool(rule, names):
            _restore_active_tool_route(agent, state, action="restored", reason="exit_tool")
            return "restored"
        if rule_matches_any_tool(rule, names):
            state.matching_rounds[rule.name] = state.matching_rounds.get(rule.name, 0) + 1
            state.consecutive_non_matching_rounds = 0
            return None
        state.consecutive_non_matching_rounds += 1
        if (
            rule.exit_after_non_matching_rounds > 0
            and state.consecutive_non_matching_rounds >= rule.exit_after_non_matching_rounds
        ):
            _restore_active_tool_route(agent, state, action="restored", reason="non_matching_rounds")
            return "restored"
        return None

    # ── Inactive: do not layer on top of another active temporary route (e.g. voice) ──
    if getattr(agent, "_active_temp_route", None) is not None:
        return None

    # First enabled, non-disabled matching rule wins.
    matched_rule: Optional[ToolRouteRule] = None
    for rule in state.rules:
        if rule.name in state.disabled_routes:
            continue
        if rule_matches_any_tool(rule, names):
            matched_rule = rule
            break

    if matched_rule is None:
        return None

    # If the round also invoked an explicit exit tool for this rule, treat the sequence as ended.
    if rule_matches_exit_tool(matched_rule, names):
        state.matching_rounds[matched_rule.name] = 0
        return None

    count = state.matching_rounds.get(matched_rule.name, 0) + 1
    state.matching_rounds[matched_rule.name] = count
    if count < matched_rule.min_calls:
        return None

    target = _build_route_target(matched_rule)
    if _is_already_on_target(agent, target, matched_rule):
        return None

    from_info = _route_descriptor(
        getattr(agent, "provider", ""),
        getattr(agent, "model", ""),
        getattr(agent, "reasoning_config", None),
    )
    eff_prompt = system_prompt or getattr(agent, "_cached_system_prompt", "") or ""
    snapshot, reason = activate_temp_route(
        agent,
        target,
        kind="tool_route",
        name=matched_rule.name,
        messages=messages,
        system_prompt=eff_prompt,
        preserve_primary_cache=True,
        route_task=f"tool_route:{matched_rule.name}",
        check_context_fit=True,
        keep_fallback_flag=False,
    )
    if snapshot is None or reason:
        logger.info(
            "Tool route %r (%s/%s) skipped: %s; staying on %s/%s",
            matched_rule.name,
            target["provider"],
            target["model"],
            reason or "unavailable",
            getattr(agent, "provider", ""),
            getattr(agent, "model", ""),
        )
        return None

    if matched_rule.reasoning_effort is not None:
        from hermes_constants import parse_reasoning_effort

        parsed_effort = parse_reasoning_effort(matched_rule.reasoning_effort)
        if parsed_effort is not None:
            agent.reasoning_config = parsed_effort

    state.active_route = matched_rule
    state.consecutive_non_matching_rounds = 0
    to_info = _route_descriptor(
        getattr(agent, "provider", ""),
        getattr(agent, "model", ""),
        getattr(agent, "reasoning_config", None),
    )
    _emit_model_route_status(
        agent,
        route_name=matched_rule.name,
        action="activated",
        from_info=from_info,
        to_info=to_info,
        reason=matched_rule.name,
    )
    logger.info(
        "Tool route %r activated: %s (%s) -> %s (%s)",
        matched_rule.name,
        from_info["model"],
        from_info["provider"],
        to_info["model"],
        to_info["provider"],
    )
    return "activated"


def _error_fail_open_reason(exc: Any) -> str:
    status = getattr(exc, "status_code", None)
    if status == 429:
        return "rate_limit"
    if status == 413:
        return "context_overflow"
    text = str(exc or "").strip().lower()
    if any(tok in text for tok in ("context length", "maximum context", "too many tokens", "context_length_exceeded")):
        return "context_overflow"
    if status is not None:
        return f"http_{status}"
    return type(exc).__name__ if isinstance(exc, BaseException) else "route_error"


def on_route_error(agent: Any, exc: Any) -> bool:
    """Fail open back to the primary model when an active ``tool_route`` errors mid-loop.

    Disables the failing route for the remainder of the turn and returns ``True`` when the
    caller should retry cleanly on the primary model without walking the fallback chain.
    """
    active = getattr(agent, "_active_temp_route", None)
    if not (isinstance(active, TempRouteSnapshot) and active.kind == "tool_route"):
        return False
    state = getattr(agent, "_tool_route_state", None)
    if not isinstance(state, ToolRouteTurnState):
        state = ToolRouteTurnState()
        agent._tool_route_state = state
    reason = _error_fail_open_reason(exc)
    return _restore_active_tool_route(agent, state, action="failed_open", reason=reason, disable_route=True)


def _primary_compaction_threshold(snapshot: TempRouteSnapshot) -> int:
    rt = snapshot.primary_runtime or {}
    threshold = int(rt.get("compressor_threshold_tokens") or 0)
    if threshold > 0:
        return threshold
    return int(rt.get("compressor_context_length") or 0)


def _estimate_post_tool_pressure_tokens(agent: Any, messages: list[dict[str, Any]], active_system_prompt: str) -> int:
    compressor = getattr(agent, "context_compressor", None)
    if compressor is None:
        return 0
    try:
        from agent.usage_anchor import anchored_context_tokens

        anchored = anchored_context_tokens(messages, getattr(agent, "_usage_anchor", None))
        if anchored is not None:
            return int(anchored)
    except Exception:
        pass
    last_prompt = int(getattr(compressor, "last_prompt_tokens", 0) or 0)
    if last_prompt > 0:
        return last_prompt
    if last_prompt == -1:
        return 0
    from agent.model_metadata import estimate_request_tokens_rough

    return int(
        estimate_request_tokens_rough(
            messages,
            system_prompt=active_system_prompt or "",
            tools=getattr(agent, "tools", None) or None,
        )
    )


def maybe_fail_open_for_smaller_window(
    agent: Any,
    *,
    messages: Optional[list[dict[str, Any]]] = None,
    active_system_prompt: str = "",
    tokens: Optional[int] = None,
) -> bool:
    """Fail open to primary instead of compacting when the active tool route has a smaller window.

    Returns ``True`` when the active ``tool_route`` was restored back to primary (and disabled
    for the rest of the turn) so the caller skips destructive mid-turn compaction.
    """
    if not getattr(agent, "compression_enabled", False):
        return False
    active = getattr(agent, "_active_temp_route", None)
    if not (isinstance(active, TempRouteSnapshot) and active.kind == "tool_route" and active.primary_runtime):
        return False
    compressor = getattr(agent, "context_compressor", None)
    if compressor is None or bool(getattr(compressor, "awaiting_real_usage_after_compression", False)):
        return False

    active_threshold = int(getattr(compressor, "threshold_tokens", 0) or 0)
    primary_threshold = _primary_compaction_threshold(active)
    if not (0 < active_threshold < primary_threshold):
        return False

    pressure = (
        int(tokens)
        if tokens is not None
        else _estimate_post_tool_pressure_tokens(agent, messages or [], active_system_prompt)
    )
    if pressure <= 0:
        return False
    should_compress = getattr(compressor, "should_compress", None)
    if not (callable(should_compress) and should_compress(pressure)):
        return False
    # Only fail open when compaction would trigger SOLELY because the temporary route's
    # window is smaller than the primary model's threshold.
    if pressure >= primary_threshold:
        return False

    state = getattr(agent, "_tool_route_state", None)
    if not isinstance(state, ToolRouteTurnState):
        state = ToolRouteTurnState()
        agent._tool_route_state = state
    return _restore_active_tool_route(
        agent,
        state,
        action="failed_open",
        reason="context_window",
        disable_route=True,
    )


def restore_at_turn_end(agent: Any) -> bool:
    """Idempotently restore any active ``tool_route`` and clear per-turn state."""
    state = getattr(agent, "_tool_route_state", None)
    restored = _restore_active_tool_route(
        agent,
        state if isinstance(state, ToolRouteTurnState) else None,
        action="restored",
        reason="turn_end",
        disable_route=False,
    )
    agent._tool_route_state = None
    agent._suppress_next_route_change_offload = False
    return restored


__all__ = [
    "ToolRouteRule",
    "ToolRouteTurnState",
    "after_tool_round",
    "begin_turn",
    "load_tool_routes",
    "maybe_fail_open_for_smaller_window",
    "on_route_error",
    "parse_tool_routes",
    "restore_at_turn_end",
    "rule_matches_any_tool",
    "rule_matches_exit_tool",
    "rule_matches_tool",
]
