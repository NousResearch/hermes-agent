"""Shared temporary per-turn route binding and restoration for ``AIAgent``.

Used by both ``agent/voice_turn_route.py`` (whole-turn voice chat model routing) and
``agent/tool_turn_route.py`` (mid-turn tool-loop model routing). Captures the session's
primary runtime snapshot, binds a temporary route via ``agent/route_binding.py``, checks
context-window fit before committing, isolates surface/session snapshots through
``session_runtime_view()``, and restores the primary runtime cleanly on exit.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from agent.route_verdicts import ROUTE_VERDICT_FIELDS

logger = logging.getLogger(__name__)

# Agent fields touched by route binding outside the ``_primary_runtime``-shaped snapshot.
# Rejection verdicts belong to a single route: binding clears them and restore puts the
# primary route's verdicts back.
_EXTRA_FIELDS: tuple[str, ...] = (
    "_fallback_activated",
    "_fallback_index",
    "_provider_fallback_active",
    "_provider_fallback_route",
    "_rate_limit_backoff_count",
    "_credential_pool",
    "_credential_pool_entry_id",
    "_config_context_length",
    *ROUTE_VERDICT_FIELDS,
)


@dataclass
class TempRouteSnapshot:
    """Snapshot of the agent's primary runtime captured before binding a temporary route."""

    kind: str  # "voice" | "tool_route"
    name: str
    reasoning_config: Optional[dict[str, Any]]
    primary_runtime: Optional[dict[str, Any]] = None
    extra_fields: dict[str, Any] = field(default_factory=dict)
    preserve_primary_cache: bool = False
    previous_turn_route_task: str = ""
    prompt_cache_clock: Any = None
    route_offload_checked: Any = None


def _fits_context_window(agent: Any, messages: list[dict[str, Any]], system_prompt: str) -> bool:
    """True when *messages* + *system_prompt* + tools fit under the active compressor's threshold."""
    from agent.model_metadata import estimate_request_tokens_rough

    limit = getattr(getattr(agent, "context_compressor", None), "threshold_tokens", 0) or 0
    if not limit:
        return True
    tokens = estimate_request_tokens_rough(
        messages,
        system_prompt=system_prompt or "",
        tools=getattr(agent, "tools", None) or None,
    )
    return tokens < limit


def capture_temp_route_snapshot(
    agent: Any,
    *,
    kind: str,
    name: str,
    preserve_primary_cache: bool = False,
    include_runtime: bool = True,
) -> TempRouteSnapshot:
    """Capture the agent's current runtime and reasoning config before a temporary swap."""
    primary_runtime: Optional[dict[str, Any]] = None
    extra_fields: dict[str, Any] = {}
    if include_runtime:
        from agent.primary_runtime_snapshot import _build_primary_runtime_snapshot

        primary_runtime = _build_primary_runtime_snapshot(agent, agent.api_mode)
        extra_fields = {field_name: getattr(agent, field_name, None) for field_name in _EXTRA_FIELDS}
    return TempRouteSnapshot(
        kind=kind,
        name=name,
        reasoning_config=copy.deepcopy(getattr(agent, "reasoning_config", None)),
        primary_runtime=primary_runtime,
        extra_fields=extra_fields,
        preserve_primary_cache=bool(preserve_primary_cache),
        previous_turn_route_task=str(getattr(agent, "_turn_route_task", "") or ""),
        prompt_cache_clock=getattr(agent, "_prompt_cache_clock", None),
        route_offload_checked=getattr(agent, "_route_offload_checked", None),
    )


def reinstall_temp_route_snapshot(agent: Any, snapshot: TempRouteSnapshot) -> None:
    """Reinstall the primary runtime and fields captured in *snapshot*."""
    if snapshot.primary_runtime is not None:
        from agent.route_binding import reinstall_runtime_snapshot

        reinstall_runtime_snapshot(agent, snapshot.primary_runtime)
        for field_name in _EXTRA_FIELDS:
            if field_name in snapshot.extra_fields:
                setattr(agent, field_name, snapshot.extra_fields[field_name])
    agent.reasoning_config = copy.deepcopy(snapshot.reasoning_config)
    agent._turn_route_task = snapshot.previous_turn_route_task
    if snapshot.preserve_primary_cache:
        agent._prompt_cache_clock = snapshot.prompt_cache_clock
        agent._route_offload_checked = snapshot.route_offload_checked
        agent._suppress_next_route_change_offload = True


def activate_temp_route(
    agent: Any,
    target: dict[str, Any],
    *,
    kind: str,
    name: str,
    messages: list[dict[str, Any]],
    system_prompt: str,
    preserve_primary_cache: bool = False,
    route_task: str = "",
    check_context_fit: bool = True,
    keep_fallback_flag: bool = False,
) -> tuple[Optional[TempRouteSnapshot], str]:
    """Bind *target* onto *agent* as a temporary route.

    Returns ``(snapshot, "")`` on success or ``(None, reason)`` if the bind failed or the
    conversation does not fit under the target model's context window (leaving *agent*
    restored to its primary runtime).
    """
    if getattr(agent, "_active_temp_route", None) is not None:
        return None, "another temporary route is already active"

    snapshot = capture_temp_route_snapshot(
        agent,
        kind=kind,
        name=name,
        preserve_primary_cache=preserve_primary_cache,
        include_runtime=True,
    )
    reason = ""
    try:
        from agent.route_binding import bind_route_entry

        if bind_route_entry(agent, target, target["provider"], target["model"], commit_pool_choice=False) is None:
            reason = "provider not configured"
    except Exception as exc:  # health: allow BLE001 -- any bind failure falls back cleanly to primary
        reason = str(exc).splitlines()[0] if str(exc) else type(exc).__name__

    if not reason and check_context_fit and not _fits_context_window(agent, messages, system_prompt):
        reason = "the conversation is larger than its context window"

    if reason:
        try:
            reinstall_temp_route_snapshot(agent, snapshot)
        except Exception:
            logger.warning("Failed to roll back temporary route %s/%s after %s", kind, name, reason, exc_info=True)
            agent._fallback_activated = True
        if snapshot.preserve_primary_cache:
            # Never arm exit suppression when the route never became active.
            agent._suppress_next_route_change_offload = False
        return None, reason

    if (choice := getattr(agent, "_route_pool_choice", None)) is not None:
        choice.commit()
    if not keep_fallback_flag:
        # Intentional temporary routes (e.g. tool_route) must not masquerade as fallbacks.
        agent._fallback_activated = snapshot.extra_fields.get("_fallback_activated", False)

    from agent.chat_completion_helpers import rewrite_prompt_model_identity

    rewrite_prompt_model_identity(agent, agent.model, agent.provider)
    agent._turn_route_task = route_task
    agent._active_temp_route = snapshot
    return snapshot, ""


def restore_temp_route(
    agent: Any,
    *,
    expected_kind: Optional[str] = None,
    on_before_reinstall: Optional[Callable[[Any, TempRouteSnapshot], None]] = None,
) -> Optional[TempRouteSnapshot]:
    """Restore the active temporary route on *agent* (idempotent).

    Returns the restored :class:`TempRouteSnapshot`, or ``None`` if no matching temporary
    route was active.
    """
    snapshot = getattr(agent, "_active_temp_route", None)
    if not isinstance(snapshot, TempRouteSnapshot):
        return None
    if expected_kind is not None and snapshot.kind != expected_kind:
        return None
    agent._active_temp_route = None
    try:
        if callable(on_before_reinstall):
            on_before_reinstall(agent, snapshot)
        reinstall_temp_route_snapshot(agent, snapshot)
    except Exception:
        logger.warning(
            "Temporary route (%s:%s) restore failed; the next turn re-resolves the main runtime",
            snapshot.kind,
            snapshot.name,
            exc_info=True,
        )
        agent._fallback_activated = True  # restore_primary_runtime takes it from here
        agent.reasoning_config = copy.deepcopy(snapshot.reasoning_config)
        agent._turn_route_task = snapshot.previous_turn_route_task
    return snapshot


class _SessionRuntimeView:
    """``agent`` with the session's primary route and effort in place of a live temporary route's."""

    def __init__(self, agent: Any, state: dict[str, Any]) -> None:
        snapshot = state.get("snapshot") or {}
        own = {
            name: snapshot[name]
            for name in ("model", "provider", "requested_provider", "base_url", "api_mode")
            if name in snapshot
        }
        if "anthropic_base_url" in snapshot:
            own["_anthropic_base_url"] = snapshot["anthropic_base_url"]
        own["reasoning_config"] = state.get("reasoning_config")
        self.__dict__.update(_agent=agent, _own=own)

    def __getattr__(self, name: str) -> Any:
        own = self.__dict__["_own"]
        return own[name] if name in own else getattr(self.__dict__["_agent"], name)


def session_runtime_view(agent: Any) -> Any:
    """What a surface reports or persists as the SESSION's primary model and effort.

    While a temporary route (voice turn or tool route) is active, the live agent attributes
    point at the temporary model and reasoning effort; surfaces and session snapshots must
    keep seeing the session's primary model and effort so refreshes/reconnects never adopt
    the temporary route into client composers.
    """
    if agent is None:
        return agent
    active = getattr(agent, "_active_temp_route", None)
    if isinstance(active, TempRouteSnapshot):
        return _SessionRuntimeView(
            agent,
            {"snapshot": active.primary_runtime or {}, "reasoning_config": active.reasoning_config},
        )
    voice_state = getattr(agent, "_voice_route_state", None)
    if isinstance(voice_state, dict) and voice_state:
        return _SessionRuntimeView(agent, voice_state)
    return agent


__all__ = [
    "_EXTRA_FIELDS",
    "TempRouteSnapshot",
    "_SessionRuntimeView",
    "_fits_context_window",
    "activate_temp_route",
    "capture_temp_route_snapshot",
    "reinstall_temp_route_snapshot",
    "restore_temp_route",
    "session_runtime_view",
]
