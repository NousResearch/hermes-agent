"""Bounded approval / skill marks onto Relay for the BYO OTel plane (``telemetry.otlp``).

With ``telemetry.otlp.include_shared_metrics_marks: true`` and the export active, approval outcomes
and skill lifecycle facts are emitted as Relay marks carrying only the closed shared-metrics
dimension sets (``hermes.tool_approval``, ``hermes.skill.lifecycle``, ``hermes.skill.load``): no
command text, approval reason or local skill identity. The fence keeps exactly these marks' data.

This never enables ``telemetry.shared_metrics`` or its sender. When shared metrics collection is
on, its own runtime already emits the same marks onto Relay, so this emitter stays quiet rather
than doubling them.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

HANDLED_HOOKS = frozenset({"post_approval_response", "on_skill_lifecycle"})


def _enabled() -> bool:
    from agent import relay_otlp_config

    settings = relay_otlp_config.active_settings()
    if settings is None or not settings.include_shared_metrics_marks:
        return False
    from . import relay_shared_metrics

    return not relay_shared_metrics.enabled()


def handles_hook(hook_name: str) -> bool:
    return hook_name in HANDLED_HOOKS and _enabled()


def _mark_for(hook_name: str, event: dict[str, Any]) -> tuple[str, dict[str, str]] | None:
    from . import shared_metrics_contract as contract

    if hook_name == "post_approval_response":
        attribution = "tool_call" if str(event.get("tool_call_id") or "") else "unattributed"
        mark, metric = contract.TOOL_APPROVAL_MARK, contract.TOOL_APPROVAL_METRIC
        fields: dict[str, str] | None = {"attribution": attribution, "outcome": contract.tool_approval_outcome(event)}
    elif str(event.get("action") or "").strip().lower() == "loaded":
        mark, metric, fields = contract.SKILL_LOAD_MARK, contract.SKILL_LOAD_METRIC, contract.skill_load_fields(event)
    else:
        mark, metric = contract.SKILL_LIFECYCLE_MARK, contract.SKILL_LIFECYCLE_METRIC
        fields = contract.skill_lifecycle_fields(event)
    if fields is None or not contract.counter_dimensions_are_valid(metric, fields):
        return None
    return mark, fields


def observe(hook_name: str, **event: Any) -> None:
    """Emit one bounded mark on the owning session's live Relay scope. Never raises."""
    if hook_name not in HANDLED_HOOKS or not _enabled():
        return
    try:
        projected = _mark_for(hook_name, event)
        session_id = str(event.get("session_id") or "")
        if projected is None or not session_id:
            return
        from agent import relay_compaction, relay_runtime

        target = relay_compaction._resolve_target(session_id)
        if target is None:
            return
        host, session, handle = target
        mark, fields = projected
        host.run_in_session(
            session, host.relay.scope.event, mark, handle=handle, data=fields,
            metadata=relay_runtime.runtime_metadata(host.runtime_id), timeout=relay_runtime.SCOPE_OP_TIMEOUT,
        )
    except Exception:
        logger.debug("BYO OTel mark for %s not recorded", hook_name, exc_info=True)
