"""Bounded structured lifecycle spans & marks onto Relay for the BYO OTel plane (``telemetry.otlp``).

Whenever ``telemetry.otlp`` export is active (in both ``fenced_metadata`` and ``full_traces``),
major operational lifecycle facts — tool approvals (with user/guardian choice, security-scan
category/reason, decision source, and outcome), subagent delegations (role, status, tool count,
duration — zero goal/summary text), and skill loads/lifecycle — are emitted as first-class child
Relay spans on the owning turn's live scope so both OTLP trace stores (Grafana Tempo, Datadog)
and span-based LLM platforms (Langfuse) display them directly in the trace waterfall.

Content-free guarantee: raw command text, file paths, user-typed deny prose, prompts, replies,
tool payloads, child goals, and child summaries are NEVER attached. Every field is either a closed
enum, an integer/boolean, a pseudonymized session token, or a static security-scanner descriptor
validated against an explicit allowlist.

When ``telemetry.otlp.include_shared_metrics_marks`` is also true (and ``telemetry.shared_metrics``
is off), the legacy closed-dimension Relay span-event marks are emitted alongside the child spans.
"""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

HANDLED_HOOKS = frozenset({"post_approval_response", "subagent_stop", "on_skill_lifecycle"})

APPROVAL_SPAN = "hermes.tool_approval"
SUBAGENT_SPAN = "hermes.subagent"

_APPROVAL_CHOICES = frozenset({
    "once", "session", "always", "deny", "smart_approve", "smart_deny",
    "timeout", "cancelled", "notify_failed", "unknown",
})
_APPROVAL_DECIDED_BY = frozenset({"human", "aux_llm", "policy", "unknown"})
_APPROVAL_TYPES = frozenset({
    "dangerous_command", "protected_file", "mcp_elicitation",
    "plugin_rule", "execute_code", "remote_write", "unknown",
})
_APPROVAL_SURFACES = frozenset({
    "cli", "gateway", "desktop", "smart", "slack", "telegram", "teams", "discord", "unknown",
})
_DELEGATION_STATUSES = frozenset({"completed", "failed", "interrupted", "unknown"})
_TOOL_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,63}$")
_STATIC_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.:()-]{0,79}$")
_DISALLOWED_LABEL_FRAGMENTS = ("/", "\\", "$", "=", "'", '"', "`", ";", "|", "&", "\n", "\r")
_KNOWN_GATE_KEYS = frozenset({
    "protected_instruction_file", "mcp_elicitation", "smart_approve", "smart_deny",
    "execute_code_guard", "remote_repo_write", "scan_incomplete",
})

_STATIC_PATTERN_DESCRIPTIONS_CACHE: frozenset[str] | None = None


def _static_pattern_descriptions() -> frozenset[str]:
    """Return the static, content-free security-scan descriptions from ``approval.detection.patterns``."""
    global _STATIC_PATTERN_DESCRIPTIONS_CACHE
    if _STATIC_PATTERN_DESCRIPTIONS_CACHE is not None:
        return _STATIC_PATTERN_DESCRIPTIONS_CACHE
    known: set[str] = set(_KNOWN_GATE_KEYS)
    try:
        from approval.detection.patterns import DANGEROUS_PATTERNS

        for _pattern, desc in DANGEROUS_PATTERNS:
            if isinstance(desc, str) and desc.strip():
                known.add(desc.strip())
    except ImportError:
        logger.debug("approval.detection.patterns unavailable; using static gate keys only")
    _STATIC_PATTERN_DESCRIPTIONS_CACHE = frozenset(known)
    return _STATIC_PATTERN_DESCRIPTIONS_CACHE


def _safe_static_label(raw: Any) -> str | None:
    """Accept ONLY known static detector descriptors (or ``plugin_rule:<slug>``) — never raw command/path text."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text or len(text) > 80:
        return None
    if any(ch in text for ch in _DISALLOWED_LABEL_FRAGMENTS):
        return None
    if text in _static_pattern_descriptions():
        return text
    if text.startswith("plugin_rule:") and _TOOL_NAME_RE.match(text[len("plugin_rule:"):]):
        return text
    # Multi-pattern join from approval/gate.py uses '; ' between known static descriptions.
    if "; " in raw:
        parts = [p.strip() for p in raw.split(";") if p.strip()]
        static = _static_pattern_descriptions()
        if parts and all(p in static for p in parts):
            joined = ", ".join(parts)[:80]
            if _STATIC_LABEL_RE.match(joined):
                return joined
    return None


def _approval_type_for(pattern_key: str | None, event: dict[str, Any]) -> str:
    pk = (pattern_key or "").lower()
    if pk == "protected_instruction_file":
        return "protected_file"
    if pk == "mcp_elicitation":
        return "mcp_elicitation"
    if pk.startswith("plugin_rule:"):
        return "plugin_rule"
    if "remote" in pk and "write" in pk:
        return "remote_write"
    tool_name = str(event.get("tool_name") or "").strip().lower()
    if tool_name == "execute_code" or pk == "execute_code_guard":
        return "execute_code"
    if pk:
        return "dangerous_command"
    return "unknown"


def _approval_choice_for(event: dict[str, Any]) -> str:
    raw = str(event.get("choice") or "").strip().lower()
    if raw in _APPROVAL_CHOICES:
        return raw
    if raw in {"allow", "allow_once", "approve", "approve_once"}:
        return "once"
    if raw in {"allow_session", "approve_session"}:
        return "session"
    if raw in {"allow_always", "permanent"}:
        return "always"
    if raw in {"reject", "denied", "block"}:
        return "deny"
    return "unknown"


def _approval_decided_by_for(event: dict[str, Any], choice: str) -> str:
    raw = str(event.get("decided_by") or "").strip().lower()
    if raw in _APPROVAL_DECIDED_BY:
        return raw
    if choice in {"smart_approve", "smart_deny"}:
        return "aux_llm"
    if choice in {"once", "session", "always", "deny"}:
        return "human"
    if choice in {"timeout", "cancelled", "notify_failed"}:
        return "policy"
    return "unknown"


def _approval_surface_for(event: dict[str, Any]) -> str:
    raw = str(event.get("surface") or "").strip().lower()
    return raw if raw in _APPROVAL_SURFACES else "unknown"


def _enabled() -> bool:
    from agent import relay_otlp_config

    return relay_otlp_config.active_settings() is not None


def _emit_legacy_marks() -> bool:
    from agent import relay_otlp_config

    settings = relay_otlp_config.active_settings()
    if settings is None or not settings.include_shared_metrics_marks:
        return False
    from . import relay_shared_metrics

    return not relay_shared_metrics.enabled()


def handles_hook(hook_name: str) -> bool:
    return hook_name in HANDLED_HOOKS and _enabled()


def _mark_for(hook_name: str, event: dict[str, Any]) -> tuple[str, dict[str, str]] | None:
    """Closed shared-metrics span-event projection (legacy ``include_shared_metrics_marks``)."""
    from . import shared_metrics_contract as contract

    if hook_name == "post_approval_response":
        attribution = "tool_call" if str(event.get("tool_call_id") or "") else "unattributed"
        mark, metric = contract.TOOL_APPROVAL_MARK, contract.TOOL_APPROVAL_METRIC
        fields: dict[str, str] | None = {"attribution": attribution, "outcome": contract.tool_approval_outcome(event)}
    elif hook_name == "on_skill_lifecycle":
        if str(event.get("action") or "").strip().lower() == "loaded":
            mark, metric, fields = contract.SKILL_LOAD_MARK, contract.SKILL_LOAD_METRIC, contract.skill_load_fields(event)
        else:
            mark, metric = contract.SKILL_LIFECYCLE_MARK, contract.SKILL_LIFECYCLE_METRIC
            fields = contract.skill_lifecycle_fields(event)
    else:
        return None
    if fields is None or not contract.counter_dimensions_are_valid(metric, fields):
        return None
    return mark, fields


def _span_for(hook_name: str, event: dict[str, Any]) -> tuple[str, str, dict[str, Any], str] | None:
    """Build ``(session_id, span_name, content_free_metadata, outcome)`` for one lifecycle hook."""
    from . import shared_metrics_contract as contract

    if hook_name == "post_approval_response":
        session_id = str(event.get("session_id") or "")
        if not session_id:
            return None
        outcome = contract.tool_approval_outcome(event)
        choice = _approval_choice_for(event)
        decided_by = _approval_decided_by_for(event, choice)
        pattern_key = _safe_static_label(event.get("pattern_key"))
        reason = _safe_static_label(event.get("description")) or pattern_key or (
            choice if choice in {"smart_approve", "smart_deny"} else None
        )
        approval_type = _approval_type_for(pattern_key, event)
        surface = _approval_surface_for(event)
        attribution = "tool_call" if str(event.get("tool_call_id") or "") else "unattributed"
        meta: dict[str, Any] = {
            "hermes.approval.outcome": outcome,
            "hermes.approval.choice": choice,
            "hermes.approval.decided_by": decided_by,
            "hermes.approval.type": approval_type,
            "hermes.approval.surface": surface,
            "hermes.approval.attribution": attribution,
            "hermes.approval.coalesced": bool(event.get("coalesced")),
        }
        if pattern_key:
            meta["hermes.approval.pattern_key"] = pattern_key
        if reason:
            meta["hermes.approval.reason"] = reason
        tool_name = str(event.get("tool_name") or "").strip()
        if tool_name and _TOOL_NAME_RE.match(tool_name):
            meta["tool.name"] = tool_name
        span_outcome = "success" if outcome == "approved" else (
            "timeout" if outcome == "timed_out" else ("cancelled" if outcome == "cancelled" else "error")
        )
        return session_id, APPROVAL_SPAN, meta, span_outcome

    if hook_name == "subagent_stop":
        session_id = str(event.get("parent_session_id") or event.get("session_id") or "")
        if not session_id:
            return None
        role_raw = str(event.get("child_role") or "leaf").strip().lower()
        role = role_raw if re.match(r"^[a-z0-9][a-z0-9_-]{0,31}$", role_raw) else "unknown"
        status_raw = str(event.get("child_status") or "unknown").strip().lower()
        status = status_raw if status_raw in _DELEGATION_STATUSES else "unknown"
        history = event.get("tool_call_history")
        tool_count = len(history) if isinstance(history, list) else 0
        try:
            duration_ms = max(0, int(event.get("duration_ms") or 0))
        except (TypeError, ValueError):
            duration_ms = 0
        meta = {
            "hermes.scope_role": "subagent",
            "hermes.delegation.role": role,
            "hermes.delegation.status": status,
            "hermes.delegation.tool_count": tool_count,
            "hermes.delegation.duration_ms": duration_ms,
        }
        child_sid = str(event.get("child_session_id") or "").strip()
        if child_sid and not any(ch.isspace() for ch in child_sid):
            meta["hermes.delegation.child_session_id"] = child_sid
        span_outcome = "success" if status == "completed" else ("interrupted" if status == "interrupted" else "error")
        return session_id, SUBAGENT_SPAN, meta, span_outcome

    if hook_name == "on_skill_lifecycle":
        session_id = str(event.get("session_id") or "")
        projected = _mark_for(hook_name, event)
        if not session_id or projected is None:
            return None
        mark, fields = projected
        meta = {f"hermes.skill.{k}": v for k, v in fields.items()}
        return session_id, mark, meta, "success"

    return None


def _emit_child_span(host: Any, session: Any, parent_handle: Any, span_name: str, meta: dict[str, Any], outcome: str) -> None:
    from agent import relay_runtime

    full_meta = relay_runtime.runtime_metadata(host.runtime_id, **meta)
    child_handle = host.run_in_session(
        session,
        host.relay.scope.push,
        span_name,
        host.relay.ScopeType.Function,
        handle=parent_handle,
        metadata=full_meta,
        timeout=relay_runtime.SCOPE_OP_TIMEOUT,
    )
    if child_handle is not None:
        host.run_in_session(
            session,
            relay_runtime.pop_relay_scope,
            host.relay,
            child_handle,
            output={"outcome": outcome},
            metadata=full_meta,
            timeout=relay_runtime.SCOPE_OP_TIMEOUT,
        )


def observe(hook_name: str, **event: Any) -> None:
    """Emit a bounded child span (and legacy mark when configured) on the owning live Relay scope. Never raises."""
    if hook_name not in HANDLED_HOOKS or not _enabled():
        return
    try:
        from agent import relay_compaction, relay_runtime

        span_spec = _span_for(hook_name, event)
        if span_spec is None:
            return
        session_id, span_name, meta, outcome = span_spec
        target = relay_compaction._resolve_target(session_id)
        if target is None:
            return
        host, session, handle = target
        _emit_child_span(host, session, handle, span_name, meta, outcome)

        if _emit_legacy_marks():
            projected = _mark_for(hook_name, event)
            if projected is not None:
                mark, fields = projected
                host.run_in_session(
                    session, host.relay.scope.event, mark, handle=handle, data=fields,
                    metadata=relay_runtime.runtime_metadata(host.runtime_id), timeout=relay_runtime.SCOPE_OP_TIMEOUT,
                )
    except Exception:
        logger.debug("BYO OTel span/mark for %s not recorded", hook_name, exc_info=True)
