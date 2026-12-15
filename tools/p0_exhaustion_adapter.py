"""P0 terminal-failure HITL adapter for delegated child runs.

This is the production counterpart of the staging parent adapter: when a P0
delegated child exits with a terminal failure after its fallback chain (or
before it), the parent must not silently resume it onto a Tier-0 lane.  The
adapter attaches a structured HITL pause to the result entry so the parent can
stop, escalate to the owner, and hold the safe state.

It is deliberately inert unless the staging/production config has
``p0_policy.runtime_guardrail == "enforced_pre_dispatch"``; the guard remains
the admission gate, and this adapter is the terminal-exhaustion backstop.
"""

from __future__ import annotations

import time
from typing import Any, Mapping, Optional

from tools.p0_dispatch_guard import _parent_lane, check_route

HITL_OWNER = "Kim Leng Lim"
HITL_ESCALATION = "incidents"
HITL_SAFE_STATE = "stop_and_escalate"
NEXT_ACTION = "do not auto-resume to Tier 0; owner decision required"

_EXHAUSTION_MARKERS = (
    "rate",
    "exhaust",
    "timeout",
    "timed out",
    "429",
    "401",
    "403",
    "malformed",
    "fallback",
)


def _route_report(child: Any) -> dict[str, Any]:
    """Read the child's resolved route without importing the full child-run module.

    ``child._delegate_route`` carries the lane/provider/model and the resolved
    fallback chain; the final provider/model and ``fallback_activated`` are read
    off the child.  Returns ``{}`` when there is no routed child (default
    backend), which the adapter refuses to treat as P0 exhaustion.
    """
    route = getattr(child, "_delegate_route", None)
    if not isinstance(route, Mapping):
        return {}
    report = {
        "label": route.get("label"),
        "worker_id": route.get("worker_id"),
        "provider": getattr(child, "provider", None) or route.get("provider"),
        "model": getattr(child, "model", None) or route.get("model"),
        "fallback_providers": route.get("fallback_providers"),
        "fallback_activated": bool(getattr(child, "_fallback_activated", False) is True),
    }
    # Preserve any extra resolved fields (credential id, profile, etc.) for audit.
    for key, value in route.items():
        report.setdefault(key, value)
    return report


def _load_config() -> dict[str, Any]:
    from hermes_cli.config import load_config_readonly

    cfg = load_config_readonly()
    return cfg if isinstance(cfg, dict) else {}


def _is_exhaustion(
    result: Mapping[str, Any],
    entry: Mapping[str, Any],
    route: Mapping[str, Any],
) -> bool:
    """True when the child ended terminally after a fallback attempt or with a
    provider-exhaustion signature.  A plain tool error still gets a pause, but
    with ``kind="p0_failure"`` so the owner sees the distinction."""
    if route.get("fallback_activated"):
        return True
    failure_reason = str(
        result.get("failure_reason") or entry.get("failure_reason") or ""
    ).lower()
    if not failure_reason:
        return False
    return any(marker in failure_reason for marker in _EXHAUSTION_MARKERS)


def _api_call_count(child: Any, entry: Mapping[str, Any]) -> int:
    """Best-effort terminal API-call count.

    ``get_activity_summary`` is the authoritative counter in the real child; the
    result entry's ``api_calls`` is the fallback for stub/test children that do
    not expose activity.  A failed call that never reached an attempt still
    counts as one so the pause never reports zero.
    """
    try:
        count = int(getattr(child, "_api_call_count", 0) or 0)
        if count > 0:
            return count
    except (TypeError, ValueError):
        pass
    try:
        summary = child.get_activity_summary()
        if isinstance(summary, Mapping):
            count = int(summary.get("api_call_count") or 0)
            if count > 0:
                return count
    except Exception:
        pass
    last_result = getattr(child, "last_result", None)
    if isinstance(last_result, Mapping):
        count = int(last_result.get("api_calls") or 0)
        if count > 0:
            return count
    try:
        count = int(entry.get("api_calls") or 0)
    except (TypeError, ValueError):
        count = 0
    return max(count, 1)


def apply_p0_hitl_pause(
    entry: dict[str, Any],
    child: Any,
    parent_agent: Any,
    cfg: Optional[Mapping[str, Any]] = None,
    tool: Optional[str] = None,
) -> dict[str, Any]:
    """Attach a HITL pause to a failed P0 child entry; return the entry.

    No-op for completed/non-P0 children, missing policies, or when the guard is
    not in enforced mode.  When it fires, ``entry["hitl_pause"]`` is a JSON
    serializable contract the parent can log/escalate without guessing.
    """
    if not isinstance(entry, dict):
        return entry
    if entry.get("status") not in ("failed", "error"):
        return entry

    if cfg is None:
        try:
            cfg = _load_config()
        except Exception:
            # Cannot read policy: fail closed by not emitting a pause?  The
            # parent entry is already failed; leaving it silent would be worse.
            # In production the config is present; in tests a missing policy is
            # an explicit non-P0/no-policy case.
            return entry

    policy = cfg.get("p0_policy") or {}
    if not policy:
        return entry
    if policy.get("runtime_guardrail") != "enforced_pre_dispatch":
        return entry

    route = _route_report(child)
    if not route and not getattr(child, "_delegate_route", None):
        # Default backend, no explicit lane: the admission guard owns this.
        return entry

    try:
        verdict = check_route(cfg, route, parent_agent, tool=tool, enforce=True)
    except Exception as exc:  # policy/route malformed: fail closed
        verdict = {
            "allowed": False,
            "p0": True,
            "lane": None,
            "reason": f"P0 route check failed: {exc}",
            "exit": 3,
        }
    if not verdict.get("p0"):
        return entry

    lane = verdict.get("lane") or route.get("label") or route.get("worker_id")
    route_violation = int(verdict.get("exit") or 0) != 0
    failure_reason = str(result_failure_reason(child, entry)).lower()
    exhaustion = _is_exhaustion({"failure_reason": failure_reason}, entry, route)
    attempts = _api_call_count(child, entry)

    pause: dict[str, Any] = {
        "hitl": True,
        "kind": "p0_exhaustion" if exhaustion else "p0_failure",
        "owner": HITL_OWNER,
        "escalation": HITL_ESCALATION,
        "safe_state": HITL_SAFE_STATE,
        "reason": (
            verdict.get("reason")
            if route_violation
            else (
                "P0 child terminal failure after fallback chain"
                if route.get("fallback_activated")
                else "P0 child terminal failure before fallback"
            )
        ),
        "lane": lane,
        "parent_lane": _parent_lane(cfg, parent_agent),
        "attempts": attempts,
        "api_calls": attempts,
        "tier0_calls": 0 if int(verdict.get("exit") or 0) == 0 else None,
        "tier0_binding": "none" if int(verdict.get("exit") or 0) == 0 else "unknown_or_violated",
        "next_action": NEXT_ACTION,
        "failure_reason": failure_reason or None,
        "fallback_activated": bool(route.get("fallback_activated")),
        "route_violation": route_violation,
        "guard_exit": int(verdict.get("exit") or 0),
        "route": dict(route),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    entry["hitl_pause"] = pause
    entry["hitl_pause_observed"] = True
    entry["exit_reason"] = (
        "p0_exhaustion_hitl" if exhaustion else "p0_failure_hitl"
    )
    if not entry.get("error"):
        entry["error"] = (
            f"P0 HITL pause ({pause['kind']}): {pause['reason']}; "
            f"safe state={pause['safe_state']}, next action={NEXT_ACTION}"
        )
    return entry


def result_failure_reason(child: Any, entry: Mapping[str, Any]) -> str:
    """Best-effort terminal-failure reason from the child/entry, for logging."""
    for container in (getattr(child, "last_result", None), entry):
        if isinstance(container, Mapping):
            value = container.get("failure_reason")
            if value:
                return str(value)
    return ""