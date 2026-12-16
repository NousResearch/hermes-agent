"""Invocation-scoped estimated spend ceiling (`hermes chat -q --max-budget-usd`).

The ceiling binds one process's agent, never the profile: two CI jobs under one profile each carry
their own. It reads the agent's own metering (``session_estimated_cost_usd`` / ``session_cost_status``,
kept by agent/turn_usage.py), checks before every model call, and never changes the model to stay
under it. ``strict`` refuses a route whose pricing is unknown before the first call, and stops a run
whose metering turns unknown, instead of spending without a measurable ceiling.
"""

from __future__ import annotations

import math
from typing import Any, Optional

# Distinct one-shot exit codes (0 done, 1 failed, 130 interrupted, 75/78 Kanban provider walls).
SPEND_CEILING_EXIT_CODE = 6
UNPRICED_EXIT_CODE = 5
CEILING_EXIT_REASON = "spend_ceiling_reached"
UNPRICED_EXIT_REASON = "spend_ceiling_unpriced"


def parse_ceiling(value: str) -> float:
    """argparse ``type`` for ``--max-budget-usd``: a positive, finite dollar amount."""
    import argparse
    try:
        amount = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a dollar amount: {value!r}") from None
    if not math.isfinite(amount) or amount <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive dollar amount: {value!r}")
    return amount


def bind(agent: Any, ceiling_usd: Optional[float], strict: bool) -> None:
    """Attach this invocation's ceiling to its agent (None = no ceiling). Spend is measured from here:
    a resumed or cached agent's earlier runs never count against a new invocation's ceiling."""
    agent.spend_ceiling_usd = ceiling_usd
    agent.spend_ceiling_strict = bool(strict and ceiling_usd is not None)
    agent.spend_ceiling_base_usd = float(getattr(agent, "session_estimated_cost_usd", 0.0) or 0.0)


def _route_has_pricing(agent: Any) -> bool:
    from agent.usage_pricing import has_known_pricing
    return has_known_pricing(getattr(agent, "model", "") or "", provider=getattr(agent, "provider", None),
                             base_url=getattr(agent, "base_url", None), api_key=getattr(agent, "api_key", None))


def stop_before_call(agent: Any, api_call_count: int) -> Optional[tuple[str, str, dict[str, Any]]]:
    """``(exit_reason, message, report)`` when the next model call must not be made, else None."""
    ceiling = getattr(agent, "spend_ceiling_usd", None)
    if ceiling is None:
        return None
    spent = float(getattr(agent, "session_estimated_cost_usd", 0.0) or 0.0) - float(
        getattr(agent, "spend_ceiling_base_usd", 0.0) or 0.0)
    status = getattr(agent, "session_cost_status", "unknown")
    report = {"ceiling_usd": ceiling, "estimated_usd": round(spent, 6), "model_calls": api_call_count,
              "cost_status": status, "model": getattr(agent, "model", None)}
    if getattr(agent, "spend_ceiling_strict", False):
        unpriced = not _route_has_pricing(agent) if api_call_count == 0 else status == "unknown"
        if unpriced:
            report["stop"] = "unpriced"
            return (UNPRICED_EXIT_REASON, f"Spend ceiling ${ceiling:.2f} requires pricing, but no price is known "
                    f"for {report['model']}; no further model call was made.", report)
    if spent >= ceiling:
        report["stop"] = "ceiling"
        report["overshoot_usd"] = round(spent - ceiling, 6)
        return (CEILING_EXIT_REASON, f"Spend ceiling reached: estimated ${spent:.4f} of ${ceiling:.2f} after "
                f"{api_call_count} model call(s); no further model call was made.", report)
    return None


def exit_code_for(result: Any) -> Optional[int]:
    """The one-shot exit code for a ceiling stop, else None."""
    stop = (result or {}).get("spend_ceiling") if isinstance(result, dict) else None
    if not isinstance(stop, dict) or not stop.get("stop"):
        return None
    return UNPRICED_EXIT_CODE if stop["stop"] == "unpriced" else SPEND_CEILING_EXIT_CODE
