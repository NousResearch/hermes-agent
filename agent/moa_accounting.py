"""MoA advisor-spend primitives shared by the facade (``moa_loop``), the ledger (``turn_usage``) and route swaps.

Separate from ``turn_usage`` and ``usage_pricing``: a v1.0.8 process that outlives ``hermes update`` keeps those two in
memory and loads ``route_binding`` and ``moa_loop`` from the new files on its first provider fallback, so names added
there would fail the fallback.
"""

from __future__ import annotations

import math
from typing import Any, Optional


def positive_finite_usd(value: Any) -> Optional[float]:
    """Return a finite positive USD float, else None (rejects NaN/Inf/negative/non-numeric)."""
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if math.isfinite(parsed) and parsed > 0.0 else None


def has_token_usage(usage: Any) -> bool:
    """True when a ``CanonicalUsage`` reports any tokens."""
    return usage.total_tokens > 0 or usage.reasoning_tokens > 0


def has_moa_accounting(client: Any) -> bool:
    """True for a client that holds advisor fan-out spend: the MoA facade."""
    return client is not None and hasattr(client, "consume_reference_usage")


def retire_moa_facade(agent: Any, old_client: Any, new_client: Any = None, *, model: Optional[str] = None) -> bool:
    """Flush and retire ``old_client`` when a route/client swap replaces or drops it."""
    if old_client is new_client or not has_moa_accounting(old_client):
        return False
    from agent.turn_usage import flush_pending_moa_usage  # health: allow PLC0415 -- MoA facades only; ordinary clients need no ledger
    return flush_pending_moa_usage(agent, moa_client=old_client, model=model, retire=True)
