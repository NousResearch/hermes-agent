"""Which limit a Google 429 names, read from its structured details.

Google answers every limit with HTTP 429, ``RESOURCE_EXHAUSTED`` and nearly the same sentence, and puts a wait of
seconds beside all of them. Only ``google.rpc.QuotaFailure`` tells a minute window from a day's allowance or from a
model the plan does not include; the monthly spending cap arrives with no details at all.
"""

from __future__ import annotations

import re
import time
from typing import Any, Optional

# "Your project has exceeded its monthly spending cap." / "Your billing account has exceeded ...": Google's sentence.
_SPENDING_CAP = "has exceeded its monthly spending cap"
_PACIFIC_MIDNIGHT_UTC = 8 * 3600  # daily quotas reset at midnight Pacific; in summer this is one hour late
_DAY = 86400
_NO_ALLOWANCE_REST = 3600  # a plan upgrade can bring the model back, so not the year an entitlement bench lasts


def _zero_allowance(violation: dict[str, Any], message: str) -> bool:
    """Google leaves a ``quotaValue`` of 0 out of the JSON; then only the sentence has it ("limit: 0, model: ...")."""
    value = violation.get("quotaValue")
    return "limit: 0," in message if value is None else str(value) == "0"


def google_quota_wall(payload: Any, message: str = "") -> Optional[tuple[str, dict[str, Any]]]:
    """``(failure reason, error context)`` of a Google 429 that a short wait does not clear, else None.

    ``model_credits`` in the context refuses one model, not the key; its ``reset_at`` replaces the wait of
    seconds the response carries. *message* is lowercased."""
    if not isinstance(payload, dict) or payload.get("status") != "RESOURCE_EXHAUSTED":
        return None
    if _SPENDING_CAP in message:
        return "billing", {}
    details = payload.get("details")
    violations = [v for d in (details if isinstance(details, list) else ())
                  if isinstance(d, dict) and str(d.get("@type")).endswith("/google.rpc.QuotaFailure")
                  for v in (d.get("violations") or ()) if isinstance(v, dict)]
    per_model = [v for v in violations if "PerModel" in str(v.get("quotaId"))]
    now = time.time()
    if any(_zero_allowance(v, message) for v in per_model):
        return "model_entitlement", {"model_credits": True, "reset_at": now + _NO_ALLOWANCE_REST}
    if any("PerDay" in str(v.get("quotaId")) for v in per_model):
        return "rate_limit", {"model_credits": True, "reset_at": now + _DAY - (now - _PACIFIC_MIDNIGHT_UTC) % _DAY}
    return None
