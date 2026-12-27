"""Translate relay connector replies into gateway delivery results."""

from __future__ import annotations

import math
from typing import Any

from gateway.platforms.base import SendResult


def send_result(result: dict[str, Any]) -> SendResult:
    """Keep the connector verdict for refused_for_good and the inline retry loop."""
    success = bool(result.get("success"))
    can_retry = not success and not result.get("permanent") and not result.get("ambiguous")
    delay = result.get("retry_after")
    # The wire carries seconds. Zero is meaningful, JSON booleans are not numbers.
    if not isinstance(delay, (int, float)) or isinstance(delay, bool) or not 0 <= delay < math.inf:
        delay = None
    return SendResult(
        success=success,
        message_id=result.get("message_id"),
        error=result.get("error"),
        raw_response=result,
        retryable=can_retry and result.get("retryable") is True,
        retry_after=delay if can_retry else None,
    )
