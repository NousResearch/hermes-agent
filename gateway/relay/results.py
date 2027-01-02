"""Translate relay connector replies into gateway delivery results."""

from __future__ import annotations

import math
from typing import Any

from gateway.platforms.base import _SEND_RETRY_INLINE_WAIT_CAP_SECS, SendResult


def send_result(result: dict[str, Any]) -> SendResult:
    """Keep the connector verdict for refused_for_good and the inline retry loop."""
    success = bool(result.get("success"))
    can_retry = not success and not result.get("permanent") and not result.get("ambiguous")
    delay = result.get("retry_after")
    # The wire carries seconds. Zero is meaningful, JSON booleans are not numbers.
    if not isinstance(delay, (int, float)) or isinstance(delay, bool) or not 0 <= delay < math.inf:
        delay = None
    error = result.get("error")
    if can_retry and delay is not None and delay > _SEND_RETRY_INLINE_WAIT_CAP_SECS:
        # The delivery ledger reads flood waits from error text (`flood_control:<seconds>`),
        # while the connector's original error stays in raw_response.
        error = f"flood_control:{delay}"
    return SendResult(
        success=success,
        message_id=result.get("message_id"),
        error=error,
        raw_response=result,
        retryable=can_retry and result.get("retryable") is True,
        retry_after=delay if can_retry else None,
    )
