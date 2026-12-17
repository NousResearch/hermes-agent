"""Per-turn retry receipts: one record per recovery episode, kept until its final outcome.

The tool-shape counters (``_invalid_json_retries`` / ``_invalid_tool_retries``) reset between
recovery rounds, and provider backoff waits leave no trace on the result. A receipt survives
both: it opens on the first retry of a cause, counts every attempt, and closes exactly once as

- ``repaired``: a later response or request went through,
- ``exhausted``: the recovery budget ran out and the turn ended failed,
- ``stopped``: the user (or an interrupt) ended the wait or turn first.

Receipts carry counts only (characters discarded versus already shown, seconds waited), never
the text itself, so exporting them cannot replay a reply the user already saw. Resolved
receipts land on the turn result as ``retry_receipts`` and as one status line each.
"""

from __future__ import annotations

import threading
from typing import Any, Optional

REPAIRED, EXHAUSTED, STOPPED = "repaired", "exhausted", "stopped"
_CAUSE_LABELS = {
    "invalid_tool_args": "invalid tool arguments",
    "invalid_tool_name": "unknown tool name",
    "provider_delay": "provider retry wait",
}
_lock = threading.Lock()


def reset(agent: Any) -> None:
    with _lock:
        agent._turn_retry_receipts = []
        agent._open_retry_receipts = {}


def _visible_len(agent: Any, text: Any) -> int:
    if not isinstance(text, str) or not text:
        return 0
    return len(agent._strip_think_blocks(text).strip())


def note_attempt(agent: Any, cause: str, *, response_text: Any = None, discarded: bool = False,
                 waited_s: float = 0.0) -> None:
    """Book one retry of ``cause``. ``response_text`` of a response the loop throws away
    (``discarded``) splits into what was already streamed to the user and what never showed."""
    with _lock:
        open_ = getattr(agent, "_open_retry_receipts", None)
        if open_ is None:
            return
        receipt = open_.setdefault(cause, {
            "cause": cause, "attempts": 0, "discarded_chars": 0, "delivered_chars": 0, "waited_s": 0.0,
        })
        receipt["attempts"] += 1
        receipt["waited_s"] = round(receipt["waited_s"] + max(0.0, waited_s), 1)
        if discarded:
            total = _visible_len(agent, response_text)
            delivered = min(total, _visible_len(agent, getattr(agent, "_current_streamed_assistant_text", "")))
            receipt["delivered_chars"] += delivered
            receipt["discarded_chars"] += total - delivered


def resolve(agent: Any, cause: str, resolution: str) -> Optional[dict[str, Any]]:
    """Close the open receipt for ``cause`` (no-op when none is open) and announce it."""
    with _lock:
        receipt = (getattr(agent, "_open_retry_receipts", None) or {}).pop(cause, None)
        if receipt is None:
            return None
        receipt["resolution"] = resolution
        agent._turn_retry_receipts.append(receipt)
    agent._emit_diagnostic_status(describe(receipt))
    return receipt


def describe(receipt: dict[str, Any]) -> str:
    n = receipt["attempts"]
    parts = [f"{n} attempt{'s' if n != 1 else ''}"]
    if receipt["waited_s"]:
        parts.append(f"waited {receipt['waited_s']:.1f}s")
    if receipt["discarded_chars"] or receipt["delivered_chars"]:
        parts.append(f"{receipt['discarded_chars']} chars discarded, {receipt['delivered_chars']} already shown")
    label = _CAUSE_LABELS.get(receipt["cause"], receipt["cause"])
    return f"↻ Retry {receipt['resolution']}: {label} ({', '.join(parts)})"


def export(agent: Any, result: Any) -> None:
    """Close every still-open receipt from the turn's outcome and attach the list."""
    if not isinstance(result, dict):
        return
    outcome = (STOPPED if result.get("interrupted") else
               REPAIRED if result.get("completed") and not result.get("failed") else EXHAUSTED)
    for cause in list(getattr(agent, "_open_retry_receipts", None) or {}):
        resolve(agent, cause, outcome)
    receipts = getattr(agent, "_turn_retry_receipts", None)
    if receipts:
        result["retry_receipts"] = [dict(r) for r in receipts]
