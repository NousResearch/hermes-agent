"""Restart-safe replay receipts for webhook routes that act before durable admission.

``cron_job``, ``deliver_only`` and coalesced routes fire their effect without a session-authority
admission row, so the adapter's in-memory delivery set was their only replay defence and a restart
emptied it: a signed delivery replayed inside its signature window ran the routine a second time.
This ledger keeps a short receipt per (route, delivery id) in the routed profile's home, written
atomically before the effect is dispatched. It is bounded by the adapter's idempotency TTL and by
``MAX_RECEIPTS`` (oldest dropped first). A ledger that exists but cannot be read or parsed fails
closed (``LedgerUnavailable``): treating it as empty would let an accepted delivery run again.
"""
from __future__ import annotations

import json
import logging
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from utils.files import atomic_json_write

LEDGER_FILENAME = "webhook_replay_receipts.json"
MAX_RECEIPTS = 4096
_lock = threading.Lock()
logger = logging.getLogger(__name__)


class LedgerUnavailable(OSError):
    """The receipt ledger cannot be read, parsed or written; the delivery must be retried."""


@dataclass(frozen=True)
class Receipt:
    """``fresh`` when this call recorded the receipt; ``at`` is when the receipt was first written."""
    fresh: bool
    at: float


def _key(route: str, delivery_id: str) -> str:
    return f"{len(route)}:{route}:{delivery_id}"


def _valid_timestamp(path: Path, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        logger.warning("[webhook] Replay receipt ledger %s has non-numeric timestamp", path)
        raise LedgerUnavailable(f"replay receipt ledger {path} has non-numeric timestamp")
    try:
        ts = float(value)
    except OverflowError as exc:
        logger.warning("[webhook] Replay receipt ledger %s has out-of-range timestamp", path)
        raise LedgerUnavailable(f"replay receipt ledger {path} has out-of-range timestamp") from exc
    if not math.isfinite(ts):
        logger.warning("[webhook] Replay receipt ledger %s has non-finite timestamp", path)
        raise LedgerUnavailable(f"replay receipt ledger {path} has non-finite timestamp")
    return ts


def _read(path: Path) -> dict[str, float]:
    """The stored receipts; ``{}`` only when the ledger does not exist yet."""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError) as exc:
        logger.warning("[webhook] Replay receipt ledger %s is unreadable: %s", path, exc)
        raise LedgerUnavailable(f"replay receipt ledger {path} is unreadable") from exc
    if not isinstance(data, dict):
        logger.warning("[webhook] Replay receipt ledger %s is not a JSON object", path)
        raise LedgerUnavailable(f"replay receipt ledger {path} is not a JSON object")
    receipts: dict[str, float] = {}
    for k, v in data.items():
        if not isinstance(k, str):
            raise LedgerUnavailable(f"replay receipt ledger {path} has non-string key")
        receipts[k] = _valid_timestamp(path, v)
    return receipts


def claim(home: Path, route: str, delivery_id: str, now: float, ttl: float,
          before_receipt: Callable[[], None] | None = None) -> Receipt:
    """Record a receipt for this route's delivery unless a fresh one already exists.

    *before_receipt* saves work the receipt answers for (a coalesced group). It runs only for a new
    delivery and before the receipt is written: a crash between the two leaves saved work the sender
    retries into, never a receipt that refuses the retry of work nobody holds.

    Raises ``OSError`` (``LedgerUnavailable`` for an unreadable ledger) when the receipt cannot be
    read or persisted, so the caller refuses (retryable) rather than firing an effect a restart
    could repeat."""
    path = Path(home) / LEDGER_FILENAME
    key = _key(route, delivery_id)
    with _lock:
        receipts = {k: t for k, t in _read(path).items() if now - t < ttl}
        if key in receipts:
            return Receipt(fresh=False, at=receipts[key])
        if before_receipt is not None:
            before_receipt()
        receipts[key] = now
        if len(receipts) > MAX_RECEIPTS:
            receipts = dict(sorted(receipts.items(), key=lambda kv: kv[1])[-MAX_RECEIPTS:])
        atomic_json_write(path, receipts, indent=None, mode=0o600)
        return Receipt(fresh=True, at=now)


def release(home: Path, route: str, delivery_ids) -> None:
    """Forget receipts whose effect never started, so a resend of those deliveries is processed."""
    path = Path(home) / LEDGER_FILENAME
    with _lock:
        receipts = _read(path)
        dropped = [receipts.pop(_key(route, delivery_id), None) for delivery_id in delivery_ids]
        if any(at is not None for at in dropped):
            atomic_json_write(path, receipts, indent=None, mode=0o600)
