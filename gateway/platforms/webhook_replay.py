"""Restart-safe replay receipts for webhook routes that act before durable admission.

``cron_job``, ``deliver_only`` and coalesced routes fire their effect without a session-authority
admission row, so the adapter's in-memory delivery set was their only replay defence and a restart
emptied it: a signed delivery replayed inside its signature window ran the routine a second time.
This ledger keeps a short receipt per (route, delivery id) in the routed profile's home, written
atomically before the effect is dispatched. It is bounded by the adapter's idempotency TTL and by
``MAX_RECEIPTS`` (oldest dropped first).
"""
from __future__ import annotations

import threading
from pathlib import Path

from utils.files import atomic_json_write, read_json_or_empty

LEDGER_FILENAME = "webhook_replay_receipts.json"
MAX_RECEIPTS = 4096
_lock = threading.Lock()


def _key(route: str, delivery_id: str) -> str:
    return f"{len(route)}:{route}:{delivery_id}"


def claim(home: Path, route: str, delivery_id: str, now: float, ttl: float) -> bool:
    """Record a receipt for this route's delivery; False when a fresh receipt already exists.

    Raises ``OSError`` when the receipt cannot be persisted, so the caller refuses (retryable)
    rather than firing an effect a restart could repeat."""
    path = Path(home) / LEDGER_FILENAME
    key = _key(route, delivery_id)
    with _lock:
        receipts = {k: float(t) for k, t in read_json_or_empty(path).items()
                    if isinstance(t, (int, float)) and now - t < ttl}
        if key in receipts:
            return False
        receipts[key] = now
        if len(receipts) > MAX_RECEIPTS:
            receipts = dict(sorted(receipts.items(), key=lambda kv: kv[1])[-MAX_RECEIPTS:])
        atomic_json_write(path, receipts, indent=None, mode=0o600)
        return True


def release(home: Path, route: str, delivery_ids) -> None:
    """Forget receipts whose effect never started, so a resend of those deliveries is processed."""
    path = Path(home) / LEDGER_FILENAME
    with _lock:
        receipts = read_json_or_empty(path)
        dropped = [receipts.pop(_key(route, delivery_id), None) for delivery_id in delivery_ids]
        if any(at is not None for at in dropped):
            atomic_json_write(path, receipts, indent=None, mode=0o600)
