"""Relay rate limits on the Buzz WebSocket (#167756).

A ``rate-limited:`` CLOSED refuses one REQ for a while; it does not mean the socket is dead. Modelled on the
Buzz app client (block/buzz-app ``src/features/relay/live.ts``): a bounded number of re-sends per subscription
(``MAX_QUOTA_RETRIES``), all behind one cooldown that every pending re-send honours (``createLiveAdmission``).
"""
import asyncio
import random
import re
import time

MAX_RETRIES = 3  # re-sends of one subscription per connection; then it stays closed until the next reconnect
_BUZZ_HINT_RE = re.compile(r"retry in (\d+)s")  # Buzz: "rate-limited: quota exceeded; retry in 5s"
_NIP01_MS_RE = re.compile(r"[1-9]\d*")  # NIP-01 rate-limited param: a zero-free positive integer of milliseconds


def backoff_seconds(message: list) -> float:
    """``["CLOSED", sub, reason, <ms>]``: NIP-01's millisecond param, else Buzz's ``retry in <N>s`` in the reason
    (at least 1 s), else 5 s; NIP-01 says a missing hint never means "retry now"."""
    if len(message) > 3 and _NIP01_MS_RE.fullmatch(str(message[3])):
        return int(message[3]) / 1000
    hint = _BUZZ_HINT_RE.search(str(message[2]))
    return max(int(hint.group(1)), 1) if hint else 5.0


class RelayQuota:
    """Re-send counts for the current connection plus one cooldown shared by every pending re-send."""

    def __init__(self) -> None:
        self.until = 0.0  # time.monotonic() before which no re-send goes out; survives reconnects
        self.retries: dict[str, int] = {}  # subscription id -> rate-limited CLOSEDs on this connection

    def deny(self, subscription_id: str, message: list) -> bool:
        """Record a rate-limited CLOSED (extending the shared cooldown); True while the REQ may be re-sent."""
        self.until = max(self.until, time.monotonic() + backoff_seconds(message))
        self.retries[subscription_id] = self.retries.get(subscription_id, 0) + 1
        return self.retries[subscription_id] <= MAX_RETRIES

    async def wait(self, at_least: float = 0.0) -> None:
        """Sleep ``at_least`` seconds, then out the shared cooldown, which a later denial may extend. Up to the
        remaining wait again in jitter spreads one burst's re-sends instead of releasing them together."""
        await asyncio.sleep(at_least)
        while (remaining := self.until - time.monotonic()) > 0:
            await asyncio.sleep(remaining + random.uniform(0, remaining))
