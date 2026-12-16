"""How to fit a request the provider rejected for its size in bytes (an HTTP 413).

The remedy for too many bytes is fewer bytes, not a summary of the conversation. This turn's
own uploads are re-encoded first: the provider never accepted them, so no cached prefix is lost.
Each upload gets a byte cap from the room the rest of the request leaves; the caller re-encodes
every upload over its cap (JPEG at full resolution first) and reports back with
``settle_fit``. Bytes are base64 string lengths, the unit ``agent.image_eviction_policy`` uses.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Sequence

# "10 MB" may mean 10**7 or 10 * 2**20, and the JSON around the images is not free.
HEADROOM = 0.9
# A quoted size below this is not a request-body cap ("chunk of 0 bytes").
_MIN_LIMIT_BYTES = 64 * 1024

_UNITS = {"byte": 1, "bytes": 1, "kb": 10**3, "kib": 2**10, "mb": 10**6, "mib": 2**20,
          "gb": 10**9, "gib": 2**30}
_SIZE = re.compile(r"(\d+(?:\.\d+)?)\s*(bytes?|[kmg]i?b)\b", re.IGNORECASE)
# "Limit(bytes): 33554432" puts the unit before the number.
_LIMIT_BYTES = re.compile(r"limit\s*\(bytes\)\s*:\s*(\d+)", re.IGNORECASE)


class Fit(str, Enum):
    """What the caller does after a fit."""

    SHRUNK = "shrunk"                  # uploads re-encoded: resend once (fits if the limit was quoted)
    TEXT_BOUND = "text_bound"          # images do not explain the excess: compact text
    TURN_TOO_LARGE = "turn_too_large"  # this turn's uploads alone cannot fit: end the turn, keep the session


@dataclass(frozen=True)
class FitPlan:
    """``budget``: bytes the resend may carry. ``caps``: per-upload byte cap, in the order the
    sizes were given; an upload whose cap is below its size must be re-encoded. Empty when
    re-encoding uploads cannot fit the request (``Fit.TEXT_BOUND``). ``confirmed``: the budget
    comes from a limit the provider quoted, not the half-size guess."""

    budget: int
    caps: tuple[int, ...]
    confirmed: bool


def parse_byte_limit(error_msg: str) -> Optional[int]:
    """Smallest request size the rejection quotes, in bytes ("must be less than 20MB",
    "Limit(bytes): 33554432"); ``None`` when it quotes none."""
    text = error_msg or ""
    sizes = [int(n) for n in _LIMIT_BYTES.findall(text)]
    sizes += [int(float(n) * _UNITS[unit.lower()]) for n, unit in _SIZE.findall(text)]
    sizes = [s for s in sizes if s >= _MIN_LIMIT_BYTES]
    return min(sizes) if sizes else None


def quoted_limit(rejected_bytes: int, limit: Optional[int]) -> Optional[int]:
    """``limit`` when it is a real ceiling (below the rejected size), else ``None``."""
    return limit if limit and limit < rejected_bytes else None


def byte_budget(rejected_bytes: int, limit: Optional[int]) -> int:
    """Bytes the resend may carry. Without a quoted limit below the rejected size, the
    rejection proves only that the request was too big, so aim at half of it."""
    return int((quoted_limit(rejected_bytes, limit) or rejected_bytes // 2) * HEADROOM)


def water_fill(sizes: Sequence[int], room: int) -> list[int]:
    """Per-item caps that share ``room``: an item under its fair share keeps its size and
    leaves the rest to the larger ones."""
    caps = list(sizes)
    left = max(room, 0)
    order = sorted(range(len(sizes)), key=lambda i: sizes[i])
    for done, i in enumerate(order):
        caps[i] = min(sizes[i], left // (len(order) - done))
        left -= caps[i]
    return caps


def plan_fit(rejected_bytes: int, upload_sizes: Sequence[int], limit: Optional[int]) -> FitPlan:
    """Caps for this turn's uploads so the whole request fits ``byte_budget``."""
    budget = byte_budget(rejected_bytes, limit)
    confirmed = quoted_limit(rejected_bytes, limit) is not None
    room = budget - (rejected_bytes - sum(upload_sizes))
    if not upload_sizes or room <= 0:
        return FitPlan(budget, (), confirmed)
    return FitPlan(budget, tuple(water_fill(upload_sizes, room)), confirmed)


def settle_fit(plan: FitPlan, *, request_bytes: int, floor_bytes: int, changed: bool) -> Fit:
    """Verdict once the caller re-encoded what ``plan`` asked for. ``request_bytes`` is the
    request after the re-encode; ``floor_bytes`` the part compaction cannot remove (this turn's
    uploads plus tool definitions). Only a quoted limit proves the uploads cannot fit: against
    the half-size guess any shrink is resent and the provider decides."""
    if not plan.confirmed:
        return Fit.SHRUNK if changed else Fit.TEXT_BOUND
    if floor_bytes > plan.budget:
        return Fit.TURN_TOO_LARGE
    if changed and request_bytes <= plan.budget:
        return Fit.SHRUNK
    return Fit.TEXT_BOUND
