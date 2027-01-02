"""How many rows and tokens the verbatim tail may keep: the row floor, the soft token ceiling and the lean
trigger share.

Kept in its own module, re-exported by ``agent.compaction.policy``: a process updated in place may
already hold its pre-update ``policy`` in ``sys.modules``, without these names, so every caller imports
them from here, a module no older release had, which such a process loads fresh from disk. Stdlib only.
"""

from __future__ import annotations

# Below this trigger the lean share is not applied (and the summary never budgets less).
MIN_SUMMARY_TOKENS = 2_000
# Hard floor of verbatim recent rows when the budget is exhausted; the full protect_last_n would
# recreate the nothing-compactable large-tool-output case.
MAX_TAIL_MESSAGE_FLOOR = 8
# The lean tail never claims more than this share of the trigger. A configured ``threshold_tokens`` (or aux
# summariser ceiling) far below the window left the 10K floor at 83% of a 12K trigger, and the 2.5%-of-window term at
# 216% of it on a 1M window, so head + summary + tail stayed over threshold and every pre-API pass refused as "would
# grow" (the window-side twin is ``_TAIL_SHARE``).
TAIL_MAX_THRESHOLD_FRACTION = 0.50
_TAIL_SHARE = 0.20  # optional tail rows never claim more than this share of a known window


def tail_soft_ceiling(tail_budget: int, context_length: int) -> int:
    """Optional tail rows may overrun *tail_budget* by 1.5x so whole rows are kept, but never past a fifth
    of a known window; required anchors and atomic tool groups may still exceed it."""
    ceiling = int(tail_budget * 1.5)
    if context_length > 0:
        ceiling = min(ceiling, int(context_length * _TAIL_SHARE))
    return max(ceiling, tail_budget)


def lean_trigger_limit(tokens: int, threshold: int, *, floor: bool = False) -> int:
    """Apply the lean trigger share to the nominal budget and to the optional whole-row allowance."""
    if threshold <= 0 or (not floor and threshold <= MIN_SUMMARY_TOKENS):
        return tokens
    return min(tokens, int(threshold * TAIL_MAX_THRESHOLD_FRACTION))


def min_tail_rows(n_messages: int, head_end: int, protect_last_n: int) -> int:
    """Rows the tail keeps whatever their price: ``protect_last_n`` capped at :data:`MAX_TAIL_MESSAGE_FLOOR`,
    leaving at least two non-head rows summarizable so a tiny middle still saves something."""
    available = max(0, n_messages - head_end - 1)
    if available <= 1:
        return 0
    floor = max(3, min(protect_last_n, MAX_TAIL_MESSAGE_FLOOR))
    return min(floor, max(3, available - 2), available)
