"""One-shot (``-q`` / ``-Q``) delivery of a /steer the agent handed back unplaced.

A turn that ends before absorbing an accepted /steer returns it as ``result["pending_steer"]``.
The interactive CLI sends it as the next turn; a one-shot run has no next turn of its own, so it
runs the steer as up to ``LEFTOVER_STEER_TURN_LIMIT`` follow-up turns, as literal text. When it
may not run more turns (the turn failed, a Kanban worker, the bound is spent) the steer goes to
stderr so it is never dropped without a trace.
"""

from __future__ import annotations

import os
import sys
from typing import Callable, Optional

from agent.turn_failure_copy import classify_turn_outcome

# One steer per follow-up; a steer handed back by a follow-up runs too, up to this many turns.
LEFTOVER_STEER_TURN_LIMIT = 3


def pop_pending_steer(result, into: list) -> None:
    """Move ``result["pending_steer"]`` into ``into`` so a replaced result cannot lose it."""
    steer = result.pop("pending_steer", None) if isinstance(result, dict) else None
    if isinstance(steer, str) and steer.strip():
        into.append(steer)


def drain_buffered_steer(agent, into: list) -> None:
    """Take a steer still buffered on the idle agent (accepted during a turn that never reached a drain)."""
    drain = getattr(agent, "_drain_leftover_steer", None) if agent is not None else None
    steer = drain() if callable(drain) else None
    if isinstance(steer, str) and steer.strip():
        into.append(steer)


def may_run_steer_turns(result) -> bool:
    """Follow-up turns run only after a settled turn, and never in a Kanban worker: its claim may
    already be closed by the turn that just ended, so the worker log carries the steer instead.
    ``classify_turn_outcome`` is the one owner of the verdict: a result carrying ``error`` or
    ``completed=False`` without a ``failed`` key is unfinished, so a steer must not replace it and
    rewrite the run's report."""
    if os.environ.get("HERMES_KANBAN_TASK", "").strip():
        return False
    return isinstance(result, dict) and classify_turn_outcome(result) == "complete"


def report_undelivered_steers(steers: list) -> None:
    for steer in steers:
        print(f"hermes: /steer not delivered (the run ended first): {steer}", file=sys.stderr, flush=True)


def deliver_leftover_steers(
    take: Callable[[], list], run_turn: Optional[Callable[[str], bool]], *, may_run: bool,
    limit: int = LEFTOVER_STEER_TURN_LIMIT,
) -> int:
    """Run handed-back steers as follow-up turns, then report any left on stderr. Returns turns run.

    ``take()`` returns (and clears) the steers waiting now; ``run_turn(text)`` runs one turn with
    ``text`` as the literal user message and returns whether a further turn may follow it.
    """
    ran = 0
    while may_run and run_turn is not None and ran < limit:
        steers = take()
        if not steers:
            return ran
        ran += 1
        may_run = bool(run_turn("\n".join(steers)))
    report_undelivered_steers(take())
    return ran
