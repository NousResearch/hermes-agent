"""The model route a goal judge uses when it runs between turns."""
from __future__ import annotations

from typing import Any


def judge_on_agent_route(agent: Any):
    """Bind ``agent``'s route for a goal judge that runs between its turns, when no live route is
    bound: an ``auto`` judge then follows the session, not the config default (#170166). Call it right
    before each judgment so a fallback or key rotation in the latest turn is honored."""
    from agent.auxiliary_client import scoped_runtime_main
    current = getattr(agent, "_current_main_runtime", None)
    return scoped_runtime_main(current() if callable(current) else None)
