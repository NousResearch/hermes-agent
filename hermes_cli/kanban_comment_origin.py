"""Who wrote a board comment, recorded when it is written (``task_comments.origin``).

An author name cannot say it: a person typing ``hermes kanban comment`` and an agent running as the
same profile sign with the same name. A running worker takes a person's note as the user speaking
and an agent's note as information, so every writer records which one it is.
NULL means nothing showed which: an older Hermes wrote it, or a command without a terminal.
"""

from __future__ import annotations

from typing import Optional

USER = "user"
AGENT = "agent"


def agent_origin(task_id: Optional[str]) -> str:
    """An agent's comment, naming the card it was working on when it has one."""
    return f"{AGENT}:{task_id}" if task_id else AGENT


def agent_card(origin: Optional[str]) -> str:
    """The card the writing agent was working on, or ``""``."""
    return (origin or "").partition(":")[2]
