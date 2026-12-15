"""What a finished turn leaves behind, for ``on_session_end`` observers.

The hook already says whether the turn completed, failed or was interrupted; this adds the work that
outlives it, as one owner-only snapshot taken when the hook fires:

- ``subagents.carried_forward``: this conversation's children still running (background units survive a turn
  stop on purpose, so they finish later and report on their own);
- ``subagents.cancelling``: children a stop already ended that are still closing their resources;
- ``subagents.waiting_to_resume``: children waiting on a promised automatic resume (a provider limit reset);
- ``processes``: background processes this turn's task owns still running, and how many of them will
  report their exit into a later turn (``notify_on_complete``).

Counts only, never a goal or a command, so a hook payload or an outbound webhook carries no prompt text.
Live and cancelling children are read under the registry's one lock, so a child finishing during the capture
is in exactly one bucket; the resume ledger is read after and only adds ids not already counted.
"""

from __future__ import annotations

import time
from typing import Any, Optional


def _subagent_counts(agent: Any) -> dict[str, int]:
    from agent.subagents.auto_resume import waiting_entries
    from agent.subagents.registry import (
        _active_subagents, _active_subagents_lock, _owns_subagent_record, _recent_subagents,
    )

    with _active_subagents_lock:
        live = list(_active_subagents.values())
        stopping = [(sid, r) for sid, r in _recent_subagents.items() if r.get("state") == "stopping"]
    running = {r.get("subagent_id") for r in live if _owns_subagent_record(r, agent)}
    cancelling = {sid for sid, r in stopping if _owns_subagent_record(r, agent)} - running
    waiting = {w.get("subagent_id") for w in waiting_entries(agent)} - running - cancelling
    return {"carried_forward": len(running), "cancelling": len(cancelling), "waiting_to_resume": len(waiting)}


def _process_counts(task_id: Optional[str]) -> dict[str, int]:
    from terminal_backends.process_registry import process_registry

    if not task_id:
        return {"running": 0, "will_notify": 0}
    with process_registry._lock:
        owned = [s for s in process_registry._running.values() if s.owner_task_id == task_id and not s.exited]
    return {"running": len(owned), "will_notify": sum(1 for s in owned if s.notify_on_complete)}


def outstanding_work(agent: Any, task_id: Optional[str]) -> dict[str, Any]:
    """The snapshot described in the module docstring, stamped with its capture time (epoch seconds)."""
    return {"captured_at": time.time(), "subagents": _subagent_counts(agent), "processes": _process_counts(task_id)}


__all__ = ["outstanding_work"]
