"""Call-wide launch control for one ``delegate_task`` call: a rolling window, a spend ceiling and fail-fast groups.

A call may list more tasks than ``delegation.max_concurrent_children`` when ``delegation.max_tasks_per_call`` allows
it. Every child is built up front, but it only starts once the call has a free slot, so at most
``max_concurrent_children`` of the call's children run at once, across every completion unit the call was split into
(units run on their own executors, so the bound has to live here, not in an executor). A free slot goes to the lowest
index among the children already waiting for one; units start their workers one after another and threads race to
arrive, so launch order is not list order (interleaved groups can start as 0, 2, 1, ...). Only result order is
guaranteed: each unit sorts its entries by task index. A slot is
freed when the child's worker has really exited (a timed-out child reports at once but keeps its slot while its
abandoned worker unwinds and tears down). If every slot stays wedged, cancel queued work rather than oversubscribe.

Two things can stop a waiting child from ever starting, and its result entry then says so (``status: cancelled``,
``not_started: true``):

- the call's settled children have spent ``delegation.max_cost_usd_per_call`` (running children finish; nothing new
  starts), or
- ``fail_fast`` was set and a task in the same delivery group failed: the group's queued children are cancelled first,
  then its running children are asked to stop (their entries carry ``cancel_requested_by``). Children that already
  finished keep their results, and other groups of the call keep running.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Hashable, Optional

from agent.subagents.auto_resume import waiting_on_resume
from agent.subagents.child_run import _fabricated_entry, _signal_child_stop, worker_exit_event
from agent.subagents.progress import SUBAGENT_FAILURE_STATUSES

logger = logging.getLogger(__name__)
_POLL_S = 0.5  # re-check a waiting child's own stop and the parent's at least this often
# A timed-out child's entry lands while its abandoned worker still unwinds; its slot stays taken until the worker and
# its deferred teardown finish. Bound the wait, not the lifetime of an occupied slot.
_ABANDONED_SLOT_HOLD_S = 120.0
STALLED_NOT_STARTED = "Not started: its group stopped responding and was cancelled."


def _micro_usd(value: Any) -> int:
    """Spend in whole micro-dollars (the precision ``cost_usd`` reports): summed binary floats drift, so ten $0.10
    children would total $0.9999999999999999 and never reach a $1 ceiling."""
    return round(float(value) * 1_000_000) if isinstance(value, (int, float)) else 0


def _stop_requested(agent: Any) -> bool:
    return agent is not None and getattr(agent, "_interrupt_requested", False) is True


class WaveGate:
    """Slots, spend and fail-fast state shared by every unit of one call."""

    def __init__(self, task_list: list[dict[str, Any]], agents: list[Any], limit: int, cost_cap: Optional[float],
                 fail_fast: bool) -> None:
        self.task_list, self.agents, self.limit = task_list, agents, limit
        self.cost_cap, self.fail_fast = cost_cap, fail_fast
        self._cond = threading.Condition()
        self._waiting: set[int] = set()
        self._decided: set[int] = set()
        self._running: dict[Hashable, dict[int, Any]] = {}
        # Slots of children whose entry is settled but whose worker is still alive: i -> (exit, deadline, child).
        self._held: dict[int, tuple[threading.Event, float, Any]] = {}
        self._spent_micros = 0
        self._paid: dict[int, int] = {}  # micro-dollars already charged per task: every report of it is a running total
        self._released: set[int] = set()  # never-started children already handed to their teardown (exactly once)
        self._triggers: dict[Hashable, dict[str, Any]] = {}
        self._stop_requested_by: dict[int, int] = {}
        self._stalled: set[Hashable] = set()  # units the stale monitor force-finalized (``abandon``)

    @classmethod
    def for_call(cls, task_list: list[dict[str, Any]], children: list[tuple], max_children: int,
                 cost_cap: Optional[float], fail_fast: bool) -> Optional[WaveGate]:
        """A gate when the call needs one (more children than slots, a spend ceiling, or fail-fast); else None, and
        the call runs exactly as before."""
        if len(children) <= max_children and cost_cap is None and not fail_fast:
            return None
        return cls(task_list, [c for _, _, c in children], max_children, cost_cap, fail_fast)

    @property
    def _spent(self) -> float:
        return self._spent_micros / 1_000_000

    @property
    def queues(self) -> bool:
        return len(self.agents) > self.limit

    def progress_workers(self, unit: tuple) -> Optional[tuple]:
        """Snapshot admitted workers only. None means queued, an empty tuple means finalizing."""
        with self._cond:
            active = tuple(self._running.get(unit, {}).items())
            return active if active or self._decided.issuperset(unit) else None

    def _skip_reason(self, unit: Hashable) -> Optional[str]:
        if unit in self._stalled:
            return STALLED_NOT_STARTED
        trigger = self._triggers.get(unit)
        if trigger is not None:
            return (f"Not started: task {trigger['trigger_task_index'] + 1} in this group failed and the call set "
                    "fail_fast, so the rest of the group was cancelled.")
        if self.cost_cap is not None and self._spent_micros >= _micro_usd(self.cost_cap):
            return (f"Not started: this call's finished subagents spent ${self._spent:.2f}, which reached "
                    f"delegation.max_cost_usd_per_call (${self.cost_cap:.2f}).")
        return None

    def _acquire(self, unit: Hashable, i: int, child: Any, parent: Any) -> Optional[str]:
        """Wait for a slot; ``None`` once the child may start, else why it never will."""
        with self._cond:
            self._waiting.add(i)
            try:
                while True:
                    self._reap_held()  # first: a reaped worker's late spend counts toward the ceiling below
                    why = self._skip_reason(unit)
                    if why is None and (_stop_requested(child) or _stop_requested(parent)):
                        why = "Stopped before it started: it was still waiting for a free slot."
                    if why is not None:
                        return why
                    busy = sum(len(r) for r in self._running.values()) + len(self._held)
                    if busy < self.limit and i == min(self._waiting):
                        self._running.setdefault(unit, {})[i] = child
                        return None
                    if len(self._held) >= self.limit and time.monotonic() >= max(h[1] for h in self._held.values()):
                        return "Not started: timed-out workers still occupy every slot in this call."
                    self._cond.wait(_POLL_S)
            finally:
                self._decided.add(i)
                self._waiting.discard(i)
                self._cond.notify_all()

    def _trigger(self, i: int, status: Any) -> dict[str, Any]:
        task = self.task_list[i] if i < len(self.task_list) else {}
        return {
            "trigger_task_index": i, "trigger_status": status,
            **({"trigger_key": task["key"]} if task.get("key") else {}),
            "trigger_goal": str(task.get("goal", ""))[:120],
        }

    def seed_refused(self, unit: Hashable, refused: list[dict[str, Any]]) -> None:
        """Before any of ``unit``'s children is admitted: a task its backend refused (no child) failed in this
        delivery group, so under fail_fast the group's children never start. ``refused`` lists only the refused
        entries that share the unit's group."""
        if not self.fail_fast:
            return
        failed = [e for e in refused if e.get("status") in SUBAGENT_FAILURE_STATUSES]
        if not failed:
            return
        first = min(failed, key=lambda e: e["task_index"])
        with self._cond:
            self._triggers.setdefault(unit, self._trigger(first["task_index"], first["status"]))
            self._cond.notify_all()

    def abandon(self, unit: tuple[int, ...]) -> list[int]:
        """The stale monitor force-finalized ``unit`` while its workers may still run. Its queued children never
        start, and its running workers keep their slots as abandoned ones whose hold has already expired (they sat
        out the stall threshold and grace window): a later worker exit frees a slot, but while they occupy every slot
        the call's waiting children are cancelled instead of waiting on a unit that no longer reports progress.

        Returns the unit's children that never got a slot, now claimed for release by the caller: they may still sit
        in the unit's executor queue behind the wedged worker, so ``run`` would reach them only once it exits."""
        with self._cond:
            self._stalled.add(unit)
            now = time.monotonic()
            for i, child in self._running.pop(unit, {}).items():
                self._held[i] = (worker_exit_event(child) or threading.Event(), now, child)
            unstarted = [i for i in unit if i not in self._decided and i not in self._released]
            self._released.update(unstarted)
            self._cond.notify_all()
        return unstarted

    def _claim_release(self, i: int) -> bool:
        with self._cond:
            if i in self._released:
                return False
            self._released.add(i)
            return True

    def _charge(self, i: int, micros: int) -> None:
        """Charge task ``i``'s running total once: a reaped hold and the worker's own finish both report it."""
        paid = self._paid.get(i, 0)
        if micros > paid:
            self._spent_micros += micros - paid
            self._paid[i] = micros

    def _charge_final(self, i: int, child: Any) -> None:
        """Charge the child's running total as its slot frees: its worker is gone, so no later spend can follow."""
        self._charge(i, _micro_usd(getattr(child, "session_estimated_cost_usd", None)))

    def _reap_held(self) -> None:
        """Only a worker's exit frees its slot. Account for late spend before admitting another child."""
        for i, (exited, _, child) in list(self._held.items()):
            if not exited.is_set():
                continue
            self._charge_final(i, child)
            del self._held[i]

    def _finish(self, unit: Hashable, i: int, entry: dict[str, Any], child: Any = None) -> list[Any]:
        """Account the entry and free the slot, or hold it while the child's worker still runs; returns the running
        siblings a fail-fast trigger must stop."""
        to_stop: list[Any] = []
        with self._cond:
            running = self._running.get(unit, {})
            running.pop(i, None)
            self._charge(i, _micro_usd(entry.get("_child_cost_usd")))
            # A stalled unit's worker that finally returned: its abandoned hold (and expired deadline) is replaced.
            abandoned = self._held.pop(i, None)
            exited = worker_exit_event(child)
            if exited is not None and not exited.is_set():
                deadline = abandoned[1] if abandoned else time.monotonic() + _ABANDONED_SLOT_HOLD_S
                self._held[i] = (exited, deadline, child)
            else:  # the slot frees now: spend after the entry's snapshot (a timed-out worker's tail) counts first
                self._charge_final(i, child)
            if i in self._stop_requested_by:
                entry["cancel_requested_by"] = self._stop_requested_by[i]
            elif (self.fail_fast and unit not in self._triggers
                  and entry.get("status") in SUBAGENT_FAILURE_STATUSES and not waiting_on_resume(entry)):
                # A child promised an automatic resume has not failed yet: it reports once, later.
                self._triggers[unit] = self._trigger(i, entry.get("status"))
                for j, sibling in running.items():
                    self._stop_requested_by[j] = i
                    to_stop.append(sibling)
            self._cond.notify_all()
        return to_stop

    def run(self, unit: Hashable, i: int, child: Any, start: Callable[[], dict[str, Any]], *,
            parent: Any, release_unstarted: Callable[[Any], None]) -> dict[str, Any]:
        """Start the child when the call has room for it, or return the entry saying why it never started."""
        why = self._acquire(unit, i, child, parent)
        if why is not None:
            if self._claim_release(i):  # a forced stall may have released it already (``abandon``)
                release_unstarted(child)
            return {**_fabricated_entry(i, "cancelled", why, child), "not_started": True}
        entry: dict[str, Any] = {}
        try:
            entry = start()
        except Exception as exc:
            # Publish the failure before waking queued siblings, not in the future collector.
            logger.exception("Delegated task %d failed before returning a result", i)
            entry = _fabricated_entry(i, "error", str(exc), child)
        finally:
            if isinstance(entry, dict) and "_child_cost_usd" not in entry:
                # A timeout can still have completed paid calls before the wait ended.
                accrued = getattr(child, "session_estimated_cost_usd", None)
                if isinstance(accrued, (int, float)) and accrued > 0:
                    entry["_child_cost_usd"] = float(accrued)
                    entry["cost_usd"] = round(accrued, 6)
            to_stop = self._finish(unit, i, entry if isinstance(entry, dict) else {}, child)
            # Queued work in the group is already refused (the trigger is recorded); now stop the writers.
            for sibling in to_stop:
                _signal_child_stop(sibling, "A task in this group failed and the call set fail_fast",
                                   tool_reason="delegation group cancelled after a failure")
        return entry

    def trigger_for(self, unit: Hashable) -> Optional[dict[str, Any]]:
        with self._cond:
            return self._triggers.get(unit)
