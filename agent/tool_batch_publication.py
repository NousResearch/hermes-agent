"""Land a concurrent tool batch's results: each durable as soon as it finishes, the transcript in call order.

In ``[A (slow), B (fast)]`` B's finished result must not wait in memory for A: a process death while A
runs would lose it, and the model would run B again. So the batch's calling (turn) thread wakes on every
completion and commits what finished at once:

* the next slot in call order is appended to ``messages`` and flushed;
* a slot that finished AHEAD of an earlier, still-running one is held out of the live transcript and
  flushed to the session DB after it. It joins ``messages`` once every earlier slot has landed; its
  persistence marker makes the flush skip it, so it is written once, then rewritten in place only if the
  guardrail adds a note or stub. Every flush of the batch carries the
  held rows, so a session row deleted mid-batch is recreated with them. The live transcript, and so
  the next request, reads in call order; the stored rows are in finish order, and the
  ``order_tool_results_by_call`` repair pass puts the replayed transcript back in call order.

The guardrail reads the calls as the model wrote them: its identical-call streak and cycle checks
depend on the order it observes results in, so finish order would make a repeat look consecutive (or
not) by timing. A held row is written unobserved and observed when it joins ``messages``, after every
earlier slot. Until every sibling has passed ``before_call`` (or finished), even the next slot is held: an
observation landing first would decide by timing whether a queued sibling runs. When that observation
adds a note or reference stub, the row's content is rebuilt from the
observed result through the in-order path's own steps (spill, the subdirectory hints and plugin notices
the row already carries, the untrusted-data wrapper) and rewritten onto its stored row, which no request
has carried yet; a rewrite the store refuses leaves the live row as stored, without the guardrail output.
Its ``tool.completed`` event carries the result without that output. Rows ``_fail`` hands over stay
unobserved, as rows after a failed write do on the in-order path; a commit that raises hands them over
the same way before the exception propagates.

Every write goes through the agent's own flush, so the session's turn-lease and authority fences refuse
a stale owner's write exactly as on the in-order path. A failed write stops the batch
(``_incremental_persistence_failed``): nothing more lands and no parked worker starts. The held rows,
the unwritten one included, then join ``messages`` after the slots already there, so turn finalization
retries the unwritten row and the live transcript holds every row the store holds. After a refusal, completed siblings join the live transcript at ``finish`` for the
final save, without a second incremental write or a completion event. Console lines
print after the batch in call order; ``tool.completed`` (with its call id) and the completion callbacks
fire as each row becomes durable, so they arrive in completion order.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Optional
from uuid import uuid4

from agent import plugin_live_notes
from agent.interrupt_control import cancellation_cause, cancellation_metadata, interrupt_skip_wording
from agent.message_metadata import current_turn_token, tag_turn_row
from agent.steer_break import STEER_SKIP_OUTCOME, STEER_SKIPPED_RESULT
from session_rules.turns import _DB_PERSISTED_MARKER
from tools.connectors.dispatch_facts import DispatchFacts

logger = logging.getLogger(__name__)


@dataclass
class _HeldSlot:
    """A slot that finished ahead of an earlier one: its durable row, the subdirectory hints and plugin
    notices on it (consumed once, so a rebuild reuses them), its dispatch facts (the untrusted source a
    rebuild wraps it as), and the guardrail observation it waits for."""

    ref: Any
    facts: DispatchFacts = field(default_factory=DispatchFacts)
    row: Optional[dict] = None
    subdir_hints: str = ""
    notices: str = ""
    observation: Optional[tuple] = None

    def defer_observation(self, name, args, result, *, failed: bool, tool_call_id: str = "") -> Any:
        """Stand in for the guardrail observation: keep its arguments for ``_join``. The result is copied as
        the guardrail would read it, before hints land on a multimodal one in place."""
        self.observation = (name, args, result if isinstance(result, str) else copy.deepcopy(result), failed,
                            tool_call_id)
        return result


def _interrupted_active_result(agent, name: str) -> str:
    """Result text for a call an interrupt caught mid-flight: it already ran, so its effects are unknown."""
    return (f"[Tool execution interrupted — {name} was already running, so its effects are unknown. "
            f"Check what it changed before repeating it. {interrupt_skip_wording(agent)}]")


def _unfinished_tool_result(agent, ref, *, timed_out: bool, timeout_s: float | None,
                            started: bool, refused: bool = False, steered: bool = False) -> tuple[str, float, Optional[str]]:
    """Synthesize the result for a slot no worker filled (deadline, interrupt, steer, or a thread that never returned),
    emit its terminal post_tool_call; ``(function_result, tool_duration, effect_disposition)``. ``started`` = may have acted."""
    if timed_out:
        suffix = f"{timeout_s:.1f}s" if timeout_s is not None else "the configured timeout"
        function_result = f"Error executing tool '{ref.name}': timed out after {suffix}"
        outcome = dict(duration_ms=int((timeout_s or 0.0) * 1000), status="timeout", error_type="tool_timeout", error_message=function_result, cancellation=cancellation_cause(agent, started=started, issuer="timeout"))
        tool_duration, effect_disposition = float(timeout_s or 0.0), "unknown" if started else "none"
    elif agent._interrupt_requested:
        function_result = _interrupted_active_result(agent, ref.name) if started else (
            f"[Tool execution cancelled — {ref.name} was skipped. {interrupt_skip_wording(agent)}]")
        outcome = dict(status="cancelled", **cancellation_metadata(agent, started=started))
        tool_duration, effect_disposition = 0.0, "unknown" if started else "none"
    elif steered and not started:
        function_result, outcome = STEER_SKIPPED_RESULT.replace("{name}", ref.name), STEER_SKIP_OUTCOME
        tool_duration, effect_disposition = 0.0, "none"
    elif refused and not started:
        function_result = f"[Tool execution cancelled — {ref.name} was skipped because a tool result could not be saved.]"
        outcome = dict(status="cancelled", error_type="tool_interrupted", error_message=function_result,
                       cancellation=cancellation_cause(agent, started=False, issuer="session_persistence_failed"))
        tool_duration, effect_disposition = 0.0, "none"
    else:
        function_result = f"Error executing tool '{ref.name}': thread did not return a result"
        outcome = dict(status="error", error_type="thread_missing_result", error_message=function_result)
        tool_duration, effect_disposition = 0.0, "unknown" if started else "none"
    ref.emit_post(agent, function_result, **outcome)
    return function_result, tool_duration, effect_disposition


class ConcurrentBatchLanding:
    """Commit one concurrent batch's slots as they finish (``on_progress``) and close it (``finish``)."""

    def __init__(self, agent, messages: list, effective_task_id: str, batch, budget) -> None:
        self.agent, self.messages, self.effective_task_id = agent, messages, effective_task_id
        self.turn_token = current_turn_token()  # captured here: rows land from worker threads
        self.batch, self.budget = batch, budget
        self.next_slot = 0  # every slot below it is in ``messages``
        self.admitting = True  # a sibling may still reach ``before_call``: every slot lands held
        self.ahead: dict[int, _HeldSlot] = {}  # durable rows waiting for an earlier slot to land
        self.console: dict[int, tuple] = {}  # slot -> (ref, duration, display result), printed by ``finish``
        self.failed = False
        self.running_label = getattr(agent, "_current_tool", None)  # the batch's "a, b" status label

    def run(self) -> None:
        self.batch.on_progress = self.on_progress
        try:
            self.batch.run()
        except BaseException:
            self._fail()
            raise

    def on_progress(self) -> None:
        """Commit every finished, uncommitted slot: in call order when it is next, ahead otherwise."""
        if self.failed:
            return
        if self.admitting and all(event.is_set() or self.batch.results[i] is not None
                                  for i, event in self.batch.admissions.items()):
            self._end_admission()
        for index, outcome in enumerate(self.batch.results):
            if index < self.next_slot or index in self.ahead or outcome is None:
                continue
            if not self._commit(index, outcome):
                self._refused()
                return
        if self.running_label and self.next_slot < len(self.batch.results):
            self.agent._current_tool = self.running_label  # a commit cleared it while others still run

    def finish(self) -> bool:
        """Commit the rest in call order (synthesizing a result for any slot no worker filled) and print
        the console lines; False when a write failed (the caller must stop)."""
        if self.admitting and not self.failed:  # an interrupted or timed-out batch admits no one else
            self._end_admission()
        for index in range(self.next_slot, len(self.batch.results)):
            if self.failed:
                if index not in self.ahead:
                    self._commit(index, self.batch.results[index])
                continue
            if index < self.next_slot:
                continue  # landed by the drain after an earlier commit
            # A worker may finish between the deadline snapshot and this loop; prefer its real result.
            if not self._commit(index, self.batch.results[index]):
                self._refused()
        if self.failed:
            self._release_held()
        self._print_console()
        return not self.failed

    def _commit(self, index: int, outcome) -> bool:
        """Commit one slot; a commit that raises closes the batch as a refused write does, so the live
        transcript still holds every row the store already has, then propagates."""
        try:
            return self._commit_slot(index, outcome)
        except BaseException:
            self._fail()
            raise

    def _commit_slot(self, index: int, outcome) -> bool:
        from agent import tool_executor as te

        agent, pc = self.agent, self.batch.parsed_calls[index]
        if outcome is None:
            ref, is_error, blocked = pc.ref(self.effective_task_id), True, False
            function_result, tool_duration, effect_disposition = _unfinished_tool_result(
                agent, ref, timed_out=index in self.batch.timed_out_indices, timeout_s=self.batch.timeout_s,
                started=index in self.batch.started_indices, refused=self.failed,
                steered=self.batch.steer_break.skips_rest(),
            )
        else:
            ref, function_result, tool_duration = outcome.ref, outcome.result, outcome.duration
            is_error, blocked = outcome.is_error, outcome.blocked
            effect_disposition = "none" if blocked else None
            if pc.parse_error is not None:
                ref.emit_invalid_arguments(agent, outcome.result)
        facts = outcome.facts if outcome else DispatchFacts()
        held = _HeldSlot(ref, facts) if self.failed or self.admitting or index != self.next_slot else None
        committed = te._commit_tool_result(
            agent, self.messages, ref, function_result,
            budget=self.budget, tool_duration=tool_duration, is_error=is_error, blocked=blocked,
            effect_disposition=effect_disposition, observed=outcome is not None,
            facts=facts,
            error_preview=lambda res: te._multimodal_text_summary(res)[:200],
            land=self._lander(index, held), guardrail=held.defer_observation if held else None,
        )
        if committed is None:
            return False
        _persisted, display_result, risk_metadata = committed
        self.console[index] = (ref, tool_duration, display_result)
        te._emit_tool_complete_and_risk(agent, ref, display_result, risk_metadata, blocked)
        return True

    def _lander(self, index: int, held: Optional[_HeldSlot]) -> Callable[[dict, str, str], bool]:
        def land(tool_message: dict, subdir_hints: str, notices: str) -> bool:
            from agent import tool_executor as te

            tag_turn_row(tool_message, self.turn_token)  # before it is held or flushed ahead
            if held is not None:  # held before the write: a failed one is retried at turn end
                held.row, held.subdir_hints, held.notices = tool_message, subdir_hints, notices
                self.ahead[index] = held
            else:
                self.messages.append(tool_message)
            if self.failed:
                return False
            landed = te._flush_session_db_after_tool_progress(
                self.agent, self.messages, stage=f"tool result {tool_message.get('name')}{' (ahead)' if held else ''}",
                ahead=self._held_rows())
            if held is None:
                self.next_slot += 1
                if landed:
                    self._drain()
            return landed
        return land

    def _held_rows(self) -> tuple[dict, ...]:
        return tuple(slot.row for _index, slot in sorted(self.ahead.items()) if slot.row is not None)

    def _end_admission(self) -> None:
        """Every sibling has passed ``before_call``: observe and append the held rows that are next in order."""
        self.admitting = False
        try:
            self._drain()
        except BaseException:
            self._fail()
            raise

    def _drain(self) -> None:
        """Append every durable row waiting on the slots already in ``messages``."""
        while self.next_slot in self.ahead:
            held = self.ahead[self.next_slot]  # still held while observed: a raise hands it to ``_fail``
            self._join(held)
            self.messages.append(tag_turn_row(held.row, self.turn_token))
            del self.ahead[self.next_slot]
            self.next_slot += 1

    def _join(self, held: _HeldSlot) -> None:
        """Observe a held slot now that every earlier slot has landed. When that adds output, rebuild the row's
        content from the observed result the way the in-order path builds it, and rewrite the stored row."""
        from agent import tool_executor as te

        row = held.row
        if held.observation is None or row is None:
            return
        name, args, result, failed, call_id = held.observation
        # A note lands on an envelope in place: observe a copy, so ``result`` shows whether it added output.
        subject = result if isinstance(result, str) else copy.deepcopy(result)
        observed = self.agent._append_guardrail_observation(name, args, subject, failed=failed, tool_call_id=call_id)
        if observed == result:
            return
        # Under a name of its own: the stored row's preview points at the first spill, which a refused or
        # failed rewrite must leave whole, and no other call's id plus a suffix may name the same file.
        spill_ref = replace(held.ref, call_id=f"{call_id}_observed_{uuid4().hex}")
        spilled = te._spill_tool_result(spill_ref, observed, self.budget)
        _hinted, rebuilt = te._tool_result_row(self.agent, held.ref, spilled, held.subdir_hints, held.facts)
        if held.notices:
            plugin_live_notes.append_notices(rebuilt, held.notices)
        before = row.get("content")
        if rebuilt["content"] == before:
            return
        row["content"] = rebuilt["content"]
        if row.get(_DB_PERSISTED_MARKER) and not te.sync_rewritten_tool_rows(self.agent, [row], [before]):
            row["content"] = before  # the store kept the unobserved row: the next request must read the same
            logger.warning("Guardrail output for tool result %s not stored; its row stays as saved", call_id)
            return
        te.release_replaced_skill_views(self.effective_task_id, [row], [before])

    def _fail(self) -> None:
        """A write failed: land nothing more, start nothing more (parked workers never dispatch), and hand
        the held rows to the live transcript in call order, as on the in-order path a failed row stays."""
        self._refused()
        self._release_held()

    def _refused(self) -> None:
        self.failed = True
        self.batch.gate.abandon()

    def _release_held(self) -> None:
        self.messages.extend(tag_turn_row(row, self.turn_token) for row in self._held_rows())
        self.ahead.clear()

    def _print_console(self) -> None:
        from agent import tool_executor as te

        agent = self.agent
        for index in sorted(self.console):
            ref, tool_duration, display_result = self.console[index]
            if agent._should_emit_quiet_tool_messages():
                cute_msg = te._get_cute_tool_message_impl(ref.name, ref.args, tool_duration, result=display_result)
                agent._safe_print(f"  {cute_msg}")
            elif te._tool_progress_enabled(agent):
                te._print_tool_completed(agent, index + 1, tool_duration, te._multimodal_text_summary(display_result))
