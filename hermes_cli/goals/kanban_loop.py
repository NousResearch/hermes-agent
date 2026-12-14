"""Kanban worker goal loop: drive a goal-mode kanban worker turn by turn until it finishes its card.

The card's title + body is the goal; the /goal judge (``hermes_cli.goals.manager.judge_goal``) grades each
turn, and the worker ends the loop itself through kanban_complete / kanban_block / review hand-off.
"""
from __future__ import annotations

import logging
from typing import Any

from hermes_cli.goals.manager import DEFAULT_MAX_TURNS, _JUDGE_IMPORT_FAILURE, _truncate, judge_goal
from hermes_cli.turn_exit import turn_exit_code

logger = logging.getLogger(__name__)
KANBAN_EXTERNAL_BLOCK_KINDS = frozenset({"needs_input", "dependency"})

# Fed to a kanban goal-mode worker that hasn't completed/blocked its task yet: short, and points it
# back at the lifecycle contract (it already has the full task body).
KANBAN_GOAL_CONTINUATION_TEMPLATE = (
    "[Continuing toward this kanban task — judge says it is not done yet]\n"
    "Reason: {reason}\n\n"
    "Take the next concrete step toward completing the task. When the work "
    "is genuinely finished, call kanban_complete with a summary. If it is a "
    "code change that needs same-card review before counting as done, call "
    "kanban_request_review with a summary instead. If you are blocked and "
    "need human input, call kanban_block with kind=needs_input and a reason. "
    "Otherwise report the concrete progress made this turn."
)

# Judge says done but the worker never made a terminal board call
# (kanban_complete/kanban_request_review/kanban_block): one explicit nudge.
KANBAN_GOAL_FINALIZE_TEMPLATE = (
    "[The work looks complete, but the task is still open]\n"
    "Reason: {reason}\n\n"
    "If the task is genuinely done, call kanban_complete now with a short "
    "summary of what you did. If it is a code change awaiting same-card review, "
    "call kanban_request_review with that summary instead. If something still "
    "blocks completion, call kanban_block with the reason instead."
)


# Worker-driven terminal task statuses → loop outcome. The card's own acceptance criteria are the
# goal; the worker already has the full task body, so these outcomes stop the loop cleanly.
_KANBAN_TERMINAL_STATUSES = {
    "done": ("completed_by_worker", "worker completed the task", "task {task_id} completed by worker after {turns} turn(s)"),
    "blocked": ("blocked_by_worker", "worker blocked the task", "task {task_id} blocked by worker after {turns} turn(s)"),
    # kanban_request_review is a legitimate terminator: implementation done, awaiting a reviewer.
    "review": ("review_requested_by_worker", "worker requested review", "task {task_id} handed off for review by worker after {turns} turn(s)"),
    "changes_requested": ("changes_requested_by_reviewer", "reviewer requested changes", "reviewer returned task {task_id} for changes after {turns} turn(s)"),
}


def judge_worker_block(task, reason, kind, *, parents, judge=None):
    """Resolve a worker's requested block before settling the run. Never wait on a guessed parent."""
    if kind not in KANBAN_EXTERNAL_BLOCK_KINDS or not reason.strip():
        return kind, reason, "Explain a genuine dependency or missing human input."
    if kind == "dependency" and not parents:
        return kind, reason, "No unfinished Kanban parent exists; use needs_input for a human decision."
    from agent.portal_tags import get_affinity_scope, reset_affinity_scope, set_affinity_scope

    evidence = f"Requested external blocker ({kind}): {reason}"
    if parents:
        evidence += "\nUnfinished parents: " + ", ".join(f"{pid} ({status})" for pid, status in parents)
    goal = (f"{task.title}\n\n{task.body or ''}\n\nEvaluate the claimed blocker. Use NEEDS_USER for a "
            "required human action, BLOCKED only for an impossible goal, CONTINUE if useful work remains.")
    token = None if get_affinity_scope() else set_affinity_scope(f"kanban:{task.id}")
    try:
        options: dict[str, Any] = {"kanban_dependency": True} if kind == "dependency" else {}
        verdict, detail, parse_failed, _, unavailable = (judge or judge_goal)(
            goal=goal, last_response=evidence, **options)
        unavailable = unavailable or parse_failed
    except Exception:
        logger.warning("goal block judge failed", exc_info=True)
        verdict, detail, unavailable = "continue", "judge unavailable", True
    finally:
        if token is not None:
            reset_affinity_scope(token)
    if unavailable:
        if kind == "needs_input":
            return kind, f"Goal judge unavailable; operator must verify the reported blocker: {reason}", None
        return kind, reason, "Goal dependency not verified: judge unavailable."
    if verdict == "blocked":
        return None, f"Goal-mode judge ruled the goal unachievable: {detail}", None
    if verdict == "needs_user":
        return "needs_input", reason if kind == "needs_input" else detail, None
    if kind == "dependency" and verdict == "wait":
        return kind, reason, None
    return kind, reason, f"Goal block rejected by judge: {detail}. Continue the work on this card."


def run_kanban_goal_loop(
    *,
    task_id: str,
    goal_text: str,
    run_turn,
    task_status_fn,
    block_fn,
    claim_is_live=None,
    max_turns: int = DEFAULT_MAX_TURNS,
    first_response: str = "",
    log=None,
) -> dict[str, Any]:
    """Drive a kanban worker through a Ralph-style goal loop.

    Each iteration: stop if the worker already terminated the task (``kanban_complete`` /
    ``kanban_block`` / review hand-off); otherwise judge the latest response against ``goal_text``
    (the card's title + body) and feed a continuation or finalize nudge. A WAIT verdict is treated
    as CONTINUE (workers finish via kanban tools, not by parking).
    """

    def _log(msg: str) -> None:
        if log is not None:
            try:
                log(msg)
            except Exception:
                pass

    def _result(outcome: str, reason: str) -> dict[str, Any]:
        return {"outcome": outcome, "turns_used": turns_used, "reason": reason}

    def _status_stop() -> dict[str, Any] | None:
        try:
            status = task_status_fn()
        except Exception:
            logger.warning("kanban goal loop: status check failed; stopping", exc_info=True)
            return _result("stopped", "status check failed")
        if (terminal := _KANBAN_TERMINAL_STATUSES.get(status)) is not None:
            outcome, reason, log_fmt = terminal
            _log("kanban goal loop: " + log_fmt.format(task_id=task_id, turns=turns_used))
            return _result(outcome, reason)
        if status not in ("running", "ready"):
            # Reclaimed, edited or unexpected — let the dispatcher own it.
            _log(f"kanban goal loop: task {task_id} status={status!r}; stopping")
            return _result("goal_changed" if status == "goal_changed" else "stopped", f"status={status}")
        return None

    def _block(outcome: str, reason: str, message: str, **kwargs) -> dict[str, Any]:
        try:
            if block_fn(message, **kwargs) is not False:
                return _result(outcome, reason)
        except Exception as exc:
            _log(f"kanban goal loop: block_fn failed ({exc})")
        return _result("stopped", "could not record Goal block")

    max_turns = int(max_turns or DEFAULT_MAX_TURNS)
    if max_turns < 1:
        max_turns = DEFAULT_MAX_TURNS

    last_response = first_response or ""
    turns_used = 1   # the first turn already consumed one unit of budget
    nudged_to_finalize = False

    while True:
        if (stopped := _status_stop()) is not None:
            return stopped

        from agent.portal_tags import get_affinity_scope, reset_affinity_scope, set_affinity_scope
        affinity_token = None if get_affinity_scope() else set_affinity_scope(f"kanban:{task_id}")
        try:
            verdict, reason, _parse_failed, _wait, _transport_failed = judge_goal(goal_text, last_response)
        except Exception:
            logger.warning("kanban goal loop: judge failed on turn %s; stopping", turns_used, exc_info=True)
            return _result("stopped", "judge unavailable")
        finally:
            if affinity_token is not None:
                reset_affinity_scope(affinity_token)
        if (stopped := _status_stop()) is not None:
            return stopped
        if _transport_failed:
            if reason == _JUDGE_IMPORT_FAILURE:
                return _result("stopped", reason)
            _log(f"kanban goal loop: judge transport failed on turn {turns_used}; stopping")
            return _result("stopped", "judge transport failure")
        if claim_is_live is not None and not claim_is_live():
            # The judge can run long enough for the dispatcher lease to expire.
            return _result("stopped", "Kanban claim lost while judging")
        if verdict == "wait":
            verdict = "continue"
        _log(f"kanban goal loop: turn {turns_used}/{max_turns} verdict={verdict} reason={_truncate(reason, 120)}")

        if verdict == "needs_user":
            return _block("blocked_needs_input", reason, reason, kind="needs_input")
        if verdict == "blocked":
            return _block("blocked_unachievable", f"judge verdict blocked: {reason}",
                          f"Goal-mode judge ruled the goal unachievable: {reason}")

        if verdict == "done":
            if nudged_to_finalize:
                # Already asked once to call kanban_complete — block for review rather than spin.
                _log(f"kanban goal loop: task {task_id} judged done but worker won't finalize; blocking")
                return _block("blocked_budget", "judged done, never finalized",
                    f"Goal-mode worker's output looked complete but it never "
                    f"called kanban_complete after a finalize nudge ({reason})."
                )

            prompt = KANBAN_GOAL_FINALIZE_TEMPLATE.format(reason=_truncate(reason, 400))
            nudged_to_finalize = True
        else:
            prompt = KANBAN_GOAL_CONTINUATION_TEMPLATE.format(reason=_truncate(reason, 400))

        # Budget check BEFORE spending another turn.
        if turns_used >= max_turns:
            _log(f"kanban goal loop: task {task_id} exhausted {turns_used}/{max_turns} turns; blocking")
            return _block("blocked_budget", "turn budget exhausted",
                f"Goal-mode worker exhausted its turn budget "
                f"({turns_used}/{max_turns}) without completing the task. "
                f"Last judge verdict: {_truncate(reason, 300)}"
            )

        try:
            result = run_turn(prompt)
            if isinstance(result, dict):
                last_response = result.get("response", result.get("final_response", "")) or ""
                failed = turn_exit_code(result, kanban_worker=True) != 0
                failure_reason = result.get("failure_reason") or "unknown"
            else:
                # backward compatibility: assume it's a string
                last_response = result or ""
                failed = False
                failure_reason = None
        except Exception as exc:
            _log(f"kanban goal loop: run_turn failed ({exc}); stopping")
            return _result("stopped", f"run_turn error: {type(exc).__name__}")
        if failed:
            _log(f"kanban goal loop: worker failed on turn {turns_used} (reason={failure_reason}); stopping")
            return _result("stopped", f"worker failed: {failure_reason}")
        turns_used += 1


__all__ = ["KANBAN_GOAL_CONTINUATION_TEMPLATE", "KANBAN_GOAL_FINALIZE_TEMPLATE", "run_kanban_goal_loop"]
