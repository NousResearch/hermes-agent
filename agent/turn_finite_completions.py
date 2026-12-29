"""A finite turn (``chat -q``, ``-z``) delivers its own background completions before it ends.

A finite admission runs one turn and the run ends with it, so a ``notify_on_complete`` process
the model left running had no later turn to report into: the model was told it would be
notified, ended its turn, and the result was lost. When such a turn reaches a final answer while
processes it spawned with ``notify_on_complete`` still owe a completion, this gate blocks until
they publish it (bounded by ``terminal.oneshot_completion_wait_seconds`` and the run budget) and
returns the completion text, which the stop gates append as the next user row so the turn goes
on with the result. Other turns are untouched: their completions start a turn of their own.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

logger = logging.getLogger("agent.conversation_loop")

# Waits per turn: a model that keeps starting jobs and ending its turn still ends the run.
_MAX_ROUNDS = 8

_STILL_RUNNING_NOTE = (
    "[IMPORTANT: this is a one-shot run: it ends when you give your final answer, and these "
    "background processes are still running after a {waited}s wait: {ids}. Their results will NOT "
    "reach you after that. Block on one with process_manage(action=\"wait\", session_id=..., "
    "timeout=...), kill the ones you no longer need, or give your final answer without them.]"
)


def _wait_seconds(agent: Any) -> float:
    """What is left of this turn's one completion allowance. The first wait fixes one deadline,
    ``terminal.oneshot_completion_wait_seconds`` from now (capped at the remaining ``--run-budget``);
    every later round waits only for the rest of it, so retries never restart the allowance."""
    from terminal_backends.process_registry import ProcessRegistry

    deadline = getattr(agent, "_finite_completion_deadline", None)
    if deadline is None:
        seconds = ProcessRegistry._oneshot_completion_wait_seconds()
        budget, started = getattr(agent, "run_budget_seconds", None), getattr(agent, "_run_budget_started_at", None)
        if budget and started:
            seconds = min(seconds, max(float(budget) - (time.time() - float(started)), 0.0))
        deadline = agent._finite_completion_deadline = time.monotonic() + max(seconds, 0.0)
    return max(deadline - time.monotonic(), 0.0)


def _owned_completion_texts(registry, owner: str) -> list[str]:
    """Take this owner's queued completion events off the queue (others go back) and render them."""
    from agent.completion_notices.awaiting import drained_for
    from agent.completion_notices.rendering import format_process_notification
    from terminal_backends.process_owner import conversation_home, same_profile

    home = conversation_home()

    def owns(evt) -> bool:
        return (isinstance(evt, dict) and evt.get("type", "completion") == "completion"
                and str(evt.get("owner_task_id") or "") == owner
                and same_profile(str(evt.get("owner_home") or ""), home))

    texts = []
    with drained_for(registry, owns) as mine:
        for evt in mine:
            sid = str(evt.get("session_id") or "")
            # The model already read this exit through wait/log/poll: a second copy is noise.
            if sid and registry._drain_should_skip(evt):
                continue
            registry.mark_completion_consumed(sid, evt.get("started_at"))
            if text := format_process_notification(evt):
                texts.append(text)
    return texts


def _hold_owned_processes(registry, owner: str) -> None:
    """Reserve every notifying process this gate is about to wait on for the rest of the turn, so a
    gateway watcher never takes a completion the gate counted (one an earlier turn armed included)."""
    from gateway.session_finite import hold_for_finite_turn
    from terminal_backends.process_owner import started_in_this_profile

    with registry._lock:
        owned = [s for s in registry._running.values()
                 if s.owner_task_id == owner and s.notify_on_complete and started_in_this_profile(s)]
    for session in owned:
        hold_for_finite_turn(session)


def _can_continue_turn(agent: Any) -> bool:
    """Whether the agent loop will actually make another model call if this gate resumes it."""
    from agent.conversation_loop import _review_input_budget_exhausted
    from agent.iteration_budget import allows_another_model_call

    return (
        allows_another_model_call(agent, getattr(agent, "_api_call_count", 0))
        and not getattr(agent, "_interrupt_requested", False)
        and not _review_input_budget_exhausted(agent)
    )


def finite_completion_note(agent: Any, owner: Optional[str]) -> Optional[str]:
    """The completion text to resume a finite turn with, or None to let it end."""
    from tools.process_registry_wait_policy import finite_turn_delivers_completions

    rounds = getattr(agent, "_finite_completion_rounds", 0)
    if not owner or rounds >= _MAX_ROUNDS or not finite_turn_delivers_completions():
        return None
    if not _can_continue_turn(agent):
        # No model call would read it: leave it for the gateway watcher, which writes it into
        # the session once this turn ends, instead of consuming it here.
        return None
    from agent.completion_notices.awaiting import awaits_notification
    from agent.tool_executor import _run_with_activity_heartbeat
    from terminal_backends.process_owner import conversation_home
    from terminal_backends.process_registry import process_registry

    _hold_owned_processes(process_registry, owner)
    if not awaits_notification(process_registry, [owner], conversation_home()):
        return None
    agent._finite_completion_rounds = rounds + 1
    # Deliver already-queued completions immediately instead of blocking behind a slow running sibling.
    texts = _owned_completion_texts(process_registry, owner)
    if texts:
        logger.info("finite turn resumed with %d already-queued background completion(s) (round %d)", len(texts), rounds + 1)
        return "\n\n".join(texts)
    seconds = _wait_seconds(agent)
    agent._emit_diagnostic_status("⏳ Waiting for background process completion before ending this one-shot run")
    # Under the tool heartbeat: a silent build outlasting agent.turn_liveness.timeout_s is still progress.
    # return_when="first" wakes on ANY owned job exiting so one slow sibling never starves a fast one.
    waited = _run_with_activity_heartbeat(
        agent, "background completion",
        lambda: process_registry.wait_for_pending_completions(owner, timeout=seconds, return_when="first"))
    if not _can_continue_turn(agent):
        # Interrupted (or budget crossed) during the wait: leave queued exits unconsumed for the watcher.
        return None
    texts = _owned_completion_texts(process_registry, owner)
    if texts:
        logger.info("finite turn resumed with %d background completion(s) (round %d)", len(texts), rounds + 1)
        return "\n\n".join(texts)
    if waited.get("timed_out") and not getattr(agent, "_finite_completion_timed_out", False):
        # Said once: a second timeout ends the turn rather than looping on a process that never exits.
        agent._finite_completion_timed_out = True
        return _STILL_RUNNING_NOTE.format(waited=round(seconds), ids=", ".join(waited["timed_out"]))
    return None
