"""An interrupted CLI turn whose worker outlived ``chat()``'s post-interrupt wait.

Context compression ignores ordinary interrupts, so a message typed during a long summary call can
leave the worker running after the monitor stops watching it. Starting the re-queued message right
away put a second ``run_conversation`` on the same agent: its session turn lease wait aborted on the
old turn's interrupt flag and ``agent/turn_facade_lease.py::_lease_not_acquired_result`` cleared it,
so the old turn ran its whole task and the new message was reported as not processed. ``chat()``
records such a turn here and waits for it before the next turn starts.
"""

from __future__ import annotations

import dataclasses
import threading
import time
from typing import Any, Optional


@dataclasses.dataclass(frozen=True)
class AbandonedTurn:
    turn: Any
    thread: threading.Thread
    owner: Any  # the AIAgent that ran the turn
    # CLI session id once the turn settled (a compression rotation is adopted there); a different
    # id later is an explicit /new or /resume, which owns the transcript from then on.
    session_id: Optional[str] = None


def adopt_turn_state(cli, turn, agent) -> None:
    """Take a finished turn's transcript and the live session id of the agent that ran it."""
    if turn.result:
        cli.conversation_history = turn.result.get("messages", cli.conversation_history)
    # Mid-turn auto-compression continues in a child session: sync so /status, /resume,
    # titling and the exit summary target the live child, not the ended parent.
    if (agent and getattr(agent, "session_id", None)
            and agent.session_id != cli.session_id):
        from approval.yolo import transfer_session_yolo
        transfer_session_yolo(cli.session_id, agent.session_id)
        cli.session_id = agent.session_id
        cli._write_terminal_breadcrumb()
        cli._pending_title = None


def stamp_settled_session(cli, turn) -> None:
    """Record the CLI session id right after ``turn`` settled (it may have adopted a rotated child)."""
    record = getattr(cli, "_abandoned_turn", None)
    if record is not None and record.turn is turn:
        cli._abandoned_turn = dataclasses.replace(record, session_id=cli.session_id)


def wait_for_abandoned_turn(cli) -> bool:
    """Let the recorded interrupted turn stop before a new one starts.

    Waiting keeps the old turn's interrupt flag set, so it stops at its next interrupt check and the
    next turn starts from its final transcript. A retired owner (``/model``, ``/moa`` rebuilt the
    agent) is waited for too: the replacement runs on the same session, whose turn lease the old
    worker still holds, and waiting here is what hands it the final transcript.

    Returns False while the turn still runs on the current agent at the lease bound: the caller
    must not start another turn on it (the lease serializes database ownership, not two turns on
    one ``AIAgent``). The record and the interrupt flag stay, so a later call waits again.
    """
    from agent import turn_facade_lease  # late: keeps CLI import time free of the agent turn stack
    from cli import _DIM, _RST, _cprint, logger

    record = cli._abandoned_turn
    if record.thread.is_alive():
        logger.info("Waiting for interrupted agent thread %s to stop before the next turn", record.thread.ident)
        # Ctrl+C hard-stops the current agent's turn, which also cancels a shielded compression; it
        # only reaches the old turn while that agent is still the CLI's.
        hint = " (Ctrl+C stops it now)" if cli.agent is record.owner else ""
        _cprint(f"  {_DIM}⏳ Waiting for the interrupted turn to stop before sending your message{hint}...{_RST}")
        deadline = time.monotonic() + turn_facade_lease.LEASE_WAIT_SECONDS
        while record.thread.is_alive() and not cli._should_exit and time.monotonic() < deadline:
            record.thread.join(timeout=0.2)
        if record.thread.is_alive():
            if cli.agent is record.owner:
                logger.warning("Interrupted agent thread %s is still running; the next message waits for it",
                               record.thread.ident)
                _cprint(f"  {_DIM}The interrupted turn is still running; your message stays queued.{_RST}")
                return False
            # A different AIAgent runs the next turn; its own lease wait serializes it behind the worker.
            logger.warning("Interrupted agent thread %s is still running on a retired agent", record.thread.ident)
            cli._abandoned_turn = None
            return True
    cli._abandoned_turn = None
    # Only the agent that ran the old turn: a rebuilt agent's interrupt flag is its own.
    if record.owner is not None and getattr(record.owner, "_interrupt_requested", False):
        record.owner.clear_interrupt()
    if record.session_id == cli.session_id:
        adopt_turn_state(cli, record.turn, record.owner)
    # A /steer the stopping turn never absorbed (typed while this wait ran, or before it): its render
    # may have run before the result existed, so hand it on here as the next turn.
    deliver_leftover_steer(cli, record.turn)
    return True


def deliver_leftover_steer(cli, turn) -> None:
    """Queue a /steer the turn finished before absorbing as the next user turn, once: the render and
    the next ``chat()``'s wait both look, and an abandoned worker can finish between the two."""
    leftover_steer = turn.result.pop("pending_steer", None) if turn.result else None
    if leftover_steer:
        from agent.i18n import t
        from cli import _LeftoverSteerMessage, _cprint
        preview = leftover_steer[:60] + ("..." if len(leftover_steer) > 60 else "")
        _cprint(f"\n{t('cli.chat.delivering_leftover_steer', preview=preview)}")
        # Literal: a steer of "/x" or "!x" is text for the model, never a command or shell escape.
        cli._pending_input.put(_LeftoverSteerMessage(leftover_steer))


def take_leftover_steers(cli) -> list:
    """Remove and return the queued leftover /steer texts, oldest first (one-shot runs have no input loop)."""
    from cli import _LeftoverSteerMessage
    pending = getattr(cli, "_pending_input", None)
    if pending is None:
        return []
    taken: list = []

    def _split(items):
        taken.extend(item.text for item in items if isinstance(item, _LeftoverSteerMessage))
        return [item for item in items if not isinstance(item, _LeftoverSteerMessage)]

    cli._mutate_pending_input(_split)
    return taken


def defer_message(cli, message, images, voice_input) -> None:
    """Put a message that could not start a turn back at the head of the next-turn queue."""
    from cli import _VoiceInputMessage
    if images:
        payload = (message, list(images))
    elif voice_input and isinstance(message, str):
        payload = _VoiceInputMessage(message)
    else:
        payload = message
    cli._mutate_pending_input(lambda items: [payload, *items])
