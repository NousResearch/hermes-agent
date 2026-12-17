"""``/goal handoff``: move a chat goal's remaining work onto a goal-mode Kanban card.

The chat goal and the card keep their own state. A handoff previews the card first, creates it only
on ``--yes``, and pauses the chat goal only after the board confirmed the card, so exactly one goal
loop keeps running. The card carries an idempotency key derived from the chat goal's identity: a
retried confirmation (the reply was lost, or the pause never landed) returns the same card instead
of creating a second one. A board other than the current one needs ``--consent-board``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from hermes_cli.goals.manager import HANDOFF_PAUSE_PREFIX

_TITLE_LIMIT = 120
USAGE = "Usage: /goal handoff <assignee> [--board <slug>] [--yes] [--consent-board]"


@dataclass(frozen=True)
class HandoffRequest:
    assignee: str
    board: Optional[str] = None
    confirm: bool = False
    consent_board: bool = False


def parse_request(arg: str) -> HandoffRequest:
    """``<assignee> [--board <slug>] [--yes] [--consent-board]`` in any order; raises ``ValueError``."""
    tokens, assignee, board = arg.split(), None, None
    flags = {"--yes": False, "--consent-board": False}
    while tokens:
        token = tokens.pop(0)
        if token in flags:
            flags[token] = True
        elif token == "--board" or token.startswith("--board="):
            board = token.split("=", 1)[1] if "=" in token else (tokens.pop(0) if tokens else "")
            if not board:
                raise ValueError("--board needs a board slug")
        elif token.startswith("--") or assignee is not None:
            raise ValueError(f"unexpected {token!r}")
        else:
            assignee = token
    if not assignee:
        raise ValueError("name the agent that should take the card")
    return HandoffRequest(assignee, board, flags["--yes"], flags["--consent-board"])


def idempotency_key(session_id: str, state) -> str:
    """Stable for one chat goal (its session and creation time); a new ``/goal <text>`` gets a new key."""
    return f"goal-handoff:{session_id}:{state.created_at:.6f}"


def remaining_turns(state) -> int:
    return max(1, int(state.max_turns) - int(state.turns_used))


def card_body(session_id: str, state) -> str:
    """The criteria the card's goal judge reads: the goal, its contract, criteria and checks."""
    parts = [f"Handed off from chat goal in session {session_id} "
             f"({state.turns_used} of {state.max_turns} turns used).", f"Goal: {state.goal}"]
    if state.has_contract():
        parts.append("Completion contract:\n" + state.contract.render_block())
    if state.subgoals:
        parts.append("Additional criteria:\n" + state.render_subgoals_block())
    if state.gates:
        parts.append("Checks the chat goal required before completion (run them yourself):\n"
                     + "\n".join(f"- $ {gate.command}" for gate in state.gates))
    return "\n\n".join(parts)


def _title(goal: str) -> str:
    line = goal.strip().splitlines()[0] if goal.strip() else goal
    return line if len(line) <= _TITLE_LIMIT else line[:_TITLE_LIMIT - 1] + "…"


def _existing_card(conn, key: str):
    from hermes_cli import kanban_db
    row = conn.execute("SELECT id FROM tasks WHERE idempotency_key = ? AND status != 'archived' "
                       "ORDER BY created_at DESC LIMIT 1", (key,)).fetchone()
    return kanban_db.get_task(conn, row["id"]) if row else None


def _receipt(task, board: str, mgr, *, reused: bool) -> str:
    state = mgr.state
    head = "Already handed off" if reused else "✓ Handed off"
    return (f"{head}: card {task.id} on board '{board}' (assignee {task.assignee}, status {task.status}, "
            f"goal mode, {task.goal_max_turns} turns).\n"
            f"⏸ This chat's goal is paused so only the card's loop runs: {state.goal}\n"
            f"Follow it with: hermes kanban show {task.id}"
            + ("" if board == "default" else f" --board {board}"))


def handoff(mgr, arg: str) -> tuple[str, bool, bool]:
    """Run ``/goal handoff``; returns ``(output, paused, error)``. Raises ``ValueError`` on bad input."""
    from hermes_cli import kanban_db
    from hermes_cli.kanban_db_boards import CreationRefusedError
    from hermes_cli.kanban_db_connect import connect_closing

    request = parse_request(arg)
    state = mgr.state
    if state is None or not mgr.has_goal():
        return "No goal to hand off. Set one with /goal <text>.", False, True
    current = kanban_db.get_current_board()
    board = (kanban_db._normalize_board_slug(request.board) if request.board else None) or current
    if (state.paused_reason or "").startswith(HANDOFF_PAUSE_PREFIX):
        # Already handed off: look the card up where it went, whatever board this retry names.
        board = state.paused_reason.rsplit(" on board ", 1)[-1]
    if not kanban_db.board_exists(board):
        return f"/goal handoff: board '{board}' does not exist (hermes kanban boards list).", False, True
    key = idempotency_key(mgr.session_id, state)
    title, body, turns = _title(state.goal), card_body(mgr.session_id, state), remaining_turns(state)
    with connect_closing(board=board) as conn:
        existing = _existing_card(conn, key)
        if existing is not None:
            # A retry after a lost reply or an unsaved pause: finish the suspension, create nothing.
            mgr.pause(reason=f"{HANDOFF_PAUSE_PREFIX}{existing.id} on board {board}")
            return _receipt(existing, board, mgr, reused=True), True, False
        foreign = board != current
        if not request.confirm or (foreign and not request.consent_board):
            return _preview(request, board, current, title, body, turns, foreign), False, False
        try:
            task_id = kanban_db.create_task(
                conn, title=title, body=body, assignee=request.assignee, created_by="goal-handoff",
                goal_mode=True, goal_max_turns=turns, idempotency_key=key, board=board)
        except CreationRefusedError as exc:
            return f"/goal handoff refused: {exc}\nYour chat goal is unchanged and still {state.status}.", False, True
        task = kanban_db.get_task(conn, task_id)
    mgr.pause(reason=f"{HANDOFF_PAUSE_PREFIX}{task_id} on board {board}")
    return _receipt(task, board, mgr, reused=False), True, False


def _preview(request, board, current, title, body, turns, foreign) -> str:
    confirm = f"/goal handoff {request.assignee}" + (f" --board {board}" if request.board else "") + " --yes"
    lines = [f"Hand off this goal to a goal-mode card on board '{board}' (nothing created yet):",
             f"  title:    {title}", f"  assignee: {request.assignee}", f"  budget:   {turns} turns (what is left of this goal's round)",
             "  body:", *("    " + line for line in body.splitlines())]
    if foreign:
        lines.append(f"Board '{board}' is not your current board ('{current}'); "
                     "creating a card there needs your consent.")
        confirm += " --consent-board"
    lines.append(f"Create it and pause this chat's goal with: {confirm}")
    return "\n".join(lines)
