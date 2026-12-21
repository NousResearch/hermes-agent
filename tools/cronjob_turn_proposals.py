"""One schedule card per turn for the jobs the model proposed.

A model may propose its jobs one per tool round (Sonnet does, on a trip plus a deadline), and a card
per round means several cards for one message. So inside a turn (``turn_job_proposals``, bound by
``agent/conversation_loop.py::run_conversation``) a proposed create that a card could be shown for is
not asked: ``defer`` keeps the job as it would be saved, and its tool result says it is proposed, not
scheduled. When the turn ends, ``finish`` shows ONE card listing every one of them, saves the ticked
jobs by replaying their creates (every create rule runs again, and a job whose first run passed while
the card waited is not saved), and queues one note for the model's next turn
(``cron/session_notes.py``). An interrupted turn shows no card: its proposals are dropped, and the note
says so. Jobs the user asked for (the review) and jobs that act outward (their own card) keep their
timing in ``tools/cronjob_consent.py``.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

logger = logging.getLogger(__name__)


@dataclass
class _Proposal:
    args: dict[str, Any]
    job: dict[str, Any]


@dataclass
class TurnProposals:
    """The turn's deferred proposals, in the order the model made them; ``result`` is the turn's envelope."""
    proposals: list[_Proposal] = field(default_factory=list)
    result: Any = None


_turn: contextvars.ContextVar[Optional[TurnProposals]] = contextvars.ContextVar("cron_turn_proposals", default=None)
# While ``finish`` saves a kept job: the record the card showed, whose run time the save keeps.
_replaying: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar("cron_turn_replaying", default=None)


@contextlib.contextmanager
def turn_job_proposals(agent: Any) -> Iterator[TurnProposals]:
    """Collect this turn's proposed jobs (a nested turn, a subagent's, collects its own); on the way out,
    while the turn's approval context is still bound, show their one card (``finish``). A turn that
    raised or ended interrupted or failed shows none."""
    turn = TurnProposals()
    token = _turn.set(turn)
    try:
        yield turn
    finally:
        _turn.reset(token)
        result = turn.result if isinstance(turn.result, dict) else {}
        try:
            finish(turn, str(getattr(agent, "session_id", "") or ""),
                   interrupted=not result or bool(result.get("interrupted") or result.get("failed")))
        except Exception:  # the turn's reply must still return; the proposals are lost, and logged
            logger.exception("cronjob turn-end card failed: %s", _names(turn.proposals))


def replaying() -> Optional[dict]:
    """While ``finish`` saves a job the user kept (their consent was the card): the record the card showed."""
    return _replaying.get()


def keep_shown_run(job: dict[str, Any], shown: dict[str, Any]) -> None:
    """Give the replayed *job* the run time, toolsets and delivery its card showed. A relative schedule
    ("in 3h") parsed again at save would move by the whole wait, a rebuilt job can lose the read-only pin the
    card listed, and the replay runs without the tool call's dispatch context, so where results go ("this
    chat") is taken from the record the card listed, the one the user kept. The caller re-checks the
    result's reach (``outward_reasons``) after this."""
    for key in ("schedule", "schedule_display", "next_run_at", "enabled_toolsets", "origin", "deliver",
                "failure_deliver"):
        if key in shown:
            job[key] = shown[key]


def defer(args: dict[str, Any], job: dict[str, Any]) -> bool:
    """Keep a proposed job for the turn-end card; False outside a turn (the caller asks now)."""
    turn = _turn.get()
    if turn is None:
        return False
    turn.proposals.append(_Proposal(dict(args), dict(job)))
    return True


def proposed_result(job: dict[str, Any]) -> str:
    """The tool result of a deferred create: proposed, not scheduled."""
    from tools.cronjob_tools import _dumps  # health: allow PLC0415 -- cronjob_tools imports this module
    return _dumps({
        "success": True, "proposed": True, "name": job["name"],
        "message": (f"Proposed \"{job['name']}\"; not saved yet. When you finish, the user is shown one card with "
                    "every job you proposed this turn and keeps the ones they want. Tell them what you suggested, "
                    "not that it is scheduled."),
    })


def _names(proposals: list[_Proposal]) -> str:
    return ", ".join(f"\"{p.job['name']}\"" for p in proposals)


def _save(proposal: _Proposal) -> Optional[str]:
    """Replay one kept create; the saved job's id, or None when create now refuses it."""
    from tools.cronjob_consent import _passed_while_waiting  # health: allow PLC0415 -- consent imports this module
    from tools.cronjob_tools import _cronjob_handler  # health: allow PLC0415 -- cronjob_tools imports this module
    if _passed_while_waiting(proposal.job.get("next_run_at")):
        return None
    token = _replaying.set(proposal.job)
    try:
        result = json.loads(_cronjob_handler(proposal.args))
    finally:
        _replaying.reset(token)
    # Saved but its external scheduler refused it (``job_saved``): the job exists, so it is not "unsaved".
    return result.get("job_id") if result.get("success") or result.get("job_saved") else None


_GRANTED = "granted"
# Key on a proposal's shown record (never saved: keep_shown_run copies named keys only).
SCRIPTS_SEEN = "_scripts_seen"


def _ask(proposals: list[_Proposal]) -> tuple[set[int], str]:
    """Show the turn's card: ``(kept 1-based indices, outcome note)``."""
    from tools import cronjob_consent as consent  # health: allow PLC0415 -- consent imports this module
    request = consent.turn_user_request()
    jobs = [p.job for p in proposals]
    for job in jobs:  # the code each row shows, by content, for the save to check against
        job[SCRIPTS_SEEN] = consent.scripts_seen(job)
    if len(jobs) == 1:
        description = f"Schedule {consent._summary(jobs[0])}\n{consent._why(request)}"
    else:
        description = "\n".join([f"Schedule these {len(jobs)} jobs:",
                                 *(f"{i}. {consent._summary(j)}" for i, j in enumerate(jobs, 1)),
                                 consent._why(request)])
    description += consent._answer_by(*(j.get("next_run_at") for j in jobs),
                                      names=[j["name"] for j in jobs] if len(jobs) > 1 else None)
    try:
        result = consent.ask_card(action="create", name=jobs[0]["name"], description=description,
                                  display_target=f"<cronjob_manage> (schedule \"{jobs[0]['name']}\")",
                                  jobs=[{"index": i, "name": j["name"], "summary": consent._summary(j)}
                                        for i, j in enumerate(jobs, 1)] if len(jobs) > 1 else None)
    except consent.ScheduleDeclined as declined:
        return set(), str(json.loads(declined.args[0]).get("error") or "not approved")
    if result is None:  # no card could be shown by the turn's end
        if consent.gate.is_approved(consent.gate.get_current_session_key(), consent.CREATE_KEY):
            return set(range(1, len(jobs) + 1)), _GRANTED
        return set(), ("nobody could answer a card when the turn ended (the chat closed or went unattended); "
                       "do not retry it")
    include = result.get("include")
    return (set(include) if include is not None else set(range(1, len(jobs) + 1))), ""


def finish(turn: TurnProposals, session_id: str, interrupted: bool) -> None:
    """End of turn: one card for every deferred proposal, then one note for the next turn."""
    from cron.session_notes import add_session_note  # health: allow PLC0415 -- cron.jobs loads at first use
    proposals, turn.proposals = turn.proposals, []
    if not proposals:
        return
    if interrupted:
        logger.info("cronjob proposals dropped, turn interrupted: %s", _names(proposals))
        add_session_note(session_id, f"[Schedule] The turn was interrupted before its card was shown, so the jobs "
                                     f"you proposed were dropped and nothing was saved: {_names(proposals)}.")
        return
    kept, refusal = _ask(proposals)
    saved, left, failed = [], [], []  # by position: two identical proposals are still two jobs
    for i, p in enumerate(proposals, 1):
        (left if i not in kept else saved if _save(p) else failed).append(p)
    parts = [f"saved {_names(saved)}" if saved else "", f"left out {_names(left)}" if left else "",
             f"not saved, its first run passed or create refused it: {_names(failed)}" if failed else ""]
    note = "; ".join(part for part in parts if part)
    if refusal == _GRANTED:  # no card: the user's "Always allow new jobs" covered them
        add_session_note(session_id, f"[Schedule] The user's standing \"always allow new jobs\" covered the jobs you "
                                     f"proposed, with no card: {note}. Tell them in one line what was saved.")
    elif refusal and not saved:
        add_session_note(session_id, f"[Schedule] Nothing you proposed was saved ({_names(proposals)}): {refusal}.")
    else:
        add_session_note(session_id, f"[Schedule] The user answered the card for the jobs you proposed: {note}.")
