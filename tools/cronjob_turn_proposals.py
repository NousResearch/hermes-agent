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

The card is a suggestion, so it never holds the turn that made it. Where the chat's owner can show a
card after the turn (a messaging chat: the turn's notifier publishes ``background_notify``), the turn
returns at once and the card is shown under the delivered reply (``after_reply``), answerable across
later turns until it is answered or times out; one waits behind another, so a typed ``/approve 1,3``
always names one card. Elsewhere (a local viewer's prompts ride the turn's own stream and cannot
outlive it) the card stays at the turn's end, after the reply is on screen, and any new input from the
person withdraws it (``approval.schedule_card.dismiss_optional_cards``): nothing saved, nothing typed lost.
Input that came first does too: a queued message as the card opens
(``gateway/session_busy_controls.py::dismiss_if_input_waits``), a steer the turn never read before it does.
Once a card at the turn's end is settled, its chat shows one line saying what was saved, left out or could
not be saved (``_tell_user``): the model only hears it at the next message. A messaging chat already got a
reply naming what was allowed, so it gets that line only when an allowed job was not simply saved.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

logger = logging.getLogger(__name__)


@dataclass
class _Proposal:
    args: dict[str, Any]
    job: dict[str, Any]
    unregistered: bool = False  # saved, but its external scheduler refused it: it may not run yet
    outcome: str = ""  # what became of the card that offered it: "answered", or ``ScheduleDeclined.outcome``
    answered: bool = False  # its save asked on the job's own card, and that card's outcome was already shown


@dataclass
class TurnProposals:
    """The turn's deferred proposals, in the order the model made them; ``result`` is the turn's envelope."""
    proposals: list[_Proposal] = field(default_factory=list)
    result: Any = None
    memory_withheld: bool = False  # the turn runs without the owner's saved memory (``privacy.private_memory``)


_turn: contextvars.ContextVar[Optional[TurnProposals]] = contextvars.ContextVar("cron_turn_proposals", default=None)
# While ``finish`` saves a kept job: the record the card showed, whose run time the save keeps.
_replaying: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar("cron_turn_replaying", default=None)


@contextlib.contextmanager
def turn_job_proposals(agent: Any) -> Iterator[TurnProposals]:
    """Collect this turn's proposed jobs (a nested turn, a subagent's, collects its own); on the way out,
    while the turn's approval context is still bound, show their one card (``finish``). A turn that
    raised or ended interrupted or failed shows none."""
    turn = TurnProposals(memory_withheld=memory_withheld() or getattr(agent, "withhold_saved_memory", False) is True)
    if getattr(agent, "_job_card_settling", False) is True:
        agent._job_card_settling = False  # a cached agent's new loop reads steers again
    token = _turn.set(turn)
    try:
        yield turn
    finally:
        result = turn.result if isinstance(turn.result, dict) else {}
        if not turn.proposals:
            _offer_repeat(agent, result)
            for offered in turn.proposals:
                offered.job[SURFACE] = str(getattr(agent, "platform", "") or "")
        _turn.reset(token)
        try:
            finish(turn, str(getattr(agent, "session_id", "") or ""),
                   interrupted=not result or bool(result.get("interrupted") or result.get("failed"))
                   or getattr(agent, "_interrupt_requested", False) is True, agent=agent)
        except Exception:  # the turn's reply must still return; the proposals are lost, and logged
            logger.exception("cronjob turn-end card failed: %s", _names(turn.proposals))


def _offer_repeat(agent: Any, result: dict[str, Any]) -> None:
    """A finished task worth repeating adds one offered job to this turn's card (``cron/routine_offer.py``)."""
    from cron.routine_offer import offer  # health: allow PLC0415 -- cron.jobs loads at first use

    asked = False

    def show_reply() -> None:
        nonlocal asked
        asked = True
        agent._job_card_settling = True  # as in ``finish``: nothing reads a steer from here on
        _show_reply_first(agent, result)
    try:
        offer(agent, result, show_reply)
    except Exception:  # health: allow BLE001 -- an offer is optional; the turn's reply must still return
        logger.warning("routine offer failed", exc_info=True)
    if asked and getattr(agent, "_interrupt_requested", False) is True and not agent._interrupt_message:
        agent.clear_interrupt()  # that Stop ended the offer: left set, it would cancel the next message


def memory_withheld() -> bool:
    """Whether the running turn, or one it runs inside, is withheld the owner's saved memory. A job it makes
    or changes must run without it too (``cron.job_args.withholds_saved_memory``)."""
    turn = _turn.get()
    return turn is not None and turn.memory_withheld


def replaying() -> Optional[dict]:
    """While ``finish`` saves a job the user kept (their consent was the card): the record the card showed."""
    return _replaying.get()


def keep_shown_run(job: dict[str, Any], shown: dict[str, Any]) -> None:
    """Give the replayed *job* the run time, toolsets, model, folder and delivery its card showed. A relative
    schedule ("in 3h") parsed again at save would move by the whole wait, a rebuilt job can lose the read-only
    pin the card listed, ``pinned`` and a symlinked ``workdir`` resolve to whatever the main model and the link
    are by then, and the replay runs without the tool call's dispatch context, so where results go ("this
    chat") is taken from the record the card listed, the one the user kept. The caller re-checks the
    result's reach (``outward_reasons``) and folder (``changed_since_card``) after this."""
    for key in ("schedule", "schedule_display", "next_run_at", "enabled_toolsets", "model", "provider", "workdir",
                "origin", "deliver", "failure_deliver", "withhold_saved_memory"):
        if key in shown:
            job[key] = shown[key]


def defer(args: dict[str, Any], job: dict[str, Any]) -> bool:
    """Keep a proposed job for the turn-end card; False outside a turn (the caller asks now)."""
    turn = _turn.get()
    if turn is None:
        return False
    from cron.routine_offer import offering  # health: allow PLC0415 -- cron.jobs loads at first use
    from tools.cronjob_consent import outward_reasons, turn_user_request  # health: allow PLC0415 -- consent imports this module
    # Read now: the card can be shown turns later, when the agent holds a newer message.
    shown = {**job, REQUEST: turn_user_request()}
    if key := offering():
        shown.update({OFFER: key, REACH: outward_reasons(job)})
    turn.proposals.append(_Proposal(dict(args), shown))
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
    proposal.unregistered = not result.get("success") and bool(result.get("job_saved"))
    # A second card that never arrived did not tell the chat what happened.
    proposal.answered = bool(result.get("user_summary")) and not result.get("notify_failed")
    return result.get("job_id") if result.get("success") or result.get("job_saved") else None


_GRANTED = "granted"
# Keys on a proposal's shown record (never saved: keep_shown_run copies named keys only).
SCRIPTS_SEEN = "_scripts_seen"
REQUEST = "_request"  # what the person had typed when the job was proposed
OFFER = "_offer"  # the dedup key of a job offered after a finished task (cron/routine_offer.py)
SURFACE = "_surface"  # where that offer was made, for its count in the shared metrics
REACH = "_reach"  # what that job can do beyond messaging the user, as its card says it


def _ask(proposals: list[_Proposal]) -> tuple[set[int], str]:
    """Show the turn's card: ``(kept 1-based indices, outcome note)``."""
    from tools import cronjob_consent as consent  # health: allow PLC0415 -- consent imports this module
    jobs = [p.job for p in proposals]
    request = jobs[0].get(REQUEST)  # one turn's proposals share its message
    for job in jobs:  # the code each row shows, by content, for the save to check against
        job[SCRIPTS_SEEN] = consent.scripts_seen(job)
    if len(jobs) == 1:
        why = consent.why_offered(jobs[0][REACH]) if jobs[0].get(OFFER) else consent._why(request)
        description = f"Schedule {consent._summary(jobs[0])}\n{why}"
    else:
        description = "\n".join([f"Schedule these {len(jobs)} jobs:",
                                 *(f"{i}. {consent._summary(j)}" for i, j in enumerate(jobs, 1)),
                                 consent._why(request)])
    description += consent._answer_by(*(j.get("next_run_at") for j in jobs),
                                      names=[j["name"] for j in jobs] if len(jobs) > 1 else None)
    offer = bool(jobs[0].get(OFFER))
    try:
        # An offer that can act beyond this chat is asked once, like any such job; new input still dismisses it.
        result = consent.ask_card(action="create", name=jobs[0]["name"], description=description,
                                  once_only=offer and bool(jobs[0].get(REACH)),
                                  display_target=f"<cronjob_manage> (schedule \"{jobs[0]['name']}\")",
                                  jobs=[{"index": i, "name": j["name"], "summary": consent._summary(j)}
                                        for i, j in enumerate(jobs, 1)] if len(jobs) > 1 else None)
    except consent.ScheduleDeclined as declined:
        proposals[0].outcome = declined.outcome
        return set(), str(json.loads(declined.args[0]).get("error") or "not approved")
    if result is None:  # no card could be shown by the turn's end
        # "Always allow new jobs" covers what the model proposes, never an offer nobody saw.
        if not offer and consent.gate.is_approved(consent.gate.get_current_session_key(), consent.CREATE_KEY):
            return set(range(1, len(jobs) + 1)), _GRANTED
        return set(), ("nobody could answer a card when the turn ended (the chat closed or went unattended); "
                       "do not retry it")
    proposals[0].outcome = "answered"
    include = result.get("include")
    return (set(include) if include is not None else set(range(1, len(jobs) + 1))), ""


def finish(turn: TurnProposals, session_id: str, interrupted: bool, agent: Any = None) -> None:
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
    if _defer_past_turn(proposals, session_id):
        return
    if agent is not None:
        # The loop is over and its result built: until the turn returns, nothing reads a steer or redirect
        # (gateway/session_authority.py::steer_agent hands the text back). Set before the buffer is read.
        agent._job_card_settling = True
    if _unread_steer(agent, turn.result):
        logger.info("cronjob proposals dropped, the user already wrote again: %s", _names(proposals))
        add_session_note(session_id, f"[Schedule] The user sent a new message before the card for the jobs you "
                                     f"proposed was shown, so nothing was saved: {_names(proposals)}. Do not retry "
                                     f"it; offer it again only if they ask.")
        return
    _show_reply_first(agent, turn.result)
    _settle(proposals, session_id, agent)


def _unread_steer(agent: Any, result: Any) -> bool:
    """A steer that landed too late for this turn waits to run next (handed back in the result, or still
    buffered for the queue it came from), and a card would hold it. False when no card would be shown."""
    from tools import cronjob_consent as consent  # health: allow PLC0415 -- consent imports this module
    leftover = (result.get("pending_steer") if isinstance(result, dict) else None) or getattr(agent, "_pending_steer", None)
    return isinstance(leftover, str) and bool(leftover.strip()) and not consent._skip_reason(consent.CREATE_KEY)


def _record_offer(offered: _Proposal, accepted: bool) -> None:
    """Count an offer's card and keep the person's answer, after that answer was carried out. A card nobody
    answered in time counts as shown only and its task can be offered again; one never shown counts nothing."""
    from cron.routine_offer import remember  # health: allow PLC0415 -- cron.jobs loads at first use
    from hermes_cli.observability.shared_metrics_events import record_routine_offer  # health: allow PLC0415 -- read only once a card is shown
    if offered.outcome not in ("answered", "denied", "dismissed", "timeout"):
        return
    surface = offered.job.get(SURFACE, "")
    record_routine_offer(event="shown", surface=surface)
    if not accepted and offered.outcome not in ("denied", "dismissed"):
        return  # timed out, or allowed too late to save
    record_routine_offer(event="accepted" if accepted else "declined", surface=surface)
    try:
        remember(offered.job[OFFER], offered.job, accepted=accepted)
    except Exception:  # health: allow BLE001 -- the job is settled; only a repeat offer is at stake
        logger.warning("could not keep the answer to a routine offer", exc_info=True)


def _settle(proposals: list[_Proposal], session_id: str, agent: Any = None) -> None:
    """Show the card, save the kept jobs, queue the one note that tells the model how it was answered, and
    show the chat of *agent*'s turn the same outcome."""
    from cron.session_notes import add_session_note  # health: allow PLC0415 -- cron.jobs loads at first use
    kept, refusal = _ask(proposals)
    saved, left, failed = [], [], []  # by position: two identical proposals are still two jobs
    for i, p in enumerate(proposals, 1):
        (left if i not in kept else saved if _save(p) else failed).append(p)
    if proposals[0].job.get(OFFER):  # an offer is alone on its card
        _record_offer(proposals[0], accepted=bool(saved))
    parts = [f"saved {_names(saved)}" if saved else "", f"left out {_names(left)}" if left else "",
             f"not saved, its first run passed or create refused it: {_names(failed)}" if failed else ""]
    note = "; ".join(part for part in parts if part)
    if refusal == _GRANTED:  # no card: the user's "Always allow new jobs" covered them
        add_session_note(session_id, f"[Schedule] The user's standing \"always allow new jobs\" covered the jobs you "
                                     f"proposed, with no card: {note}. Tell them in one line what was saved.")
    elif refusal and not saved:
        add_session_note(session_id, f"[Schedule] Nothing you proposed was saved ({_names(proposals)}): {refusal.rstrip('.')}.")
    else:
        add_session_note(session_id, f"[Schedule] The user answered the card for the jobs you proposed: {note}.")
    _tell_user(agent, [("jobs_saved", [p for p in saved if not p.unregistered]),
                       ("jobs_unregistered", [p for p in saved if p.unregistered]),
                       ("jobs_left_out" if saved or failed else "jobs_none_saved", left),
                       ("jobs_not_saved", failed)])


# The ``status.update`` kind Desktop keeps as a transcript line (gateway-event/status.ts).
OUTCOME_STATUS_KIND = "schedule_outcome"


def _tell_user(agent: Any, outcomes: list[tuple[str, list[_Proposal]]]) -> None:
    """One display-only line in the turn's own chat saying what became of each job, from what the saves
    returned; no other chat sees it and the model's history is untouched. A local viewer reads it on the
    turn's status line. A messaging chat's typed answer or button already replied, so its line goes out,
    through the transport its card used, only when a job it allowed was not simply saved."""
    from agent.i18n import t  # health: allow PLC0415 -- loaded only when a card settled
    from approval import gate, notify_lease  # health: allow PLC0415 -- the gate loads on first use
    route = gate.get_current_session_key(default="")
    lease = notify_lease.current(route)
    # A lease revoked meanwhile (/new) has no transport: the chat belongs to a newer conversation.
    chat = lease.callback if lease is not None else getattr(gate._gateway_notify_cbs.get(route), "background_notify", None)
    if chat is None and agent is None:
        return
    if chat is not None:  # a job answered on its own card was already told so there
        outcomes = [(key, [p for p in jobs if not p.answered or p.unregistered]) for key, jobs in outcomes]
        if not any(jobs for key, jobs in outcomes if key in ("jobs_unregistered", "jobs_not_saved")):
            return
    line = " · ".join(t(f"display.notice.{key}", names=" ".join(_names(jobs).split())) for key, jobs in outcomes if jobs)
    try:
        if chat is None:
            agent._emit_status_kind(OUTCOME_STATUS_KIND, line, origin="cronjob_turn_proposals")
        else:
            chat.tell(line)
    except Exception:  # the jobs are settled either way
        logger.debug("could not show the schedule outcome", exc_info=True)


def _show_reply_first(agent: Any, result: Any) -> None:
    """Before a turn-end card on a surface that cannot show it later: put the turn's reply on screen first.
    A streamed reply already is; one that was not streamed goes out through the same stream now, so the
    viewer reads the answer before the card (the turn's completion then carries the same text)."""
    final = result.get("final_response") if isinstance(result, dict) else None
    if (agent is None or not isinstance(final, str) or not final.strip() or result.get("response_previewed")
            or getattr(agent, "_hold_stream", False) or getattr(agent, "_hold_silence_reply", False) is True):
        return
    try:
        if not agent._has_stream_consumers() or agent._interim_content_was_streamed(final):
            return
        agent._fire_stream_delta(final)
    except Exception:  # the card still follows; the reply arrives with the turn's completion
        logger.debug("could not show the reply before the turn-end card", exc_info=True)


# ---- a card the chat's owner shows after the turn ---------------------------------------------------

# The reply's delivery normally shows the card; this only covers a reply whose delivery hook never fires.
_SHOW_AFTER_S = 30.0
_line_lock = threading.Lock()
_waiting: dict[str, list[_Suggestion]] = {}  # chat (approval session key) -> its suggestions, in order


@dataclass(eq=False)
class _Suggestion:
    route: str
    session_id: str
    proposals: list[_Proposal]
    context: contextvars.Context  # the turn's, so the card and the replayed creates read its chat and request
    lease: Any  # approval.notify_lease.NotifyLease: the chat's transport after the turn
    ready: bool = False
    running: bool = False
    timer: Optional[threading.Timer] = None

    def show(self) -> None:
        """The reply is out (or the fallback fired): show this card once it is first in its chat's line."""
        with _line_lock:
            self.ready = True
            timer, self.timer = self.timer, None
        if timer is not None:
            timer.cancel()
        _next(self.route)


def _defer_past_turn(proposals: list[_Proposal], session_id: str) -> bool:
    """Hand the card to the chat's owner when it can show one after the turn; False to ask now."""
    from approval import gate, notify_lease  # health: allow PLC0415 -- the gate loads on first use
    from tools import cronjob_consent as consent  # health: allow PLC0415 -- consent imports this module
    if consent._skip_reason(consent.CREATE_KEY):  # granted, or nobody can answer: nothing to wait for
        return False
    route = gate.get_current_session_key(default="")
    if not route:
        return False
    lease = notify_lease.acquire(route)
    if lease.callback is None:  # no transport outlives this turn (a local viewer, CLI, ACP)
        lease.release()
        return False
    suggestion = _Suggestion(route, session_id, proposals, contextvars.copy_context(), lease)
    with _line_lock:
        _waiting.setdefault(route, []).append(suggestion)
    after_reply = getattr(gate._gateway_notify_cbs.get(route), "after_reply", None)
    try:
        hooked = bool(callable(after_reply) and after_reply(suggestion.show))
    except Exception:
        logger.debug("could not hook the suggestion card to the reply's delivery", exc_info=True)
        hooked = False
    if not hooked:
        suggestion.show()
        return True
    suggestion.timer = threading.Timer(_SHOW_AFTER_S, suggestion.show)
    suggestion.timer.daemon = True
    suggestion.timer.start()
    return True


def _next(route: str) -> None:
    with _line_lock:
        line = _waiting.get(route) or []
        head = line[0] if line else None
        if head is None or not head.ready or head.running:
            return
        head.running = True
    # health: allow HX012 -- _run enters the suggestion's own captured context (the proposing turn's), not ours
    threading.Thread(target=_run, args=(head,), daemon=True, name="cronjob-suggestion").start()


def _run(suggestion: _Suggestion) -> None:
    from approval import notify_lease  # health: allow PLC0415 -- the gate loads on first use
    from cron.session_notes import add_session_note  # health: allow PLC0415 -- cron.jobs loads at first use
    try:
        if not suggestion.lease.active:  # the chat was reset or closed before the card could be shown
            suggestion.context.run(add_session_note, suggestion.session_id, (
                f"[Schedule] The chat was reset before the card for the jobs you proposed could be shown; nothing "
                f"was saved: {_names(suggestion.proposals)}."))
            return
        suggestion.context.run(notify_lease.run, suggestion.lease,
                               lambda: _settle(suggestion.proposals, suggestion.session_id))
    except Exception:
        logger.exception("cronjob suggestion card failed: %s", _names(suggestion.proposals))
    finally:
        suggestion.lease.release()
        with _line_lock:
            line = _waiting.get(suggestion.route, [])
            if suggestion in line:
                line.remove(suggestion)
            if not line:
                _waiting.pop(suggestion.route, None)
        _next(suggestion.route)
