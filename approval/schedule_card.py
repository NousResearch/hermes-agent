"""The "Schedule this job?" card's seam on the approval gate: whether a model-made job gets a card here
(``schedule_card_skip_reason``, read by the cron tool and the proactive prompt line), showing one
(``ask_schedule_card``), and reading what a typed ``/approve`` / ``/deny`` is about to answer
(``pending_gateway_approvals``). The card itself is the gate's ``_human_decision`` with ``kind``/``jobs``.
"""

from __future__ import annotations

from approval import context as approval_context
from approval.context import _get_session_platform, _should_fall_through_to_cli_approval, get_current_session_key
from approval.gate import (_ACTION_GATE, _entry_for_request, _gateway_notify_cb, _gateway_queues, _human_decision,
                           _lock, _presence, is_approved, withdraw_gateway_approval)
from approval.gateway_wait import live_entries


def pending_gateway_approvals(session_key: str, request_ids) -> list[dict]:
    """Copies of the pending approvals among ``request_ids``, in order: what a typed ``/approve`` or
    ``/deny`` is about to answer, so its reply can say what it answered (a job card is not a command)."""
    with _lock:
        entries = [_entry_for_request(session_key, rid) for rid in request_ids or ()]
    return [dict(e.data) for e in entries if e is not None]


SCHEDULE_PATTERN_KEY = "cron_create"
# The withdrawal cause when the person typed a new message instead of answering a suggestion card.
DISMISSED_BY_INPUT = "the user sent a new message instead of answering"
# The same withdrawal when that message was queued before the card opened: the person never got to answer it.
INPUT_CAME_FIRST = "the user's next message was already waiting"


def is_optional_card(data: dict) -> bool:
    """A card for jobs Hermes suggested (``cron_create``, the key "Allow new jobs" may grant): answering it
    is optional. A command card, a job that acts outward (its own once-only key) and an edit are required:
    they are never dismissed by new input and never take a typed ``/approve`` meant for another card."""
    return str(data.get("kind") or "") == "schedule" and data.get("pattern_key") == SCHEDULE_PATTERN_KEY


def has_required_approval(session_key: str) -> bool:
    """Something other than an optional suggestion waits for an answer in *session_key*."""
    with _lock:
        return any(not is_optional_card(e.data) for e in live_entries(_gateway_queues.get(session_key, [])))


def dismiss_optional_cards(session_key: str, request_ids=None, cause: str = DISMISSED_BY_INPUT) -> int:
    """Withdraw the suggestion cards waiting in *session_key* (those among *request_ids* when given): the
    person moved on. A withdrawal, never a deny or an allow, so nothing is saved, and a required approval
    among *request_ids* stays exactly as it was."""
    with _lock:
        ids = [e.data.get("request_id") for e in _gateway_queues.get(session_key, []) if is_optional_card(e.data)
               and (request_ids is None or e.data.get("request_id") in request_ids)]
    return sum(withdraw_gateway_approval(session_key, rid, cause) for rid in ids if rid)


def typed_answer_targets(session_key: str, *, target: str | None, resolve_all: bool,
                         approve: bool = True) -> list[str] | None:
    """The request ids a typed ``/approve`` / ``/deny`` (or a bare yes/no) answers, oldest first.

    *target* ``jobs`` (job numbers, or the word ``jobs``): only the suggestion and cards listing jobs;
    ``command``: only required approvals (commands, jobs that act outward, edits). With no target it is
    unambiguous unless a required approval and a suggestion both wait: then an approve answers nothing
    (None), so an answer meant for the suggestion can never authorize the command, and the person is asked
    to name one. A deny (*approve* false) still denies the required approval there: refusing is never
    unsafe, and a suggestion left open never blocks denying a command."""
    with _lock:
        entries = live_entries(_gateway_queues.get(session_key, []))
    optional = [e for e in entries if is_optional_card(e.data)]
    required = [e for e in entries if not is_optional_card(e.data)]
    if target == "jobs":
        picked = [e for e in entries if e in optional or e.data.get("jobs")]
    elif target == "command":
        picked = required
    elif approve and (required or any(e.name_required for e in optional)) and optional:
        return None
    else:
        picked = required or optional
    return [str(e.data.get("request_id")) for e in (picked if resolve_all else picked[:1])]


_NO_SCHEDULE_CARD_SOURCES = frozenset({"kanban", "oneshot"})
# Platforms whose turns no one watches: cron runs and the batch runner's prompts.
_NO_SCHEDULE_CARD_PLATFORMS = frozenset({"cron", "batch"})


def schedule_card_skip_reason(*, platform: str | None = None, session_key: str | None = None,
                              live: bool = False, pattern_key: str = SCHEDULE_PATTERN_KEY) -> str | None:
    """Why a model-created job would be saved without a "Schedule this job?" card, or None when one is
    shown. The one answer both the gate (``tools/cronjob_tools.py``) and the proactive prompt line
    (``agent/system_prompt.py``) read, so the model is never pushed to create jobs where none asks.

    yolo and ``approvals.mode: off`` do not skip it: they waive command prompts, not consent to a job
    that acts later, unwatched. No card: no one can answer (cron, ``-q`` and
    other finite turns, kanban workers, unattended platforms including ``api_server``, whose stock
    OpenAI-compatible clients never answer an ``approval.request``); with *session_key*, the user
    already allowed *pattern_key* (new jobs; an edit's key is never granted); with *live* (the gate, inside the turn), no surface is bound to ask on.
    The prompt line is built once per session, so it reads only the session's fixed facts."""
    platform = platform or _get_session_platform()
    if platform in _NO_SCHEDULE_CARD_PLATFORMS or platform in approval_context._UNATTENDED_APPROVAL_PLATFORMS \
            or approval_context._no_user_can_answer() or _launch_source() in _NO_SCHEDULE_CARD_SOURCES:
        return "nobody can answer an approval here"
    if session_key is not None and is_approved(session_key, pattern_key):
        return "the user already allowed new jobs"
    if live and not _card_answerable():
        return "nobody can answer an approval here"
    return None


def ask_schedule_card(*, display_target: str, description: str, pattern_key: str, kind: str, once_only: bool,
                      jobs: list | None) -> dict:
    """Put one "Schedule this job?" / "Change this job?" card in front of the person and return the gate's
    result. Not ``_run_approval_gate``: yolo and ``approvals.mode: off`` waive command prompts, not consent
    to a job that acts later, unwatched; the caller has already checked ``schedule_card_skip_reason``."""
    approval_callback, is_cli, is_gateway, is_ask = _presence()
    return _human_decision(
        _ACTION_GATE, command=display_target, description=description, pattern_key=pattern_key,
        pattern_keys=[pattern_key], session_key=get_current_session_key(), approval_callback=approval_callback,
        is_cli=is_cli, is_gateway=is_gateway, is_ask=is_ask, kind=kind, once_only=once_only, jobs=jobs)


def _card_answerable() -> bool:
    """Whether the gate would put a card in front of someone now, by the branch ``_human_decision`` takes:
    a gateway/ask context needs a bound notifier (or the CLI panel it falls through to); without one the
    gate parks a pending approval nobody sees (a gateway ``/background`` task), so no card is shown."""
    approval_callback, is_cli, is_gateway, is_ask = _presence()
    if is_gateway or is_ask:
        return _gateway_notify_cb(get_current_session_key()) is not None or _should_fall_through_to_cli_approval(
            is_cli=is_cli, approval_callback=approval_callback, notify_cb=None)
    return is_cli


def _launch_source() -> str:
    """The gateway-frozen launch source of the running session (``kanban``, ``oneshot``, ``cli``...), or ''."""
    try:
        from gateway.session_policy import active_policy  # health: allow PLC0415 -- the gateway package is optional
    except ImportError:  # install without the gateway package
        return ""
    policy = active_policy()
    return policy.source if policy is not None else ""
