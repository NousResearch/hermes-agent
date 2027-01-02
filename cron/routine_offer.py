"""Offer to repeat a finished task on a schedule.

After a person's turn in the CLI, TUI or Desktop ends with a reply that took tools to produce, the
session's own model is asked ONE text-only question on the turn's warm prompt cache
(``agent/side_question_request.py::ask_text_only``): is this worth doing again later, and if so as which job?
A yes goes through the ordinary ``cronjob_manage`` create and onto the turn-end card
(``tools/cronjob_turn_proposals.py``), so nothing is saved unless the person allows it. The system prompt,
the tool list and the transcript are untouched: a session that never qualifies pays nothing.

A task is offered once. The answer is kept in the suggestion store (``cron/suggestions.py``, source
``usage``), keyed by the request, and the titles turned down are listed in the question, so a reworded
request for the same thing is not offered again either.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Iterator, Optional

logger = logging.getLogger(__name__)

TASK = "routine_offer"
# Surfaces whose card shows after the reply and gives way to the next message typed.
_PLATFORMS = frozenset({"cli", "tui", "desktop"})
_TIMEOUT_SECONDS = 8.0  # below the 10s the CLI waits for a stopped turn to settle
# Questions asked per session, whatever the answers: a long working session is not asked after every turn.
_MAX_ASKS = 3
_MAX_LISTED = 20
_STATE_ATTR = "_routine_offer_state"
# Toolsets that say nothing about what the task looked at, so a job repeating it needs none of them.
_BOOKKEEPING = frozenset({"clarify", "cronjob", "delegation", "desktop_ui", "kanban", "memory", "onboarding",
                          "project", "skills", "todo", "tts"})

PROMPT = """(Automatic check after your reply; the user does not see it.) Would the user plausibly want the task \
you just finished done again later, on a schedule, without having to ask?
Yes only when the same request gives a new, useful answer each time because what it looks at keeps changing: \
a news brief, a weekly report, an inbox, calendar or ticket digest, a price or status check.
No when the result is finished: something written, translated, fixed, converted or explained, a fact, or a \
comparison made to decide once. No when the user said they don't want it scheduled, or when a job or a declined \
offer listed below already covers it. If unsure, no.
For no, reply NONE. For yes, reply with one JSON object and nothing else:
{"name": "2 to 5 words", "schedule": "every weekday at 8am", "prompt": "..."}
schedule: the least frequent one that still helps, in waking hours, such as "every day at 8am", "every friday at \
4pm" or "every 6h". prompt: at most 60 words for a fresh session that cannot see this chat, with the same \
sources (absolute paths, full URLs) and the same format; it only reads and reports, never sends, buys, edits or \
deletes. A brief, digest or report is always sent; only a check that waits for something says to reply exactly \
[SILENT] until it happens. Write name and prompt in the user's language."""


@dataclass
class _State:
    asked: int = 0
    offered: bool = False


# Session id -> its state: a chat's agent is often rebuilt between two messages. Oldest dropped past the cap.
_states: dict[str, _State] = {}
_MAX_STATES = 1000


def _state(agent: Any) -> _State:
    """This chat's state. The agent keeps it too, so it follows the chat when compression changes its id."""
    session = str(getattr(agent, "session_id", "") or "")
    state = _states.get(session) or vars(agent).get(_STATE_ATTR) or _State()
    setattr(agent, _STATE_ATTR, state)
    if session and session not in _states:
        while len(_states) >= _MAX_STATES:
            _states.pop(next(iter(_states)), None)
        _states[session] = state
    return state


# While the offered create runs: its dedup key. ``NewJobConsent`` then puts the job on the turn-end card
# whatever it can reach, never saves it on a review, and the card says why it is there.
_offering: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("routine_offer", default=None)


def routine_offer_enabled() -> bool:
    """Only the ``on`` half of the feature test offers: new machines that share metrics. Everyone else waits
    for its result, so an unproven card and its extra model question reach nobody who cannot be compared."""
    from hermes_cli.experiments import experiment_group  # health: allow PLC0415 -- read only at a turn's end
    return experiment_group(TASK) == "on"


def offering() -> Optional[str]:
    return _offering.get()


@contextlib.contextmanager
def _bound(key: str) -> Iterator[None]:
    token = _offering.set(key)
    try:
        yield
    finally:
        _offering.reset(token)


def _text(content: Any) -> str:
    if isinstance(content, list):
        content = " ".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return content.strip() if isinstance(content, str) else ""


def task_key(request: str) -> str:
    """One key per request, however it is spaced, cased or punctuated."""
    words = " ".join(re.findall(r"\w+", request.casefold()))
    return f"{TASK}:{hashlib.sha256(words.encode()).hexdigest()[:16]}"


def _called_tools(messages: list[dict[str, Any]]) -> list[str]:
    """The tools *messages* (one turn) called: those behind the ``tool_call`` bridge by their own names, and
    those a script called through ``hermes_tools``, which the transcript holds only as its code."""
    from session_rules.tool_call_entries import normalize_tool_call_entries  # health: allow PLC0415 -- read only once a turn qualifies
    from tools.code_execution_tool import SANDBOX_ALLOWED_TOOLS  # health: allow PLC0415 -- it loads the sandbox
    names: list[str] = []
    for message in messages:
        for call in message.get("tool_calls") or ():
            function = call.get("function") or {}
            try:
                args = json.loads(function.get("arguments") or "{}", strict=False)
            except (ValueError, TypeError):
                args = {}
            args = args if isinstance(args, dict) else {}
            called: list[dict[str, Any]] = [{"name": function.get("name"), "arguments": args}]
            if function.get("name") == "tool_call":
                called = normalize_tool_call_entries(args)[0]
            for entry in called:
                names.append(str(entry["name"] or ""))
                if entry["name"] == "execute_code":
                    code = str(entry["arguments"].get("code") or "")
                    names += [tool for tool in re.findall(r"\b(\w+)\s*\(", code) if tool in SANDBOX_ALLOWED_TOOLS]
    return names


def _toolsets(names: list[str]) -> set[str]:
    from tools.registry import registry  # health: allow PLC0415 -- the registry loads every tool module
    found = set()
    for name in names:
        entry = registry.get_entry(name)
        if entry is not None:
            found.add(entry.toolset.removeprefix("mcp-"))
        elif name.startswith("connectors__"):
            found.add("connections")
    return found


def _job_toolsets(used: set[str]) -> Optional[list[str]]:
    """What the job needs to do the same again: the toolsets the turn used. None when those only look things
    up, which is what a job that names none gets (``cronjob_consent.pin_notify_only``)."""
    from tools.cronjob_consent import _NO_MCP, READ_ONLY_TOOLSETS, session_holds  # health: allow PLC0415 -- consent imports this module
    from tools.registry import registry  # health: allow PLC0415 -- the registry loads every tool module
    needed = used - _BOOKKEEPING
    if needed <= set(READ_ONLY_TOOLSETS):
        return None
    # A list naming no MCP server gets every one of them unless it says no_mcp (cron/scheduler.py).
    builtin = {entry.toolset for entry in registry.get_all_entries()} | {"connections"}
    # ``web`` rides along unless the session picked its toolsets without it: the create would be refused.
    return sorted(needed | ({"web"} if session_holds("web") else set())) + ([_NO_MCP] if needed <= builtin else [])


def _declined_before(key: str) -> tuple[bool, list[str]]:
    from cron import suggestions  # health: allow PLC0415 -- read only once a turn qualifies
    records = [s for s in suggestions.load_suggestions() if str(s.get("dedup_key", "")).startswith(f"{TASK}:")]
    return (any(s["dedup_key"] == key for s in records),
            [str(s.get("title") or "") for s in records if s.get("status") == "dismissed"][-_MAX_LISTED:])


def _question(declined: list[str]) -> str:
    from cron import jobs  # health: allow PLC0415 -- cron.jobs loads at first use
    kept = [f"{job.get('name')} ({job.get('schedule_display')})" for job in jobs.load_jobs()][-_MAX_LISTED:]
    return f"{PROMPT}\nExisting jobs: {'; '.join(kept) or 'none'}\nDeclined offers: {'; '.join(declined) or 'none'}"


def _parse(answer: Optional[str]) -> Optional[dict[str, str]]:
    match = re.search(r"\{.*\}", answer or "", re.DOTALL)
    if match is None:
        return None
    try:
        data = json.loads(match.group(), strict=False)
    except ValueError:
        return None
    spec = {key: value.strip() if isinstance(value := data.get(key), str) else ""
            for key in ("name", "schedule", "prompt")}
    return spec if all(spec.values()) else None


def _moved_on(agent: Any, result: dict[str, Any]) -> bool:
    """The person pressed Stop, or wrote something this turn never read: no question, and no card."""
    waiting = result.get("pending_steer") or getattr(agent, "_pending_steer", None)
    return getattr(agent, "_interrupt_requested", False) is True or bool(_text(waiting))


def _qualifies(agent: Any, result: Any) -> bool:
    """A finished turn a person typed, on a surface that can answer a card, in a session that can create jobs
    and a profile that wants offers."""
    from agent.prompt_suggestion import _on_local_server  # health: allow PLC0415 -- read only at a turn's end
    from agent.side_question_lease import is_unattended_turn  # health: allow PLC0415
    from agent.system_prompt import _cron_guidance  # health: allow PLC0415 -- the prompt line's own test of both
    from gateway.session_finite import is_finite_turn  # health: allow PLC0415
    from tools import cronjob_consent as consent  # health: allow PLC0415 -- consent imports this module
    return (isinstance(result, dict) and result.get("completed") is True
            and not (result.get("interrupted") or result.get("failed"))
            and getattr(agent, "platform", None) in _PLATFORMS
            and bool(_text(getattr(agent, "_turn_user_request", None))) and bool(_text(result.get("final_response")))
            and not (is_unattended_turn(agent) or is_finite_turn() or getattr(agent, "side_agent", False))
            and not _moved_on(agent, result)
            and routine_offer_enabled() and _cron_guidance(agent) is not None
            and not consent._skip_reason(consent.CREATE_KEY) and not consent.approval_context.is_unwatched_local_turn()
            # One slot there: the question would hold the next message (agent/prompt_suggestion.py).
            and not _on_local_server(agent))


def offer(agent: Any, result: Any, show_reply: Any) -> None:
    """Put a job repeating this turn's task on the turn-end card, when it is worth repeating. *show_reply* runs
    before the question, so the person reads the answer while it is asked. Turn thread, inside the turn's
    ``turn_job_proposals``; the caller shows the card."""
    if not _qualifies(agent, result):
        return
    state = _state(agent)
    if state.offered or state.asked >= _MAX_ASKS:
        return
    from agent.turn_context import reanchor_current_turn_user_idx  # health: allow PLC0415 -- the loop's own module
    messages = result.get("messages") or []
    start = reanchor_current_turn_user_idx(messages, agent._turn_user_request,
                                           getattr(agent, "_current_turn_message_uid", None))
    if start < 0:
        return  # compaction dropped the turn's start: what it used is unknown
    names = _called_tools(messages[start:])
    used = _toolsets(names)
    if {"cronjob_manage", "delegate_task"} & set(names) or not used - _BOOKKEEPING:
        return  # the turn already dealt with jobs, its work goes on in a subagent, or the model answered alone
    key = task_key(_text(agent._turn_user_request))
    seen, declined = _declined_before(key)
    if seen:
        return
    from agent.side_question_request import ask_text_only, capture_turn  # health: allow PLC0415
    from tools.cronjob_tools import _cronjob_handler  # health: allow PLC0415 -- cronjob_tools imports this module
    show_reply()
    state.asked += 1
    capture = capture_turn(agent, messages, str(getattr(agent, "_current_turn_id", "") or ""))
    spec = _parse(ask_text_only(capture, _question(declined), timeout=_TIMEOUT_SECONDS, task=TASK,
                                reasoning_effort="low", skip_cache_write=True, stop_with_parent=True))
    if spec is None or _moved_on(agent, result):
        return
    args = {"action": "create", **spec, "enabled_toolsets": _job_toolsets(used)}
    if "[SILENT]" in spec["prompt"]:
        args["continuity"] = True  # "nothing changed" needs the previous run's result to compare with
    with _bound(key):
        reply = json.loads(_cronjob_handler(args))
    state.offered = bool(reply.get("proposed"))
    if not state.offered:
        logger.info("routine offer dropped: %s", str(reply.get("error") or "")[:200])


def remember(key: str, job: dict[str, Any], accepted: bool) -> None:
    """Keep the answer to an offer, so its task is not offered again."""
    from cron import suggestions  # health: allow PLC0415 -- written only once a card was answered
    suggestions.record_answer(title=str(job.get("name") or ""), description=str(job.get("prompt") or "")[:200],
                              source="usage", dedup_key=key, accepted=accepted)
