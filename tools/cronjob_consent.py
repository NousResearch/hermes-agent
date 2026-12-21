"""Consent for model-made scheduled jobs: which tier a job is in, and the card or review it gets.

Tiers are computed here from the job exactly as it will be saved and from where the request came
from, never from the model's say-so:

- ``asked`` (T1): the person's own message this turn asked for it, and the job can only message them
  (delivers to their own chat, Inbox or home channel; no script; read-only toolsets). The guardian in
  ``approval.smart`` reviews the message against the job; on APPROVE it saves without a card and the
  tool result carries one confirmation line with the undo command. Any other verdict asks on a card.
- ``proposed`` (T2): notify-only, but nobody asked (or the review did not approve, or a script runs).
  Every such job proposed in one tool round shares ONE card, with a per-job include list.
- ``outward`` (T3): it can act outside the person's own chat (posts elsewhere, write-capable or MCP
  toolsets). Its own card every time; "Always allow new jobs" never covers it.

Edits always ask ("Change this job?"), and so does resuming a paused job. Where nobody can answer a
card (cron runs, ``-q``, kanban workers, unattended platforms) jobs save as they always did.
"""

from __future__ import annotations

import contextlib
import contextvars
import copy
import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from pathlib import Path

from agent.subagent_lifecycle import get_active_subagent_parent
from approval import context as approval_context, gate, schedule_card, smart
from cron import jobs as cron_jobs
from hermes_cli.config import load_config_readonly
from hermes_constants import get_hermes_home
from hermes_time import now as hermes_now
from tools import cronjob_turn_proposals as turn_proposals
from tools.registry import tool_error
from tools.toolsets import enabled_mcp_server_names

logger = logging.getLogger("tools.cronjob_tools")

# Toolsets a notify-only job may use: each one only reads (search, fetch a page, look at an image,
# search past sessions). Anything else can write, post, run code or reach an app, so it is T3.
# ``no_mcp`` keeps the scheduler from layering every enabled MCP server onto the allowlist.
READ_ONLY_TOOLSETS = ("web", "search", "x_search", "vision", "session_search")
_NO_MCP = "no_mcp"
CREATE_KEY = "cron_create"          # "Always allow new jobs" persists this key
_OUTWARD_KEY = "cron_create_outward"  # asked once_only: never persisted, so no grant covers it
_EDIT_KEY = "cron_update"


class ScheduleDeclined(Exception):
    """A model-initiated create or update the user did not approve; ``args[0]`` is the tool result."""


def _declined(message: str, **extra) -> ScheduleDeclined:
    return ScheduleDeclined(tool_error(message, success=False, declined=True, **extra))


# ---- what the card says -------------------------------------------------------------------------

def _local(iso: str, fmt: str = "%a %b %d %H:%M %Z") -> str:
    return datetime.fromisoformat(iso).astimezone(hermes_now().tzinfo).strftime(fmt)


def approval_when(job: dict[str, Any]) -> str:
    """When the saved job will actually run: a one-shot's own instant, else the schedule's wording (with
    its pinned zone) plus the first run, both in the profile's clock with the zone named."""
    schedule = job.get("schedule") or {}
    if not job.get("enabled", True):
        return f"{job.get('schedule_display', '')}, created paused: it will not run until resumed"
    if schedule.get("kind") == "once" and job.get("next_run_at"):
        return f"once, {_local(job['next_run_at'])}"
    zone = f" {job['timezone']}" if job.get("timezone") else ""
    first = f", first run {_local(job['next_run_at'])}" if job.get("next_run_at") else ""
    return f"{job.get('schedule_display', '')}{zone}{first}{approval_ends(job)}"


_ENDS_WALK_LIMIT = 1000
_CARD_JOBS_MAX = 10  # jobs per card on the per-round fallback path (the turn-end card lists every proposal)


def approval_ends(job: dict[str, Any]) -> str:
    """When a recurring job stops: after its last run, or never on its own. Without it, "every day at
    8am, first run ..." read the same for one run, three runs and forever (patch by @balabommablock-cpu)."""
    times = (job.get("repeat") or {}).get("times")
    if not times:
        return ", runs until you stop it"
    if times == 1:
        return ", 1 run only"
    if times > _ENDS_WALK_LIMIT:  # walking a model-chosen count would pin a CPU; the count alone is honest
        return f", {times} runs"
    last = job.get("next_run_at")
    for _ in range(times - 1):
        last = cron_jobs.compute_next_run(job["schedule"], last, timezone=job.get("timezone")) if last else None
    return f", {times} runs, last {_local(last)}" if last else f", {times} runs"


def _script_shown(job: dict[str, Any], key: str = "script") -> str:
    """The script a job runs, with its first lines when it can be read: a card never hides code."""
    script = job.get(key) or ""
    try:
        path = Path(script).expanduser()
        path = path if path.is_absolute() else get_hermes_home() / "scripts" / path
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, ValueError):
        return f"script {script}"
    body = "\n".join(lines[:40]) + (f"\n... ({len(lines) - 40} more lines)" if len(lines) > 40 else "")
    return f"script {script}:\n{body}"


_MODEL_WORDS = {"gpt": "GPT", "glm": "GLM", "ai": "AI", "llama": "Llama", "qwen": "Qwen", "oss": "OSS"}


def model_words(model: str) -> str:
    """A model id as a person reads it: ``anthropic/claude-haiku-5.5`` -> ``Claude Haiku 5.5``."""
    words = str(model).rsplit("/", 1)[-1].replace("_", "-").split("-")
    return " ".join(_MODEL_WORDS.get(w.lower(), w if any(c.isdigit() for c in w) else w.capitalize()) for w in words if w)


def _runs_on(job: dict[str, Any]) -> str:
    """The model a run uses, by the scheduler's precedence: the job's pin > ``cron.model`` > main model."""
    if job.get("model"):
        return model_words(job["model"])
    cfg = load_config_readonly()
    cron_model = (cfg.get("cron") or {}).get("model") if isinstance(cfg.get("cron"), dict) else ""
    if cron_model:
        return f"{model_words(cron_model)}, the model set for scheduled jobs"
    main = cfg.get("model")
    main = main.get("default") if isinstance(main, dict) else main
    return f"your main model, {model_words(main)}" if main else "your main model"


def approval_task(job: dict[str, Any]) -> str:
    """What the saved job will actually run and where it goes, so the card never hides work."""
    if job.get("no_agent"):
        task = f"runs {_script_shown(job)}"
    else:
        skills = ", ".join(job.get("skills") or [])
        task = job.get("prompt") or ""  # whole: it is what the user consents to; surfaces page it
        task = f"{task} (skills: {skills})" if task and skills else task or f"skills: {skills}"
        task = f"{task} (after running {_script_shown(job)})" if job.get("script") else task
    extras = [f"checks {_script_shown(job, 'monitor_script')} first each run"] if job.get("monitor_script") else []
    extras += [f"checks URL {job['monitor_url']} first each run"] if job.get("monitor_url") else []
    extras += [text for text in (
        job.get("workdir") and f"runs in {job['workdir']}",
        job.get("context_from") and f"reads output of {', '.join(job['context_from'])}",
        job.get("enabled_toolsets") is not None and _toolsets_shown(job),
        job.get("attach_to_session") and "copied into the chat's history") if text]
    if not job.get("no_agent"):
        extras.append(f"runs on {_runs_on(job)}")
    extras.append(f"results go to {audience(job, job.get('deliver'))}")
    if job.get("failure_deliver") and job["failure_deliver"] != job.get("deliver"):
        extras.append(f"failure notices go to {audience(job, job['failure_deliver'])}")
    return "; ".join([task, *extras])


def _toolsets_shown(job: dict[str, Any]) -> str:
    """The job's tools in words, from the same ``tool_reach`` as its "Asks every time" reasons."""
    reach = tool_reach(job)
    if reach.every:
        return "tools: every toolset cron jobs get"
    mcp = " and your MCP servers" if reach.mcp_all else ""
    if reach.names and not reach.acting and not reach.mcp_aliased and not mcp:
        return "only looks things up, never acts"
    return f"tools: {', '.join(reach.names) or 'none'}{mcp}" if reach.names else f"tools: {'your MCP servers' if mcp else 'none'}"


_NOWHERE = "nowhere (saved to the job's history only)"


def _same_chat(origin: Optional[dict[str, Any]], target: dict[str, Any]) -> bool:
    """Same platform, chat AND topic: another Telegram topic in this group is not "this chat"."""
    return bool(origin) and all(str(origin.get(k) or "") == str(target.get(k) or "")
                                for k in ("platform", "chat_id", "thread_id"))


def _target_label(job: dict[str, Any], part: str, target: dict[str, Any]) -> str:
    origin = job.get("origin") if isinstance(job.get("origin"), dict) else {}
    if target.get("_resolved_from") == "origin" or _same_chat(origin, target):
        return "this chat"
    if target.get("_resolved_from") in ("origin_fallback", "home") or part.lower() == "all":
        return f"the {target['platform']} home channel"
    return part


def _token_targets(job: dict[str, Any], part: str) -> list[dict[str, Any]]:
    from cron.scheduler import _resolve_delivery_targets  # health: allow PLC0415 -- the scheduler is heavy; only a card needs it
    return _resolve_delivery_targets({**job, "deliver": part, "failure_deliver": None})


def _token_audience(job: dict[str, Any], part: str) -> str:
    """Where one deliver token lands for this job, by the scheduler's own resolver (the one a run uses)."""
    if part.lower() == "local":
        return _NOWHERE
    targets = _token_targets(job, part)
    if not targets:
        return _NOWHERE if part.lower() == "origin" else (
            f"nowhere ({part} has no destination configured; saved to the job's history only)")
    return ", ".join(_target_label(job, part, target) for target in targets)


def _tokens(deliver: Any) -> list[str]:
    return [p.strip() for p in str(deliver or "origin").split(",") if p.strip()]


def audience(job: dict[str, Any], deliver: Any) -> str:
    """The card's plain answer to "who sees this", resolved the way a run resolves it."""
    return ", ".join(_token_audience(job, p) for p in _tokens(deliver))


def delivery_shown(job: dict[str, Any], key: str) -> str:
    """An edit card's delivery line: the stored token and who it reaches, so a change of either asks."""
    raw = job.get(key) or ""
    return f"{raw} ({audience(job, raw)})" if raw else ""


# ---- the tier -----------------------------------------------------------------------------------

_OWN_TOKENS = frozenset({"origin", "local", "inbox"})


def _reaches_only_the_user(job: dict[str, Any], deliver: Any) -> bool:
    """Every token lands in the requester's own chat (same topic), Inbox, history or a home channel."""
    origin = job.get("origin") if isinstance(job.get("origin"), dict) else {}
    for part in _tokens(deliver):
        if part.lower() in _OWN_TOKENS:
            continue
        targets = _token_targets(job, part)
        if not targets:  # an explicit target with no destination here is still meant for somewhere else
            return False
        for target in targets:
            if not (_same_chat(origin, target) or target.get("_resolved_from") in ("origin", "origin_fallback", "home")):
                return False
    return True


@dataclass(frozen=True)
class ToolReach:
    """What a job's agent can use, read once: the card's tools line and its "Asks every time" reasons both
    come from here, so they cannot disagree (a "tools: none" job that still reaches MCP servers)."""
    every: bool  # no toolsets set: every toolset cron jobs get
    names: tuple[str, ...]  # the toolsets set, ``no_mcp`` left out
    acting: tuple[str, ...]  # of those, the ones beyond the read-only set
    mcp_aliased: tuple[str, ...]  # MCP servers named like a toolset in ``names``: their tools join it
    mcp_all: bool  # the configured MCP servers stay reachable (no ``no_mcp`` marker)


def tool_reach(job: dict[str, Any]) -> ToolReach:
    toolsets = job.get("enabled_toolsets")
    if toolsets is None:
        return ToolReach(True, (), (), (), False)
    names = tuple(t for t in toolsets if t != _NO_MCP)
    servers = enabled_mcp_server_names(load_config_readonly())
    return ToolReach(False, names, tuple(sorted(set(names) - set(READ_ONLY_TOOLSETS))),
                     tuple(sorted(set(names) & servers)), _NO_MCP not in toolsets and bool(servers))


def outward_reasons(job: dict[str, Any]) -> list[str]:
    """Why the job as saved can act outside the person's own chat; empty = notify-only."""
    reasons = []
    reach = tool_reach(job)
    if reach.every:
        reasons.append("it can use every toolset cron jobs get")
    elif reach.acting:
        reasons.append(f"it can use {', '.join(reach.acting)}")
    elif reach.mcp_aliased:
        reasons.append(f"it can use the MCP server {', '.join(reach.mcp_aliased)}")
    elif reach.mcp_all:
        reasons.append("it can use your MCP servers")
    if _runs_code(job):  # code on this machine is beyond a message: own card, and a grant never covers it
        reasons.append("it runs a script on this machine")
    for key in ("deliver", "failure_deliver"):
        if job.get(key) and not _reaches_only_the_user(job, job[key]):
            reasons.append(f"it posts to {audience(job, job[key])}")
    return reasons


def pin_notify_only(job: dict[str, Any]) -> None:
    """A model job that set no toolsets and only messages the user runs with the read-only set, so its
    tier is true of the job that is saved (an unpinned job would get every cron toolset)."""
    if job.get("enabled_toolsets") is None:
        probe = {**job, "enabled_toolsets": [*READ_ONLY_TOOLSETS, _NO_MCP]}
        if not outward_reasons(probe):
            job["enabled_toolsets"] = probe["enabled_toolsets"]


def _runs_code(job: dict[str, Any]) -> bool:
    return bool(job.get("script") or job.get("no_agent") or job.get("monitor_script"))


# ---- provenance ---------------------------------------------------------------------------------

def turn_user_request() -> Optional[str]:
    """What the person typed this turn (``agent._turn_user_request``), or None on a synthesized turn
    (a cron run, a background result, a relayed message) or outside an agent turn. Tool results,
    emails and pages never reach it: it is the turn's own user message, set before any tool runs."""
    request = getattr(get_active_subagent_parent(), "_turn_user_request", None)
    if isinstance(request, list):  # multimodal content: the text parts are what the person said
        request = " ".join(p.get("text", "") for p in request if isinstance(p, dict) and p.get("type") == "text")
    return request.strip() if isinstance(request, str) and request.strip() else None


def _why(request: Optional[str]) -> str:
    if not request:
        return "Why: Hermes suggested it; you did not ask for a job this turn"
    quoted = " ".join(request.split())
    return f"Why: you said \"{quoted[:157] + '...' if len(quoted) > 160 else quoted}\""


def proactive_enabled() -> bool:
    """``cron.proactive`` (default on): whether the model is told to propose jobs on its own."""
    cron_cfg = load_config_readonly().get("cron")
    value = cron_cfg.get("proactive", True) if isinstance(cron_cfg, dict) else True
    return str(value).strip().lower() not in ("off", "false", "0", "no")


# ---- asking -------------------------------------------------------------------------------------

def _skip_reason(pattern_key: str) -> Optional[str]:
    return schedule_card.schedule_card_skip_reason(session_key=gate.get_current_session_key(), live=True, pattern_key=pattern_key)


def _refuse_unwatched(action: str, name: str) -> None:
    """A local chat's turn nobody there sent (a teammate bot's message, a relayed delivery), with nobody
    attached to answer: declined at once. Not a skip, which would save without consent, and not a card,
    which would hold the chat for the whole approval timeout."""
    if approval_context.is_unwatched_local_turn():
        logger.info("cronjob %s %r declined: nobody is in this chat to answer its card", action, name)
        raise _declined("Nobody is in this chat to approve a job right now (this message did not come from the "
                        "user); nothing was saved. Do not retry it: say what you would schedule, and the user "
                        "can ask for it.")


def ask_card(*, action: str, name: str, description: str, display_target: str, kind: str = "schedule",
             once_only: bool = False, pattern_key: str = CREATE_KEY, jobs: Optional[list] = None) -> Optional[dict]:
    """Show one schedule card; the gate result on approval (``include`` = 1-based jobs kept on a batched
    card), None when no card can be shown here; raises ``ScheduleDeclined`` otherwise."""
    reason = _skip_reason(pattern_key)
    if reason:
        logger.info("cronjob %s %r applied without a card: %s", action, name, reason)
        return None
    _refuse_unwatched(action, name)
    # Cards follow ``cron.proactive`` and whether anyone can answer, never ``approvals.mode`` or yolo.
    result = schedule_card.ask_schedule_card(display_target=display_target, description=description, pattern_key=pattern_key,
                                    kind=kind, once_only=once_only, jobs=jobs)
    if result.get("approved"):
        return result
    message = {
        "denied": "The user declined this on the schedule card; nothing was saved. Tell them in one line "
                  "what you wanted to schedule, and do not retry it.",
        "timeout": "The user did not answer the schedule card in time; nothing was saved. Do not retry it.",
    }.get(result.get("outcome"), "The schedule card was not approved; nothing was saved. Do not retry it.")
    deny_reason = result.get("deny_reason")
    if deny_reason:  # ``/deny <reason>``: the user's own words, so the model can adapt instead of guessing
        message += f' Reason given by the user: "{deny_reason}".'
    raise _declined(message, **({"deny_reason": deny_reason} if deny_reason else {}),
                    **({"user_summary": result["user_summary"]} if result.get("user_summary") else {}))


def _passed_while_waiting(when: Optional[str]) -> bool:
    """A run time at or before now once the card is answered: saving it would fire late or retire unrun
    (a one-shot already inside create's 120 s grace window when the card appeared)."""
    first = cron_jobs._parse_aware(when) if when else None
    return first is not None and first <= cron_jobs._hermes_now()


def _answer_by(*whens: Optional[str], names: Optional[list[str]] = None) -> str:
    """``\nAnswer before <time> ...`` when a run the card shows comes before the approval window ends: the
    card's deadline line names the window, but an answer after that first run does not save it (GottZ r2
    2.6). With *names* (a card listing several jobs) each such job gets its own line: a late answer drops
    only the jobs whose first run passed, and keeps the rest."""
    window = approval_context._get_approval_timeout()
    due = [(i, t) for i, t in enumerate(cron_jobs._parse_aware(w) if w else None for w in whens)
           if t is not None and (t - cron_jobs._hermes_now()).total_seconds() < window]
    if not due:
        return ""
    if names is None:
        first = min(t for _i, t in due)
        return f"\nAnswer before {_local(first.isoformat())}: after that first run this card saves nothing"
    return "".join(f"\nAnswer before {_local(t.isoformat())} to keep \"{names[i]}\": after its first run it is "
                   f"not saved" for i, t in due)


def _stale() -> ScheduleDeclined:
    return _declined("The card was answered after the first run it showed had passed; nothing was saved. "
                     "Offer the job again with a later time if it is still wanted.")


def _summary(job: dict[str, Any]) -> str:
    return f"\"{job['name']}\" ({approval_when(job)}): {approval_task(job)}"


def undo_button_shown() -> bool:
    """Desktop draws an Undo button for a job saved without a card, so its reply needs no undo command."""
    return getattr(get_active_subagent_parent(), "platform", None) == "desktop"


def undo_line(job: dict[str, Any]) -> str:
    line = f"Scheduled \"{job['name']}\" ({approval_when(job)})."
    if undo_button_shown():
        return line
    from cron.session_notes import remember_undo  # health: allow PLC0415 -- cron.jobs loads at first use
    remember_undo(job["id"], str(getattr(get_active_subagent_parent(), "session_id", "") or ""))
    return f"{line} Undo: /cron remove {job['id']}"


# ---- one card per tool round for proposed jobs -------------------------------------------------

@dataclass
class _ProposalRound:
    """One assistant message's proposed creates, each keyed by the tool call that carries it (the call id
    and its place among that call's creates), so a bridged call, a call dispatched concurrently and its
    row on the shared card are one identity. ``lock`` lets one card at a time be built and answered:
    concurrent creates of the message wait, then find their answer in ``decided``."""
    creates: list[tuple[str, dict[str, Any]]]
    decided: dict[str, tuple[bool, str]] = field(default_factory=dict)  # key -> (kept, fingerprint shown)
    lock: threading.RLock = field(default_factory=threading.RLock)
    seen: dict[str, int] = field(default_factory=dict)  # call id -> creates of it dispatched so far

    def key_for(self, args: dict[str, Any]) -> str:
        """This dispatch's key: its call's next create, else (no call id bound) its arguments."""
        call_id = approval_context.current_tool_call_id()
        if call_id and any(key.startswith(f"call:{call_id}#") for key, _a in self.creates):
            with self.lock:
                ordinal = self.seen.get(call_id, 0)
                self.seen[call_id] = ordinal + 1
            return f"call:{call_id}#{ordinal}"
        return _key(args)


_round: contextvars.ContextVar[Optional[_ProposalRound]] = contextvars.ContextVar("cron_proposal_round", default=None)
_collecting: contextvars.ContextVar[bool] = contextvars.ContextVar("cron_proposal_collecting", default=False)


class ScheduleDeferred(ScheduleDeclined):
    """A proposed create kept for the turn-end card (``tools/cronjob_turn_proposals.py``); ``args[0]`` is
    its tool result. Nothing is saved now."""


class _Collected(ScheduleDeclined):
    """Raised by the approve hook during a sibling dry run: ``args[1]`` is the record it would save."""


def _call_args(call: Any) -> tuple[str, str, dict]:
    """``(id, name, arguments)`` of one tool call, object or dict shaped."""
    fn = getattr(call, "function", None) or (call.get("function") if isinstance(call, dict) else None) or {}
    name = getattr(fn, "name", None) or (fn.get("name") if isinstance(fn, dict) else "") or ""
    raw = getattr(fn, "arguments", None) or (fn.get("arguments") if isinstance(fn, dict) else None) or "{}"
    call_id = getattr(call, "id", None) or (call.get("id") if isinstance(call, dict) else None) or ""
    try:
        args = json.loads(raw, strict=False) if isinstance(raw, str) else dict(raw)
    except (ValueError, TypeError):
        args = {}
    return str(call_id), name, args if isinstance(args, dict) else {}


def _creates_in(calls: list) -> list[tuple[str, dict[str, Any]]]:
    """Every ``cronjob_manage`` create in one tool round, direct or through the ``tool_call`` bridge in any
    shape it accepts (a ``calls`` batch, the single ``name``/``arguments`` form, JSON-string arguments),
    as ``(key, arguments)``: the key names the carrying call, so the create matches its own dispatch."""
    from tools.deferral import normalize_tool_call_entries  # health: allow PLC0415 -- the bridge module loads the tool catalog
    found = []
    for call in calls or []:
        call_id, name, args = _call_args(call)
        inner = [(name, args)] if name != "tool_call" else [
            (entry["name"], entry["arguments"]) for entry in normalize_tool_call_entries(args)[0]]
        creates = [a for n, a in inner if n == "cronjob_manage" and isinstance(a, dict)
                   and str(a.get("action", "")).strip().lower() == "create"]
        found += [(f"call:{call_id}#{i}" if call_id else _key(a), a) for i, a in enumerate(creates)]
    return found


def _key(args: dict[str, Any]) -> str:
    """One proposal's identity: every argument, so calls differing only in ``repeat`` or skills stay apart."""
    return json.dumps(args, sort_keys=True, default=str)


@contextlib.contextmanager
def job_proposal_round(calls: list):
    """Bind one assistant message's tool calls, so its proposed jobs share one card. Inside a bound round
    (the dispatcher binds the whole message before splitting it into segments) a segment's own bind is a
    no-op: it would split the message's jobs into one card per segment."""
    if _round.get() is not None:
        yield
        return
    token = _round.set(_ProposalRound(_creates_in(calls)) if len(_creates_in(calls)) > 1 else None)
    try:
        yield
    finally:
        _round.reset(token)


def _dry_run(args: dict[str, Any]) -> Optional[dict[str, Any]]:
    """The record a sibling create would save (every create rule checked), or None if it would fail."""
    from tools.cronjob_tools import _cronjob_handler  # health: allow PLC0415 -- cronjob_tools imports this module
    token = _collecting.set(True)
    try:
        _cronjob_handler(args)
    except _Collected as collected:
        return collected.args[1]
    finally:
        _collecting.reset(token)
    return None


def _fingerprint(job: dict[str, Any]) -> str:
    """What a shared card showed for a job, minus its run time: a relative schedule ("in 3h") prepared
    again at save moves by the minutes the card waited, and must not re-ask an answered job."""
    return f"{job['name']}: {approval_task(job)}"


# ---- the create hook ----------------------------------------------------------------------------

class NewJobConsent:
    """``create_job``'s ``approve`` hook for a model-initiated create: sees the finished, validated
    record, picks its tier, and asks (or reviews) before it is saved. ``notice`` is the one line the
    model relays when a job saved without a card."""

    def __init__(self, args: dict[str, Any]):
        self.args = args
        self.key = _key(args)
        self.notice: Optional[str] = None
        self.tier: Optional[str] = None

    def __call__(self, job: dict[str, Any]) -> None:
        pin_notify_only(job)
        if _collecting.get():
            raise _Collected(None, job)
        if (shown := turn_proposals.replaying()) is not None:  # a job the user kept on the turn-end card
            turn_proposals.keep_shown_run(job, shown)
            return None
        if (batch := _round.get()) is not None:
            self.key = batch.key_for(self.args)
        outward = outward_reasons(job)
        request = turn_user_request()
        if outward:
            self.tier = "outward"
            return self._own_card(job, request, outward)
        answered = batch is not None and self.key in batch.decided  # a shared card already answered it
        if request and not answered and not job.get("model") and not _skip_reason(CREATE_KEY):
            if smart.smart_job_review(request, _summary(job)) == "approve":
                self.tier, self.notice = "asked", undo_line(job)
                if batch is not None:  # saved already: a sibling's shared card must not list it again
                    batch.decided[self.key] = (True, _fingerprint(job))
                return None
        self.tier = "proposed"
        if not _skip_reason(CREATE_KEY):
            _refuse_unwatched("create", job["name"])
        if not _skip_reason(CREATE_KEY) and turn_proposals.defer(self.args, job):
            raise ScheduleDeferred(turn_proposals.proposed_result(job))
        return self._proposal_card(job, request)

    def _own_card(self, job: dict[str, Any], request: Optional[str], outward: list[str]) -> None:
        shown = ask_card(action="create", name=job["name"], once_only=True, pattern_key=_OUTWARD_KEY,
                         description=f"Schedule {_summary(job)}\n{_why(request)}\nAsks every time: {'; '.join(outward)}"
                                     f"{_answer_by(job.get('next_run_at'))}",
                         display_target=f"<cronjob_manage> (schedule \"{job['name']}\")")
        if shown is not None and _passed_while_waiting(job.get("next_run_at")):
            raise _stale()

    def _proposal_card(self, job: dict[str, Any], request: Optional[str]) -> None:
        batch = _round.get()
        if batch is None:
            return self._ask_proposal(job, request, None)
        with batch.lock:  # one card at a time: a concurrent create waits, then reads its answer
            return self._ask_proposal(job, request, batch)

    def _ask_proposal(self, job: dict[str, Any], request: Optional[str], batch: Optional[_ProposalRound]) -> None:
        if batch is not None and self.key in batch.decided:
            kept, shown = batch.decided[self.key]
            if not kept:
                raise _declined("The user left this job out on the schedule card; nothing was saved. Do not retry it.")
            if shown == _fingerprint(job) and not _passed_while_waiting(job.get("next_run_at")):
                return
        if reason := _skip_reason(CREATE_KEY):  # granted, or nobody can answer: saves as before
            logger.info("cronjob create %r saved without a card: %s", job["name"], reason)
            if gate.is_approved(gate.get_current_session_key(), CREATE_KEY):
                self.notice = undo_line(job)
            return
        siblings = []
        if batch is not None:
            for key, args in batch.creates:  # one row per carrying call: never this job twice
                if key != self.key and key not in batch.decided and key not in {k for k, _r in siblings}:
                    record = _dry_run(args)
                    if record is not None and not outward_reasons(record):
                        siblings.append((key, record))
        group = [(self.key, job), *siblings[:_CARD_JOBS_MAX - 1]]  # the rest get the next card
        if len(group) == 1:
            description = f"Schedule {_summary(job)}\n{_why(request)}"
        else:
            description = "\n".join([f"Schedule these {len(group)} jobs:",
                                     *(f"{i}. {_summary(j)}" for i, (_k, j) in enumerate(group, 1)), _why(request)])
        description += _answer_by(*(j.get("next_run_at") for _k, j in group),
                                  names=[j["name"] for _k, j in group] if len(group) > 1 else None)
        try:
            result = ask_card(action="create", name=job["name"], description=description,
                              display_target=f"<cronjob_manage> (schedule \"{job['name']}\")",
                              jobs=[{"index": i, "name": j["name"], "summary": _summary(j)}
                                    for i, (_k, j) in enumerate(group, 1)] if len(group) > 1 else None)
        except ScheduleDeclined:  # denied or unanswered: the card's other jobs are answered too, not re-asked
            if batch is not None:
                for key, record in group:
                    batch.decided[key] = (False, _fingerprint(record))
            raise
        if result is None:
            return
        include = result.get("include")
        kept = set(include) if include is not None else set(range(1, len(group) + 1))
        if batch is not None:
            for i, (key, record) in enumerate(group, 1):  # this job too: a later card must not list it again
                batch.decided[key] = (i in kept, _fingerprint(record))
        if 1 not in kept:
            raise _declined("The user left this job out on the schedule card; nothing was saved. Do not retry it.")
        if _passed_while_waiting(job.get("next_run_at")):
            raise _stale()
        return


# ---- edits --------------------------------------------------------------------------------------

def schedule_shown(job: dict[str, Any]) -> str:
    """The schedule as an edit card lists it: a one-shot by its instant in the profile's clock."""
    schedule = job.get("schedule") or {}
    if schedule.get("kind") == "once" and schedule.get("run_at"):
        run_at = cron_jobs._parse_aware(schedule["run_at"])
        if run_at is not None:
            return f"once, {_local(run_at.isoformat(), '%a %b %d %H:%M:%S %Z' if run_at.second else '%a %b %d %H:%M %Z')}"
    return job.get("schedule_display") or ""


def schedule_key(schedule: Any) -> tuple:
    """What a schedule means, not how it reads: "every 1d" equals "every 24h"."""
    schedule = schedule if isinstance(schedule, dict) else {}
    run_at = cron_jobs._parse_aware(schedule["run_at"]) if schedule.get("run_at") else None
    return (schedule.get("kind"), schedule.get("minutes"), schedule.get("expr"),
            run_at.timestamp() if run_at is not None else None)


# Fields a "Change this job?" card lists, old -> new: every field that changes when the job runs,
# what runs, or who sees it. Cosmetic ones (name, the response wrapper) are not asked.
EDIT_CARD_FIELDS = (
    ("prompt", "prompt", lambda j: j.get("prompt") or ""),
    ("no_agent", "what runs", lambda j: "script only" if j.get("no_agent") else "agent task"),
    ("skills", "skills", lambda j: ", ".join(j.get("skills") or [])),
    ("context_from", "reads output of", lambda j: ", ".join(j.get("context_from") or [])),
    ("schedule", "schedule", schedule_shown),
    ("timezone", "timezone", lambda j: j.get("timezone") or "profile default"),
    ("grace_minutes", "catch-up window (minutes)", lambda j: "" if j.get("grace_minutes") is None
     else str(j["grace_minutes"])),
    ("catch_up", "catch up missed runs", lambda j: "" if j.get("catch_up") is None else str(j["catch_up"])),
    ("repeat", "runs", lambda j: str((j.get("repeat") or {}).get("times") or "forever")),
    ("deliver", "delivers to", lambda j: delivery_shown(j, "deliver")),
    ("failure_deliver", "failure notices to", lambda j: delivery_shown(j, "failure_deliver")),
    ("attach_to_session", "copied into the chat's history", lambda j: "" if j.get("attach_to_session") is None
     else str(j["attach_to_session"])),
    ("monitor", "monitor", lambda j: j.get("monitor_script") or j.get("monitor_url") or ""),
    ("script", "script", lambda j: j.get("script") or ""),
    # Exact names, not _toolsets_shown's words: a change between two read-only sets must still ask.
    ("enabled_toolsets", "tools", lambda j: "" if j.get("enabled_toolsets") is None
     else ", ".join(sorted(j["enabled_toolsets"])) or "none"),
    ("workdir", "workdir", lambda j: j.get("workdir") or ""),
    ("model", "model", lambda j: "/".join(p for p in (j.get("provider"), j.get("model")) if p)),
    ("state", "state", lambda j: "paused" if cron_jobs.effective_job_state(j) == "paused" else "active"),
)


def _edit_fingerprint(job: dict[str, Any]) -> tuple:
    """What an edit card was built from and the user can change while it waits. Run bookkeeping
    (completed count, next run) is left out: a run that finishes meanwhile is kept."""
    return (*(show(job) for _key, _label, show in EDIT_CARD_FIELDS), schedule_key(job.get("schedule")),
            bool(job.get("enabled", True)))


def _ran_since(job: dict[str, Any], current: dict[str, Any]) -> bool:
    """A run finished, or one was queued ("run now" sets next_run_at and manual_run_at), while the card
    waited: the save's own time stands, so neither is undone by the card's older preview."""
    return any(current.get(k) != job.get(k) for k in ("last_run_at", "next_run_at", "manual_run_at")) \
        or (current.get("repeat") or {}).get("completed") != (job.get("repeat") or {}).get("completed")


def save_edit(job: dict[str, Any], updates: dict[str, Any], *, asked: bool, apply=None,
              shown_next_run: Optional[str] = None):
    """Save an edit unless the job is gone or (``asked``) changed since it was read: ``(saved job, None)``
    or ``(None, why nothing was saved)``. ``apply(job_id)`` replaces ``update_job`` (resume). Caller
    holds the jobs lock.

    ``shown_next_run`` is the first run the card previewed: the save keeps it, so the job does what the
    user approved, unless that time has passed while the card waited or a run finished meanwhile; then
    the save's own recomputation stands (it is what keeps a mid-wait run's bookkeeping)."""
    current = cron_jobs.get_job(job["id"])
    if current is None:
        return None, "That job was removed before this change was saved; nothing was saved."
    if asked and _edit_fingerprint(current) != _edit_fingerprint(job):
        return None, ("That job was changed while this card waited (paused, resumed or edited elsewhere); "
                      "nothing was saved. Look at the job again before offering the change.")
    saved = apply(job["id"]) if apply else cron_jobs.update_job(job["id"], updates)
    if (saved is not None and shown_next_run and saved.get("next_run_at") != shown_next_run
            and not _passed_while_waiting(shown_next_run) and not _ran_since(job, current)
            and cron_jobs.effective_job_state(saved) != "paused"):
        saved = cron_jobs.update_job(job["id"], {"next_run_at": shown_next_run})
    return saved, None


def approve_job_edit(job: dict[str, Any], after: dict[str, Any], updates: dict[str, Any]) -> Optional[str]:
    """Show a model-initiated update (or resume) on a "Change this job?" card before it is saved: each
    changed field as old -> new, from the merged record that would be stored. Returns the next run the
    card previewed (None when no card showed one), for ``save_edit`` to keep. Raises
    ``ScheduleDeclined`` when the user does not approve, or when a one-shot's new time passed while the
    card waited (a decline, never an error after consent)."""
    changes = [f"{label}: {show(job) or '(none)'} -> {show(after) or '(none)'}"
               for _key, label, show in EDIT_CARD_FIELDS if show(job) != show(after)]
    done = (job.get("repeat") or {}).get("completed") or 0
    if "repeat" in updates and done:  # "runs: 5 -> 2" with 3 done leaves none: say so
        changes.append(f"{done} runs already done")
    if not changes:
        return None  # only fields the card does not list (name, response wrapper): nothing new to consent to
    previewed = after.get("next_run_at") if cron_jobs.effective_job_state(after) != "paused" else None
    if previewed:
        changes.append(f"next run {_local(previewed)}")
    name = job.get("name") or job["id"]
    moved_once = bool({"schedule", "state", "enabled"} & set(updates)) and (after.get("schedule") or {}).get("kind") == "once"
    # Its own key, never persisted (once_only): an "Always allow new jobs" grant does not cover an edit.
    shown = ask_card(action="update", name=name, kind="schedule_edit", once_only=True, pattern_key=_EDIT_KEY,
                     description=f"Change \"{name}\": " + "; ".join(changes) + f"\n{_why(turn_user_request())}"
                                 + (_answer_by(after.get("next_run_at")) if moved_once else ""),
                     display_target=f"<cronjob_manage> (change \"{name}\")")
    if shown is not None and moved_once and _passed_while_waiting(after.get("next_run_at")):
        raise _declined("The change card was answered after the new run time it showed had passed; nothing "
                        "was saved. Offer the change again with a later time if it is still wanted.")
    return previewed if shown is not None else None


def merged_edit(job: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    return cron_jobs.merge_job_update(copy.deepcopy(job), copy.deepcopy(updates))
