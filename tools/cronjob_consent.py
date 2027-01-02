"""Consent for model-made scheduled jobs: which tier a job is in, and the card or review it gets.

Tiers are computed here from the job exactly as it will be saved and from where the request came
from, never from the model's say-so:

- ``asked`` (T1): the person's own message this turn asked for it, and the job can only message them
  (delivers to their own chat, Inbox or home channel; no script; read-only toolsets). The guardian in
  ``approval.smart`` reviews the message against the job; on APPROVE it saves without a card and the
  tool result carries one confirmation line with the undo command. Any other verdict asks on a card,
  and so does a turn the person has since steered (the review cannot see what they added).
- ``proposed`` (T2): notify-only, but nobody asked (or the review did not approve). Every such job
  proposed in one turn shares ONE card, with a per-job include list.
- ``outward`` (T3): it can act outside the person's own chat (posts elsewhere, runs a script,
  write-capable or MCP toolsets). Its own card every time; "Always allow new jobs" never covers it.

Edits always ask ("Change this job?"), and so does resuming a paused job. Where nobody can answer a
card (cron runs, ``-q``, kanban workers, unattended platforms) jobs save as they always did.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

from pathlib import Path

from agent.subagent_lifecycle import get_active_subagent_parent
from approval import context as approval_context, gate, schedule_card, smart
from cron import jobs as cron_jobs
from cron.jobs_normalize import TOOLSETS_DEFAULTED
from cron.missed_runs import job_catches_up
from cron.routine_offer import offering
from cron.suggestions import suggestion_policy
from hermes_cli.config import load_config_readonly
from hermes_constants import get_hermes_home
from hermes_time import now as hermes_now
from tools import cronjob_turn_proposals as turn_proposals
from tools.registry import tool_error
from tools.toolsets import enabled_mcp_server_names, resolve_toolset, toolsets_within_platform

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
    """A model-initiated create or update the user did not approve; ``args[0]`` is the tool result, ``outcome``
    what became of its card: the gate's word, or ``dismissed`` when the user wrote instead of answering."""
    outcome = ""


def _declined(message: str, **extra) -> ScheduleDeclined:
    return ScheduleDeclined(tool_error(message, success=False, declined=True, **extra))


# ---- what the card says -------------------------------------------------------------------------

def _local(iso: str, fmt: str = "%a %b %d %H:%M %Z") -> str:
    return datetime.fromisoformat(iso).astimezone(hermes_now().tzinfo).strftime(fmt)


_WEEKDAYS = {"*": "day", "1-5": "weekday", **dict(zip("01234567", ("Sunday", "Monday", "Tuesday", "Wednesday", "Thursday",
                                                                    "Friday", "Saturday", "Sunday")))}


def _schedule_words(job: dict[str, Any]) -> str:
    """The schedule as the card says it: a cron line that is one plain cadence in words, any other as written."""
    shown = str(job.get("schedule_display") or "")
    minute, hour, *days = parts if len(parts := shown.split()) == 5 else ("", "")
    if days[:2] != ["*", "*"] or days[2] not in _WEEKDAYS:
        return shown
    if (minute, hour, days[2]) == ("*", "*", "*"):
        return "every minute"
    if minute.isdigit() and hour.isdigit():
        return f"every {_WEEKDAYS[days[2]]} at {int(hour):02d}:{int(minute):02d}"
    return shown


def approval_when(job: dict[str, Any]) -> str:
    """When the saved job will actually run: a one-shot's own instant, else the schedule's wording (with
    its pinned zone) plus the first run, both in the profile's clock with the zone named."""
    schedule = job.get("schedule") or {}
    if not job.get("enabled", True):
        return f"{_schedule_words(job)}, created paused: it will not run until resumed"
    if schedule.get("kind") == "once" and job.get("next_run_at"):
        return f"once, {_local(job['next_run_at'])}"
    zone = f" {job['timezone']}" if job.get("timezone") else ""
    first = f", first run {_local(job['next_run_at'])}" if job.get("next_run_at") else ""
    return f"{_schedule_words(job)}{zone}{first}{approval_jitter(job)}{approval_ends(job)}"


def approval_jitter(job: dict[str, Any]) -> str:
    """A recurring job's fixed start delay (``jitter_seconds``): a 09:00 reminder may arrive up to an hour
    late, and the card and the review must say so, not show 09:00."""
    seconds = int(job.get("jitter_seconds") or 0)
    if seconds <= 0:
        return ""
    # Exact, never rounded: 61 s and 119 s must read differently, or an edit between them shows no change.
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    amount = " ".join(f"{n}{unit}" for n, unit in ((hours, "h"), (minutes, "m"), (secs, "s")) if n)
    return f", each run starts up to {amount} late"


_ENDS_WALK_LIMIT = 1000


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


_PREVIEW_BYTES = 16 * 1024


def _script_path(script: str) -> Path:
    path = Path(script).expanduser()
    return path if path.is_absolute() else get_hermes_home() / "scripts" / path


def scripts_seen(job: dict[str, Any]) -> tuple:
    """Which code the job would run, by content: ``(key, path, sha256 or None)`` for its script and monitor
    script. Taken when a card is rendered and taken again at save; a file replaced while the card waited
    (``print(1)`` shown, ``print(2)`` saved) is a different job from the one approved."""
    seen = []
    for key in ("script", "monitor_script"):
        if not job.get(key):
            continue
        try:  # streamed: a large file is hashed in chunks, never held whole
            path = _script_path(job[key])
            with path.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
        except (OSError, ValueError):
            path, digest = job[key], None
        seen.append((key, str(path), digest))
    return tuple(seen)


SCRIPT_CHANGED = ("A script this job runs was changed after its card was shown; nothing was saved. Offer it "
                  "again so the user sees the code it would run now.")


WORKDIR_MOVED = ("The folder this job would run in was removed or replaced after its card was shown; nothing was "
                 "saved. Offer it again so the user sees where it would run now.")


def folder_seen(job: dict[str, Any]) -> Optional[str]:
    """The folder the job would run in now, links followed; None when it names none or that one is gone."""
    try:
        return cron_jobs._normalize_workdir(job.get("workdir"))
    except ValueError:
        return None


def changed_since_card(job: dict[str, Any], scripts: tuple, folder: Optional[str]) -> Optional[str]:
    """Why an answered card no longer covers *job*: its code (``scripts_seen``) or the folder it runs in
    (``folder_seen``) is not what it was when the card was drawn. None when both still are."""
    if scripts_seen(job) != scripts:
        return SCRIPT_CHANGED
    return WORKDIR_MOVED if folder_seen(job) != folder else None


def _require_as_shown(job: dict[str, Any], scripts: tuple) -> None:
    """A new job's card names its resolved ``workdir``: the save needs that very folder, and the same code."""
    if changed := changed_since_card(job, scripts, job.get("workdir") or None):
        raise _declined(changed)


def _script_shown(job: dict[str, Any], key: str = "script") -> str:
    """The script a job runs, with its first lines when it can be read: a card never hides code."""
    script = job.get(key) or ""
    try:  # a bounded read: a huge monitor file costs a preview, never its whole size in memory
        with _script_path(script).open("rb") as handle:
            head = handle.read(_PREVIEW_BYTES + 1)
    except (OSError, ValueError):
        return f"script {script}"
    lines = head[:_PREVIEW_BYTES].decode("utf-8-sig", errors="replace").splitlines()
    more = len(lines) > 40 or len(head) > _PREVIEW_BYTES
    body = "\n".join(lines[:40]) + ("\n... (the file continues; read it before allowing)" if more else "")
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
    # An explicit [] runs with no tools at all, MCP servers included (the scheduler skips the MCP merge).
    return ToolReach(False, names, tuple(sorted(set(names) - set(READ_ONLY_TOOLSETS))),
                     tuple(sorted(set(names) & servers)), bool(toolsets) and _NO_MCP not in toolsets and bool(servers))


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


def _read_only_default() -> list[str]:
    """The read-only toolsets ``platform_toolsets.cron`` allows, never more than an unpinned job would get;
    none left = no tools."""
    names = toolsets_within_platform(READ_ONLY_TOOLSETS, load_config_readonly(), "cron")
    return [*names, _NO_MCP] if names else []


def pin_notify_only(job: dict[str, Any]) -> None:
    """A model job that set no toolsets and only messages the user runs with the read-only toolsets cron is
    configured for, so its tier is true of the job that is saved (unpinned, it would get every cron toolset).
    Marked as a default, so each run also follows a later narrowing of cron's toolsets."""
    if job.get("enabled_toolsets") is None:
        probe = {**job, "enabled_toolsets": _read_only_default()}
        if not outward_reasons(probe):
            job["enabled_toolsets"] = probe["enabled_toolsets"]
            job[TOOLSETS_DEFAULTED] = True


# ---- the scheduling session's own toolset pick --------------------------------------------------

def session_toolset_pick() -> Optional[tuple[str, ...]]:
    """The toolsets of the session making this call, when its launch named them (``hermes chat
    --toolsets ...``); None for a session on the profile's own selection, a kanban worker, a
    messaging turn and a cron run, which set no limit. The frozen launch policy answers, as it
    does for the turn's tools, so nothing the model sends can change it."""
    from gateway.session_policy import active_policy  # health: allow PLC0415 -- the gateway package loads on first use
    policy = active_policy()
    if policy is None or "toolsets" not in json.loads(policy.request_json):
        return None
    return tuple(policy.toolsets)


def _session_has(name: str, pick: tuple[str, ...]) -> bool:
    """Whether a session that picked *pick* holds every tool of toolset *name* (compared by tool, so
    a bundle covers its parts); a name with no tools here counts only when the pick names it."""
    if name in pick:
        return True
    tools = set(resolve_toolset(name))
    return bool(tools) and tools <= {tool for held in pick for tool in resolve_toolset(held)}


def session_holds(name: str) -> bool:
    """Whether the calling session may give a job toolset *name*: always, unless it picked its own."""
    pick = session_toolset_pick()
    return pick is None or _session_has(name, pick)


def named_toolsets_for_session(names: list[str]) -> tuple[list[str], Optional[str]]:
    """``(toolsets to save, refusal)`` for toolsets a model named on create or update. A session
    that picked its toolsets cannot schedule a job with more: a name beyond the pick is refused, and
    MCP servers the list does not name stay out (``no_mcp``), where a list otherwise gets them all."""
    pick = session_toolset_pick()
    if pick is None:
        return names, None
    beyond = [str(n) for n in names if n != _NO_MCP and not (isinstance(n, str) and _session_has(n, pick))]
    if beyond:
        return names, (
            f"This session was started with its own toolset list ({', '.join(sorted(pick)) or 'none'}), and a "
            f"job it schedules cannot use more than that: {', '.join(beyond)}. Name only toolsets from "
            "the session's list, or tell the user to create the job themselves (`hermes cron create`).")
    return (names if not names or _NO_MCP in names else [*names, _NO_MCP]), None


def limit_unnamed_toolsets_to_session(job: dict[str, Any]) -> None:
    """A new job whose toolsets nobody named, from a session that picked its own: the read-only default
    keeps the names the session holds, and "every cron toolset" becomes the session's own, as far as
    cron's selection allows them. Either list is marked as a default, so a run still follows a later
    narrowing of cron's toolsets, as the unnamed job did; such a list holds no MCP server (a run drops
    them from it). Without a pick the job is left as it is."""
    pick = session_toolset_pick()
    if pick is None:
        return
    if job.get("enabled_toolsets") is None:
        config = load_config_readonly()
        servers = enabled_mcp_server_names(config)
        names = [n for n in toolsets_within_platform(sorted(pick), config, "cron") if n not in servers]
        job[TOOLSETS_DEFAULTED] = True
    elif job.get(TOOLSETS_DEFAULTED):
        names = [n for n in job["enabled_toolsets"] if n != _NO_MCP and _session_has(n, pick)]
    else:
        return
    job["enabled_toolsets"] = [*names, _NO_MCP] if names else []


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


def turn_user_steered() -> bool:
    """Whether the person added words after ``turn_user_request`` (a steer or redirect this turn). They may
    take the ask back, and the review never sees them, so it cannot vouch for the ask: the card asks."""
    return getattr(get_active_subagent_parent(), "_turn_user_steered", False) is True


def why_offered(reach: list[str]) -> str:
    """The card lines of a job Hermes offers after a finished task: why, and what it can do beyond messaging."""
    return "Why: you just had this done once; Hermes can repeat it for you" + (f"\nNote: {'; '.join(reach)}" if reach else "")


def _why(request: Optional[str]) -> str:
    if not request:
        return "Why: Hermes suggested it; you did not ask for a job this turn"
    quoted = " ".join(request.split())
    return f"Why: you said \"{quoted[:157] + '...' if len(quoted) > 160 else quoted}\""


def proactive_enabled() -> bool:
    """``cron.proactive`` (default on): whether the model is told to propose jobs on its own. Off or an
    unreadable value both mean no, the same answer the suggestion store gives (``suggestion_policy``)."""
    return suggestion_policy() == "on"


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
        # Withdrawn before anyone answered (nobody in the chat could): not the user's refusal.
        "cancelled": "Nobody could answer the schedule card (nobody is in this chat to approve it right now); nothing "
                     "was saved. Do not retry it: say what you would schedule, and the user can ask for it.",
    }.get(result.get("outcome"), "The schedule card was not approved; nothing was saved. Do not retry it.")
    outcome = str(result.get("outcome") or "")
    if outcome == "cancelled" and schedule_card.DISMISSED_BY_INPUT in str(result.get("message") or ""):
        outcome = "dismissed"
        message = ("The user sent a new message instead of answering the schedule card, so it was dismissed and "
                   "nothing was saved. Do not retry it; offer it again only if they ask.")
    elif outcome == "cancelled" and schedule_card.INPUT_CAME_FIRST in str(result.get("message") or ""):
        # Not "dismissed": nobody saw it, so an offer is not counted or remembered as turned down.
        message = ("The user's next message was already waiting when the schedule card opened, so it was withdrawn "
                   "and nothing was saved. Do not retry it; offer it again only if they ask.")
    deny_reason = result.get("deny_reason")
    if deny_reason:  # ``/deny <reason>``: the user's own words, so the model can adapt instead of guessing
        message += f' Reason given by the user: "{deny_reason}".'
    declined = _declined(message, **({"notify_failed": True} if outcome == "notify_failed" else {}),
                         **({"deny_reason": deny_reason} if deny_reason else {}),
                         **({"user_summary": result["user_summary"]} if result.get("user_summary") else {}))
    declined.outcome = outcome
    raise declined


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


class ScheduleDeferred(ScheduleDeclined):
    """A proposed create kept for the turn-end card (``tools/cronjob_turn_proposals.py``); ``args[0]`` is
    its tool result. Nothing is saved now."""


# ---- the create hook ----------------------------------------------------------------------------

class NewJobConsent:
    """``create_job``'s ``approve`` hook for a model-initiated create: sees the finished, validated
    record, picks its tier, and asks (or reviews) before it is saved. ``notice`` is the one line the
    model relays when a job saved without a card."""

    def __init__(self, args: dict[str, Any]):
        self.args = args
        self.notice: Optional[str] = None
        self.tier: Optional[str] = None

    def __call__(self, job: dict[str, Any]) -> None:
        pin_notify_only(job)
        limit_unnamed_toolsets_to_session(job)
        # A job the user kept on the turn-end card is saved as that card showed it (run time, toolsets);
        # if it can now act outward (an MCP server took a read-only toolset's name meanwhile) it still asks.
        if (shown := turn_proposals.replaying()) is not None:
            turn_proposals.keep_shown_run(job, shown)
            if shown.get(TOOLSETS_DEFAULTED):  # a rebuilt job can miss the pin whose list was just restored
                job[TOOLSETS_DEFAULTED] = True
            # The code its card showed, by content (taken when the turn-end card was drawn).
            _require_as_shown(job, shown.get(turn_proposals.SCRIPTS_SEEN, ()))
        outward = outward_reasons(job)
        if offering():  # Hermes' own offer after a finished task: one card, after the reply, whatever it reaches
            self.tier = "proposed"
            if _skip_reason(CREATE_KEY) or not turn_proposals.defer(self.args, job):
                raise _declined("Nobody could answer the card; nothing was saved.")
            raise ScheduleDeferred(turn_proposals.proposed_result(job))
        if shown is not None and shown.get(turn_proposals.OFFER) and outward == shown.get(turn_proposals.REACH):
            return None  # its card already said what it can reach
        request = turn_user_request() if shown is None else shown.get(turn_proposals.REQUEST)
        if outward:
            self.tier = "outward"
            return self._own_card(job, request, outward)
        if shown is not None:
            return None
        if request and not job.get("model") and not turn_user_steered() and not _skip_reason(CREATE_KEY):
            # Read again after the review: the user can write while it runs.
            if smart.smart_job_review(request, _summary(job)) == "approve" and not turn_user_steered():
                self.tier, self.notice = "asked", undo_line(job)
                return None
        self.tier = "proposed"
        if not _skip_reason(CREATE_KEY):
            _refuse_unwatched("create", job["name"])
        if not _skip_reason(CREATE_KEY) and turn_proposals.defer(self.args, job):
            raise ScheduleDeferred(turn_proposals.proposed_result(job))
        return self._proposal_card(job, request)

    def _own_card(self, job: dict[str, Any], request: Optional[str], outward: list[str]) -> None:
        seen = scripts_seen(job)
        shown = ask_card(action="create", name=job["name"], once_only=True, pattern_key=_OUTWARD_KEY,
                         description=f"Schedule {_summary(job)}\n{_why(request)}\nAsks every time: {'; '.join(outward)}"
                                     f"{_answer_by(job.get('next_run_at'))}",
                         display_target=f"<cronjob_manage> (schedule \"{job['name']}\")")
        if shown is not None and _passed_while_waiting(job.get("next_run_at")):
            raise _stale()
        if shown is not None:
            _require_as_shown(job, seen)

    def _proposal_card(self, job: dict[str, Any], request: Optional[str]) -> None:
        """A proposed job outside a turn (no turn-end card to join): its own card, now."""
        if reason := _skip_reason(CREATE_KEY):  # granted, or nobody can answer: saves as before
            logger.info("cronjob create %r saved without a card: %s", job["name"], reason)
            if gate.is_approved(gate.get_current_session_key(), CREATE_KEY):
                self.notice = undo_line(job)
            return
        seen = scripts_seen(job)
        result = ask_card(action="create", name=job["name"],
                          description=f"Schedule {_summary(job)}\n{_why(request)}{_answer_by(job.get('next_run_at'))}",
                          display_target=f"<cronjob_manage> (schedule \"{job['name']}\")")
        if result is not None and _passed_while_waiting(job.get("next_run_at")):
            raise _stale()
        if result is not None:
            _require_as_shown(job, seen)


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
    ("jitter_seconds", "start delay", lambda j: approval_jitter(j).removeprefix(", ") or "none"),
    ("grace_minutes", "catch-up window (minutes)", lambda j: "" if j.get("grace_minutes") is None
     else str(j["grace_minutes"])),
    ("catch_up", "catch up missed runs", lambda j: "" if j.get("catch_up") is None else str(j["catch_up"])),
    ("repeat", "runs", lambda j: str((j.get("repeat") or {}).get("times") or "forever")),
    ("deliver", "delivers to", lambda j: delivery_shown(j, "deliver")),
    ("failure_deliver", "failure notices to", lambda j: delivery_shown(j, "failure_deliver")),
    ("attach_to_session", "copied into the chat's history", lambda j: "" if j.get("attach_to_session") is None
     else str(j["attach_to_session"])),
    # The code itself, as the create card shows it: an edit adding check.py must not show only its name.
    ("monitor", "monitor", lambda j: _script_shown(j, "monitor_script") if j.get("monitor_script")
     else j.get("monitor_url") or ""),
    ("script", "script", lambda j: _script_shown(j) if j.get("script") else ""),
    # Exact names, not _toolsets_shown's words: a change between two read-only sets must still ask.
    ("enabled_toolsets", "tools", lambda j: "" if j.get("enabled_toolsets") is None
     else ", ".join(sorted(j["enabled_toolsets"])) or "none"),
    ("workdir", "workdir", lambda j: j.get("workdir") or ""),
    ("model", "model", lambda j: "/".join(p for p in (j.get("provider"), j.get("model")) if p)),
    ("state", "state", lambda j: "paused" if cron_jobs.effective_job_state(j) == "paused" else "active"),
)


# Fields compared by their exact saved value as well as by how the card shows them: two values that
# render alike (a rounding, a truncation) are still a change the user must see and approve.
_EXACT_FIELDS = {"jitter_seconds": lambda j: int(j.get("jitter_seconds") or 0)}


_FINGERPRINT_BY_PATH = {"script": lambda j: j.get("script") or "",
                        "monitor": lambda j: (j.get("monitor_script") or "", j.get("monitor_url") or "")}


def _edit_changed(key: str, show, job: dict[str, Any], after: dict[str, Any]) -> bool:
    exact = _EXACT_FIELDS.get(key)
    return show(job) != show(after) or (exact is not None and exact(job) != exact(after))


def _edit_fingerprint(job: dict[str, Any]) -> tuple:
    """What an edit card was built from and the user can change while it waits. Run bookkeeping
    (completed count, next run) is left out: a run that finishes meanwhile is kept."""
    # Script fields by path, not by their code preview: no file is read under the jobs lock (the code
    # itself is checked by content, ``shown_inputs``).
    return (*(_FINGERPRINT_BY_PATH.get(key, show)(job) for key, _label, show in EDIT_CARD_FIELDS),
            *(f(job) for f in _EXACT_FIELDS.values()),
            schedule_key(job.get("schedule")), bool(job.get("enabled", True)))


def _ran_since(job: dict[str, Any], current: dict[str, Any]) -> bool:
    """A run finished, or one was queued ("run now" sets next_run_at and manual_run_at), while the card
    waited: the save's own time stands, so neither is undone by the card's older preview."""
    return any(current.get(k) != job.get(k) for k in ("last_run_at", "next_run_at", "manual_run_at")) \
        or (current.get("repeat") or {}).get("completed") != (job.get("repeat") or {}).get("completed")


def save_edit(job: dict[str, Any], updates: dict[str, Any], *, asked: bool, resume: bool = False,
              shown_next_run: Optional[str] = None, shown_inputs: Optional[tuple] = None):
    """Save an edit unless the job is gone or (``asked``) changed since it was read: ``(saved job, None)``
    or ``(None, why nothing was saved)``. ``resume`` resumes the job instead of applying
    *updates*. Caller holds the jobs lock.

    ``shown_next_run`` is the first run the card previewed: the save keeps it, so the job does what the
    user approved, unless that time has passed while the card waited or a run finished meanwhile; then
    the save's own recomputation stands (it is what keeps a mid-wait run's bookkeeping)."""
    current = cron_jobs.get_job(job["id"])
    if current is None:
        return None, "That job was removed before this change was saved; nothing was saved."
    if asked and _edit_fingerprint(current) != _edit_fingerprint(job):
        return None, ("That job was changed while this card waited (paused, resumed or edited elsewhere); "
                      "nothing was saved. Look at the job again before offering the change.")
    # The code the card showed, by content, and the folder, against what the saved job would use now: never two
    # re-renders of the same (possibly replaced) file. Before a merge, which raises on a missing folder.
    if shown_inputs is not None and (changed := changed_since_card({**current, **updates}, *shown_inputs)):
        return None, changed
    if shown_next_run and (_passed_while_waiting(shown_next_run) or _ran_since(job, current)):
        shown_next_run = None
    if resume:
        return cron_jobs.resume_job(job["id"], next_run_at=shown_next_run), None
    # One write: a recomputed time must never reach disk, not even until a second write corrects it.
    return cron_jobs.update_job(job["id"], updates, shown_next_run=shown_next_run), None


@dataclass(frozen=True)
class ResumePreview:
    """What resuming a paused job does, in its card's words."""
    after: dict[str, Any]  # the job as it would be stored
    next_run: Optional[str] = None  # the card's words when the stored run time has already passed
    answer_by: Optional[str] = None  # an overdue one-shot: an answer after this instant resumes nothing


def preview_resume(job: dict[str, Any]) -> ResumePreview:
    """Word the resume ``cron_jobs.plan_resume`` plans. Raises its ``ValueError`` for an expired one-shot."""
    after = merged_edit(job, cron_jobs.plan_resume(job))
    schedule, now = after["schedule"], cron_jobs._hermes_now()
    due = cron_jobs._parse_aware(after["next_run_at"]) if after.get("next_run_at") else None
    if due is None or not cron_jobs._instant_at_or_before(due, now):
        return ResumePreview(after)
    missed = _local(due.isoformat())
    if schedule.get("kind") == "once":
        last = cron_jobs._seconds_after(due, cron_jobs.ONESHOT_GRACE_SECONDS).isoformat()
        return ResumePreview(after, f"next run right away: its time, {missed}, has just passed (answer "
                                    f"before {_local(last, '%H:%M:%S %Z')}, or nothing is saved)", last)
    if job.get("manual_run_at") == after["next_run_at"] or job_catches_up(job):
        return ResumePreview(after, f"next run right away, once, for the run missed at {missed}")
    grace = cron_jobs._compute_grace_seconds(schedule, job.get("grace_minutes"))
    if cron_jobs._elapsed_seconds(now, due) > grace:
        following = cron_jobs.compute_next_run(schedule, timezone=job.get("timezone"))
        return ResumePreview(after, f"the run missed at {missed} is skipped"
                                    + (f", next run {_local(following)}" if following else ""))
    last = cron_jobs._seconds_after(due, grace).isoformat()
    return ResumePreview(after, f"next run right away, for the run missed at {missed} (skipped if you answer after "
                                f"{_local(last, '%H:%M:%S %Z')})")


def approve_job_edit(job: dict[str, Any], after: dict[str, Any], updates: dict[str, Any], *,
                     resume: Optional[ResumePreview] = None) -> tuple:
    """Show a model-initiated update (or resume) on a "Change this job?" card before it is saved: each
    changed field as old -> new, from the merged record that would be stored. Returns the next run the
    card previewed (None when no card showed one) and the code and folder the job had then (the arguments
    of ``changed_since_card``; None with no card), for ``save_edit`` to keep and re-check. ``resume`` words
    a run that is already overdue. Raises ``ScheduleDeclined`` when the user does not approve, or when a one-shot's new time passed while the
    card waited (a decline, never an error after consent)."""
    changes = [f"{label}: {show(job) or '(none)'} -> {show(after) or '(none)'}"
               for key, label, show in EDIT_CARD_FIELDS if _edit_changed(key, show, job, after)]
    done = (job.get("repeat") or {}).get("completed") or 0
    if "repeat" in updates and done:  # "runs: 5 -> 2" with 3 done leaves none: say so
        changes.append(f"{done} runs already done")
    if not changes:
        return None, None  # only fields the card does not list (name, response wrapper): nothing to consent to
    # Read with the card: the code it shows is the code that may be saved. A folder already gone or moved before
    # the card does not block an unrelated edit; one that changes while the card waits does.
    seen = (scripts_seen(after), after.get("workdir") or None if "workdir" in updates else folder_seen(after))
    previewed = after.get("next_run_at") if cron_jobs.effective_job_state(after) != "paused" else None
    if previewed:
        changes.append(resume.next_run if resume and resume.next_run else f"next run {_local(previewed)}")
    answer_by = resume.answer_by if resume else None
    name = job.get("name") or job["id"]
    moved_once = bool({"schedule", "state", "enabled"} & set(updates)) and (after.get("schedule") or {}).get("kind") == "once"
    # Its own key, never persisted (once_only): an "Always allow new jobs" grant does not cover an edit.
    shown = ask_card(action="update", name=name, kind="schedule_edit", once_only=True, pattern_key=_EDIT_KEY,
                     description=f"Change \"{name}\": " + "; ".join(changes) + f"\n{_why(turn_user_request())}"
                                 + (_answer_by(after.get("next_run_at")) if moved_once and not answer_by else ""),
                     display_target=f"<cronjob_manage> (change \"{name}\")")
    if shown is not None and moved_once and _passed_while_waiting(answer_by or after.get("next_run_at")):
        raise _declined("The change card was answered after the new run time it showed had passed; nothing "
                        "was saved. Offer the change again with a later time if it is still wanted.")
    if shown is not None and (changed := changed_since_card(after, *seen)):
        raise _declined(changed)
    return (previewed, seen) if shown is not None else (None, None)


def merged_edit(job: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    return cron_jobs.merge_job_update(copy.deepcopy(job), copy.deepcopy(updates))


def updates_as_shown(updates: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """*updates* with ``pinned`` and ``workdir`` replaced by what they resolved to in *after*, the record the
    card was built from: resolved again at save, they follow a main model or a link changed while it waited."""
    resolved = {key: value for key, value in updates.items() if key != "pinned"}
    if "pinned" in updates:
        resolved.update(model=after.get("model"), provider=after.get("provider"))
    if "workdir" in updates:
        resolved["workdir"] = after.get("workdir")
    return resolved
