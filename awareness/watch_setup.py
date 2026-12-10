"""Turning watching on for any connected app: the plain-language approval card, then the watch.

``propose`` finds the watcher for the account: the built-in one (Gmail, Calendar, Slack, or an MCP
server exposing their tools), else the one Hermes wrote earlier and the user approved (re-read once
so the card shows what it sees today), else a new one from the authoring turn
(``awareness.authoring``). ``card`` words it for the user: which app and what, every 5 minutes,
read-only, the tool it calls, and the first items it found. Nothing is stored until ``approve``:
the spec (read-only checked again), consent and the watcher job, as turning a built-in watch on
does. A deny saves nothing.

Callers ask through the existing approval prompt (``approval.prompt.request_elicitation_consent``,
the card every surface renders) or, for ``hermes connectors watch`` on a terminal, a y/N question.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

from awareness.authoring import Authored, AuthoringFailed, author_spec
from awareness.consent import WatchAccount
from awareness.pull import WatcherBroken, builtin_watcher, preview
from awareness.watch_jobs import WATCH_SCHEDULE, start_watching
from awareness.watch_specs import SpecError, SpecRefused, WatchSpec, load_spec, save_spec

__all__ = ["Card", "Proposal", "SetupFailed", "approve", "card", "propose", "setup_from_chat"]

# What a built-in watcher reads, in the card's words ("Hermes will check your Gmail <what> ...").
_BUILTIN_WHAT = {"gmail": "new mail in your inbox", "googlecalendar": "calendar changes for the next two weeks",
                 "slack": "direct messages and mentions"}


class SetupFailed(Exception):
    """No watcher could be found or written for the account; the message says why, for the user."""


@dataclass(frozen=True)
class Proposal:
    account: WatchAccount
    what: str
    tool: str
    args: Mapping[str, Any]
    found: int
    sample: tuple[Mapping[str, str], ...]
    spec: Optional[WatchSpec] = None  # None: a built-in watcher
    authored_now: bool = False
    cost_usd: float = 0.0


@dataclass(frozen=True)
class Card:
    title: str
    message: str
    description: str


def _app_name(account: WatchAccount, *, owned: bool = False) -> str:
    """``Linear`` / ``Gmail (work)`` / ``the issues server``; ``owned``: ``your Linear``."""
    from tools.tool_labels import app_title

    if account.mcp_server:
        return f"the {account.mcp_server} server"
    name = app_title(str(account.app))
    name = f"{name} ({account.account})" if account.account else name
    return f"your {name}" if owned else name


def _from_spec(account: WatchAccount, spec: WatchSpec, *, authored: Optional[Authored] = None) -> Proposal:
    found = authored if authored is not None else preview(account, spec.definition())
    return Proposal(account=account, what=spec.what, tool=spec.tool, args=dict(spec.raw["list"].get("args") or {}),
                    found=found.found, sample=tuple(found.sample), spec=spec, authored_now=authored is not None,
                    cost_usd=authored.cost_usd if authored is not None else 0.0)


def propose(account: WatchAccount, *,
            run_turn: Optional[Callable[[str, str], dict[str, Any]]] = None) -> Proposal:
    """The watcher to offer for ``account``; :class:`SetupFailed` when there is none."""
    try:
        builtin = builtin_watcher(account)
        if builtin is not None:
            found = preview(account, builtin)
            return Proposal(account=account, what=_BUILTIN_WHAT.get(builtin.app, "changes"), tool=builtin.feed.tool,
                            args={}, found=found.found, sample=found.sample)
        stored = load_spec(account.key)
        if stored is not None:
            try:
                return _from_spec(account, stored)
            except WatcherBroken:
                pass  # the app changed since it was approved: write it anew
        return _from_spec(account, (authored := author_spec(account, run_turn=run_turn)).spec, authored=authored)
    except (AuthoringFailed, WatcherBroken) as exc:
        raise SetupFailed(str(exc)) from exc


def _line(item: Mapping[str, str]) -> str:
    title = item.get("title") or item.get("subject") or item.get("text") or "(untitled)"
    extra = [item[k] for k in ("status", "from") if item.get(k)]
    return f"- {title[:90]}" + (f" ({', '.join(e[:40] for e in extra)})" if extra else "")


def card(proposal: Proposal) -> Card:
    """The approval card in plain words. The tool and its arguments are shown as they will be called:
    the 'what' line is Hermes's own description, the call is what actually runs."""
    name = _app_name(proposal.account)
    # The placeholders as the user reads them: the call's own text otherwise, verbatim.
    shown_args = json.dumps(dict(proposal.args), ensure_ascii=False).replace(
        '"{since}"', '<time of the last check>').replace('"{now}"', '<now>')
    lines = [f"Hermes will check {_app_name(proposal.account, owned=True)} for {proposal.what} every 5 minutes. "
             "It can only read: nothing it runs can send, post or change anything.",
             "", f"It calls: {proposal.tool}" + (f" {shown_args}" if proposal.args else "")]
    if proposal.sample:
        lines += ["", f"What it found just now ({len(proposal.sample)} of {proposal.found}):",
                  *(_line(item) for item in proposal.sample)]
    else:
        lines += ["", "It found nothing yet; it will tell you about what changes from now on."]
    lines += ["", "Hermes tells you only about what needs you, within your daily limit and quiet hours."]
    return Card(title=f"Let Hermes watch {name}?", message="\n".join(lines),
                description="Approve to start watching. Deny and nothing is saved.")


def approve(proposal: Proposal) -> dict[str, Any]:
    """Save what the user approved and start watching; the watcher job. A paused watcher (one Hermes
    paused after failing) runs again."""
    from cron.jobs import resume_job

    if proposal.spec is not None:
        save_spec(proposal.account, proposal.spec)
    job, _push = start_watching(proposal.account)
    if job.get("state") == "paused" or not job.get("enabled", True):
        job = resume_job(job["id"]) or job
    return job


def setup_from_chat(account: WatchAccount, ask: Callable[[Card], bool], *,
                    run_turn: Optional[Callable[[str, str], dict[str, Any]]] = None) -> dict[str, Any]:
    """The whole flow for one account: propose, ask, approve. The tool result for the chat."""
    try:
        proposal = propose(account, run_turn=run_turn)
    except SetupFailed as exc:
        return {"watch": account.label, "status": "not_set_up", "reason": str(exc)}
    shown = card(proposal)
    if not ask(shown):
        return {"watch": account.label, "status": "declined",
                "detail": "The user did not approve. Nothing was saved; do not ask again unless they do."}
    try:
        job = approve(proposal)
    except (SpecError, SpecRefused) as exc:
        return {"watch": account.label, "status": "not_set_up", "reason": str(exc)}
    return {"watch": account.label, "status": "watching", "job_id": job["id"], "checks": WATCH_SCHEDULE,
            "what": proposal.what, "stop": f"hermes connectors watch {account.label} off",
            **({"setup_cost_usd": round(proposal.cost_usd, 6)} if proposal.authored_now else {})}
