"""``/research``: draft, edit, approve, cancel and reopen a session's research brief.

One parser for every surface (classic CLI, messaging gateway, TUI/Desktop through ``slash.exec``);
adapters only resolve the session id, print ``output`` and submit ``prompt`` as the next user turn.
Drafting is local text: it never searches, fetches or calls a model, so a brief costs nothing until
the user approves it. Storage and enforcement live in ``tools/research_brief.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Optional

from agent.i18n import t
from tools import research_brief as rb


@dataclass(frozen=True)
class ResearchCommandResult:
    output: str
    prompt: Optional[str] = None  # the approved brief, sent as the next user turn
    error: bool = False


def _label(name: str) -> str:
    return t(f"commands.research.field_{name}")


def render_card(brief: rb.ResearchBrief) -> str:
    """The reviewable card: state line, every field, and the next actions while it is a draft."""
    if brief.status == "draft":
        title = (t("commands.research.title_amending", revision=brief.revision) if brief.revision
                 else t("commands.research.title_draft"))
    else:
        title = t(f"commands.research.title_{brief.status}", revision=brief.revision)
    width = max(len(_label(name)) for name in rb.FIELDS) + 2
    lines = [title] + [f"  {(_label(name) + ':').ljust(width)} {rb.field_value(brief, name)}" for name in rb.FIELDS]
    if brief.status == "draft":
        lines.append(t("commands.research.hint"))
    return "\n".join(lines)


def _show(session_id, brief, _rest):
    return ResearchCommandResult(render_card(brief) if brief else t("commands.research.none"))


def _set(session_id, brief, rest):
    name, _, value = rest.strip().partition(" ")
    if brief is None:
        return ResearchCommandResult(t("commands.research.none"), error=True)
    if not name:
        return ResearchCommandResult(t("commands.research.set_usage", fields=", ".join(rb.FIELDS)), error=True)
    if brief.status == "cancelled":
        return ResearchCommandResult(t("commands.research.reopen_first"), error=True)
    try:
        edited = rb.with_field(brief, name.lower().rstrip(":"), value)
    except ValueError as exc:
        return ResearchCommandResult(t("commands.research.invalid", error=str(exc)), error=True)
    rb.save_brief(session_id, edited)
    return ResearchCommandResult(render_card(edited))


def _approve(session_id, brief, _rest):
    if brief is None or brief.status != "draft":
        state = brief.status if brief else "missing"
        return ResearchCommandResult(t("commands.research.not_draft", status=state), error=True)
    approved = rb.approve(brief)
    rb.save_brief(session_id, approved)
    return ResearchCommandResult(
        t("commands.research.approved", revision=approved.revision) + "\n" + render_card(approved),
        prompt=rb.turn_text(approved),
    )


def _cancel(session_id, brief, _rest):
    if brief is None:
        return ResearchCommandResult(t("commands.research.none"), error=True)
    rb.save_brief(session_id, replace(brief, status="cancelled"))
    return ResearchCommandResult(t("commands.research.cancelled"))


def _reopen(session_id, brief, _rest):
    if brief is None:
        return ResearchCommandResult(t("commands.research.none"), error=True)
    reopened = replace(brief, status="draft")
    rb.save_brief(session_id, reopened)
    return ResearchCommandResult(t("commands.research.reopened") + "\n" + render_card(reopened))


def _history(session_id, brief, _rest):
    if brief is None or not brief.history:
        return ResearchCommandResult(t("commands.research.history_empty"))
    lines = [t("commands.research.history_title")]
    for snap in brief.history:
        domains = ", ".join(snap.get("only") or ()) or "—"
        lines.append(f"  r{snap.get('revision')}: {snap.get('question', '')} · {_label('geography')}: "
                     f"{snap.get('geography') or '—'} · {_label('only')}: {domains}")
    return ResearchCommandResult("\n".join(lines))


_VERBS: dict[str, Callable] = {
    "show": _show, "status": _show, "set": _set, "edit": _set, "approve": _approve,
    "cancel": _cancel, "reopen": _reopen, "history": _history,
}


def _new(session_id, brief, question):
    """A new draft for *question*; an earlier brief's revision count carries on, so a fetch started
    under it and finishing now is still judged against the latest brief."""
    fresh = rb.ResearchBrief(question=question.strip()[: rb.MAX_TEXT],
                             revision=brief.revision if brief else 0,
                             history=brief.history if brief else ())
    rb.save_brief(session_id, fresh)
    return ResearchCommandResult(render_card(fresh))


def dispatch_research_command(session_id: Optional[str], arg: str) -> ResearchCommandResult:
    """Run ``/research <arg>`` for *session_id*."""
    if not session_id:
        return ResearchCommandResult(t("commands.research.no_session"), error=True)
    verb, _, rest = (arg or "").strip().partition(" ")
    brief = rb.load_brief(session_id)
    handler = _VERBS.get(verb.lower())
    if handler is not None:
        return handler(session_id, brief, rest)
    if not verb:
        return _show(session_id, brief, "")
    return _new(session_id, brief, arg)
