"""Copy for the classic CLI approval panel, per approval ``kind``.

An approval carries the kind of card to draw (``tools/approval.py``). A ``command`` card shows the
command to run with the description under it; a ``schedule`` card (a new cron job) shows the
description as its body, because its ``command`` is a synthetic ``<cronjob_manage> ...`` string that
means nothing to the user. Unknown kinds render as ``command``.

A schedule card that batches several model-proposed jobs carries ``jobs``: the panel lists them with
[x]/[ ] marks, number keys toggle one, and the answer carries the kept 1-based indices as
``include`` (``JobsChoice``; ``approval.gate`` reads ``getattr(choice, "include", None)``).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Iterable, Mapping

from agent.i18n import t

# Approval-choice identifiers (protocol tokens, never translated) → catalog keys for their labels.
_COMMAND_CHOICE_KEYS = MappingProxyType({
    "once": "cli.tui.approval_once",
    "session": "cli.tui.approval_session",
    "always": "cli.tui.approval_always",
    "deny": "cli.tui.approval_deny",
    "view": "cli.tui.approval_view"})

_COMMAND_OUTCOME_KEYS = MappingProxyType({
    "once": "cli.approval.outcome_once",
    "session": "cli.approval.outcome_session",
    "always": "cli.approval.outcome_always",
    "deny": "cli.approval.outcome_deny"})


@dataclass(frozen=True)
class ApprovalCard:
    """Catalog keys for one kind of approval panel."""

    icon: str
    title_key: str
    label_key: str
    timeout_key: str
    choice_keys: Mapping[str, str]
    outcome_keys: Mapping[str, str]
    body_is_description: bool
    truncated_key: str
    batch_title_key: str = ""  # the title when the card lists several jobs
    # A batched card's own outcome and timeout wording ("the jobs were not created"); {} = as single.
    # default_factory: a MappingProxyType default is unhashable, which dataclass rejects on Python 3.11.
    batch_keys: Mapping[str, str] = field(default_factory=dict)

    def subject(self, command: str, description: str) -> tuple[str, str]:
        """``(body, footnote)``: the text the panel must always show, and the text it may trim."""
        return (description, "") if self.body_is_description else (command, description)

    def choices(self, choices: list[str]) -> list[str]:
        """The offered choices this card shows: a description body has no "show full command"."""
        return [c for c in choices if c != "view"] if self.body_is_description else choices

    def choice_label(self, choice: str) -> str:
        """Localized label for an approval choice id; unknown ids render verbatim."""
        key = self.choice_keys.get(choice)
        return t(key) if key else choice

    def outcome_label(self, result, batch: bool = False) -> str:
        key = self.outcome_keys.get(result)
        key = self.batch_keys.get(key, key) if batch and key else key
        return t(key) if key else str(result)

    def timeout_label(self, batch: bool = False) -> str:
        return t(self.batch_keys.get(self.timeout_key, self.timeout_key) if batch else self.timeout_key)


_CARDS = {
    "command": ApprovalCard(
        icon="⚠",
        title_key="cli.tui.approval_title",
        label_key="cli.approval.label",
        timeout_key="cli.approval.timeout_denying",
        choice_keys=_COMMAND_CHOICE_KEYS,
        outcome_keys=_COMMAND_OUTCOME_KEYS,
        body_is_description=False,
        truncated_key="cli.tui.approval_command_truncated"),
    "schedule": ApprovalCard(
        icon="⏰",
        title_key="cli.tui.approval_title_schedule",
        batch_title_key="cli.tui.approval_title_schedule_batch",
        label_key="cli.approval.schedule_label",
        timeout_key="cli.approval.schedule_timeout",
        choice_keys=MappingProxyType({
            **_COMMAND_CHOICE_KEYS,
            "once": "cli.tui.approval_schedule_once",
            "session": "cli.tui.approval_schedule_session",
            "always": "cli.tui.approval_schedule_always"}),
        outcome_keys=MappingProxyType({**_COMMAND_OUTCOME_KEYS, "deny": "cli.approval.schedule_outcome_deny"}),
        body_is_description=True,
        truncated_key="cli.tui.approval_schedule_truncated",
        batch_keys=MappingProxyType({"cli.approval.schedule_outcome_deny": "cli.approval.schedule_outcome_deny_batch",
                                     "cli.approval.schedule_timeout": "cli.approval.schedule_timeout_batch"})),
}
# An edit of an existing job: the schedule card with its own title and "not changed" outcomes.
_CARDS["schedule_edit"] = replace(
    _CARDS["schedule"], title_key="cli.tui.approval_title_schedule_edit", batch_title_key="", batch_keys={},
    timeout_key="cli.approval.schedule_edit_timeout",
    outcome_keys=MappingProxyType({**_COMMAND_OUTCOME_KEYS, "deny": "cli.approval.schedule_edit_outcome_deny"}))


def approval_card(kind: str | None) -> ApprovalCard:
    """The card for *kind*; absent or unknown kinds get the command card."""
    return _CARDS.get(kind or "command", _CARDS["command"])


def approval_choice_label(choice: str, kind: str | None = None) -> str:
    """Localized label for an approval choice id on a *kind* card; unknown ids render verbatim."""
    return approval_card(kind).choice_label(choice)



_APPROVE_CHOICES = frozenset({"once", "session", "always"})


@dataclass(frozen=True)
class BatchJob:
    """One row of a batched schedule card: its 1-based ``index`` and display ``summary``."""

    index: int
    summary: str
    name: str = ""

    @classmethod
    def parse(cls, rows: Iterable[Mapping]) -> tuple[BatchJob, ...]:
        """The backend's ``{index, name, summary}`` rows, summaries redacted like the card text."""
        from agent.redact import redact_approval_display
        return tuple(cls(int(row["index"]), redact_approval_display(str(row.get("summary") or row.get("name") or "")),
                         redact_approval_display(str(row.get("name") or "")))
                     for row in rows)

    def label(self) -> str:
        """One short line for the checklist (the job's full text is listed after it)."""
        text = (self.name or self.summary).split("\n", 1)[0]
        return text if len(text) <= 60 else text[:59] + "…"


class JobsChoice(str):
    """An approve answer that keeps only the ``include`` jobs (sorted 1-based indices) of a batched card."""

    include: list[int]

    def __new__(cls, choice: str, include: Iterable[int]) -> JobsChoice:
        answer = super().__new__(cls, choice)
        answer.include = sorted(include)
        return answer


def batch_answer(choice: str, kept: Iterable[int]) -> str:
    """The callback's answer for a batched card: an approve with nothing kept is a deny."""
    kept = set(kept)
    if choice not in _APPROVE_CHOICES:
        return choice
    return JobsChoice(choice, kept) if kept else "deny"


JOBS_PAGE = 9  # digits 1-9 toggle the jobs on the page shown; 0 turns the page


def jobs_page(jobs: tuple[BatchJob, ...], page: int) -> tuple[BatchJob, ...]:
    """The jobs a batched card's digits address now: page *page* (wrapping) of ``JOBS_PAGE``."""
    pages = max(1, -(-len(jobs) // JOBS_PAGE))
    start = (page % pages) * JOBS_PAGE
    return jobs[start:start + JOBS_PAGE]


def batch_body(description: str, jobs: tuple[BatchJob, ...], kept: set[int], page: int = 0) -> str:
    """The card body with each job as a checklist row: the description's own ``N. summary`` lines are
    replaced by ``[x] N. summary`` rows under its header line, and a hint says how to toggle them. Past
    ``JOBS_PAGE`` jobs the rows shown are one page, the digit is the job's place on it, and 0 pages on."""
    listed = [f"{job.index}. {job.summary}" for job in jobs]
    lines = [line for line in description.split("\n") if line not in set(listed)]
    shown = jobs_page(jobs, page)
    paged = len(shown) < len(jobs)
    # The checklist is one short row per job, first, so every checkbox stays on screen; each job's full
    # text follows the hint (a panel too short for it cuts there, and the whole card goes to scrollback).
    marks = [f"[{'x' if job.index in kept else ' '}] {f'{d}: ' if paged else ''}{job.index}. {job.label()}"
             for d, job in enumerate(shown, 1)]
    hint = (t("cli.approval.jobs_toggle_hint", last=len(shown)) if kept else t("cli.approval.jobs_none_kept"))
    if paged:
        hint += f"  [{shown[0].index}–{shown[-1].index} / {len(jobs)}]  0 ⇒ " + (
            f"{nxt[0].index}–{nxt[-1].index}" if (nxt := jobs_page(jobs, page + 1)) else "")
    return "\n".join([*lines[:1], *marks, hint, *listed, *lines[1:]])
