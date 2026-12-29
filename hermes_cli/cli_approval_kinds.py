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

    def outcome_label(self, result, batch: int = 0) -> str:
        """The answer in words. *batch*: how many jobs the card listed; an approve then also says how many
        were selected ("allowed once · Selected: 2/3"), which is what the person answered. Whether each job
        was saved is only known after the answer, so it is never claimed here."""
        key = self.outcome_keys.get(result)
        key = self.batch_keys.get(key, key) if batch and key else key
        label = t(key) if key else str(result)
        include = getattr(result, "include", None)
        if not batch or include is None:
            return label
        return f"{label} · {t('platform.telegram.prompt.selected_count', count=f'{len(include)}/{batch}')}"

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
        outcome_keys=MappingProxyType({**_COMMAND_OUTCOME_KEYS, "deny": "cli.approval.schedule_outcome_deny",
                                       "cancelled": "cli.billing.cancelled"}),  # dismissed by a typed message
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
# One paid job (approval/spend_card.py): the description is its price; once or deny only.
_CARDS["spend"] = replace(
    _CARDS["schedule_edit"], icon="💳", title_key="cli.tui.approval_title_spend", label_key="cli.tui.approval_title_spend",
    timeout_key="cli.approval.spend_timeout",
    outcome_keys=MappingProxyType({**_COMMAND_OUTCOME_KEYS, "deny": "cli.approval.spend_outcome_deny"}))


def approval_card(kind: str | None) -> ApprovalCard:
    """The card for *kind*; absent or unknown kinds get the command card."""
    return _CARDS.get(kind or "command", _CARDS["command"])


def approval_choice_label(choice: str, kind: str | None = None) -> str:
    """Localized label for an approval choice id on a *kind* card; unknown ids render verbatim."""
    return approval_card(kind).choice_label(choice)



_APPROVE_CHOICES = frozenset({"once", "session", "always"})


def typing_past_suggestion(state, typed: str) -> bool:
    """The panel is a job suggestion (``approval.schedule_card.is_optional_card``) and the person is typing a
    message: answering it is optional, so the text is theirs. Digits go into the message, and Enter dismisses
    the card (nothing saved) and sends the message as usual. Jobs that act outward and edits are required:
    their keys still answer. The "allow new jobs" choice marks a suggestion from a gateway that sends no flag."""
    return bool(state and typed.strip() and state.get("kind") == "schedule"
                and (state.get("optional") or "session" in (state.get("choices") or ())))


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
        """The checklist row's text: the job's name, one line (the panel clips it to its width)."""
        return (self.name or self.summary).split("\n", 1)[0]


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


JOBS_PAGE = 9  # at most: digits 1-9 toggle the jobs on the page shown; 0 turns the page


def jobs_page(jobs: tuple[BatchJob, ...], page: int, size: int = JOBS_PAGE) -> tuple[BatchJob, ...]:
    """The jobs a batched card's digits address now: page *page* (wrapping) of *size* (1-9) rows. The
    panel sizes the page to the rows it can show (``batch_checklist``), so every digit maps to a row
    on screen; the key handler reads the same size from the panel state."""
    size = max(1, min(JOBS_PAGE, size))
    pages = max(1, -(-len(jobs) // size))
    start = (page % pages) * size
    return jobs[start:start + size]


def batch_checklist(jobs: tuple[BatchJob, ...], kept: set[int], page: int, size: int, width: int,
                    clip) -> tuple[list[str], str]:
    """``(rows, hint)`` of a batched card: one row per job of the page, each clipped to *width*
    terminal cells (``clip``: CJK and emoji count two) with its checkbox and number, so a row never
    wraps; and the hint, which leads with the page turn when the card pages (it must stay readable)."""
    shown = jobs_page(jobs, page, size)
    paged = len(shown) < len(jobs)
    rows = [clip(f"[{'x' if job.index in kept else ' '}] {f'{d}: ' if paged else ''}{job.index}. {job.label()}", width)
            for d, job in enumerate(shown, 1)]
    hint = t("cli.approval.jobs_toggle_hint", last=len(shown)) if kept else t("cli.approval.jobs_none_kept")
    if paged:
        nxt = jobs_page(jobs, page + 1, size)
        hint = f"[{shown[0].index}–{shown[-1].index} / {len(jobs)}]  0 ⇒ {nxt[0].index}–{nxt[-1].index}  " + hint
    return rows, hint


def batch_full_text(description: str, jobs: tuple[BatchJob, ...]) -> tuple[str, str]:
    """``(header, rest)``: the description's first line, and everything after it with each job's full
    ``N. summary`` text, which the panel shows below the checklist when it fits (else scrollback)."""
    header, _, body = description.partition("\n")
    listed = [f"{job.index}. {job.summary}" for job in jobs]
    rest = f"\n{body}\n"
    for text in listed:  # as whole blocks: a job's task can span lines
        rest = rest.replace(f"\n{text}\n", "\n", 1)
    return header, "\n".join([*listed, *filter(None, [rest.strip("\n")])])
