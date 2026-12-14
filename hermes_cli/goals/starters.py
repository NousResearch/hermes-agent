"""Goal starters: turn a vague ambition into a tracked goal with one concrete first step.

A starter asks one clarifying question, then previews what success looks like, the first step and
the data it needs before anything is saved. Keeping the goal writes one tracked goal
(``portfolio.track``); accepting the first step adds it as a milestone of that goal. A starter
never reads an account, books time, schedules a job or starts a turn: the first step is always a
manual milestone the user can mark done or retire. ``custom`` takes the user's own title;
``track`` keeps a title only, with no question and no first step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from agent.i18n import t
from hermes_cli.goals import portfolio

PRESETS = ("writing", "learning", "moving")
CUSTOM, TRACK_ONLY = "custom", "track"
STARTERS = PRESETS + (CUSTOM, TRACK_ONLY)


class StarterError(portfolio.PortfolioError):
    """An unknown starter or a starter missing what it needs."""


@dataclass(frozen=True)
class StarterPreview:
    """What keeping a starter would save. Building one writes nothing."""

    starter: str
    title: str
    question: str
    answer: str
    success: str
    first_step: str
    data_needed: str

    def to_dict(self) -> dict:
        return dict(self.__dict__, schedules_anything=False)


def label(starter: str) -> str:
    key = "title" if starter in PRESETS else "label"
    return t(f"goal_starters.{starter}.{key}")


def question(starter: str) -> str:
    """The clarifying question (empty for Track only)."""
    _check(starter)
    return "" if starter == TRACK_ONLY else t(f"goal_starters.{starter}.question")


def default_answer(starter: str) -> str:
    return t(f"goal_starters.{starter}.default_answer") if starter in PRESETS else ""


def _check(starter: str) -> None:
    if starter not in STARTERS:
        raise StarterError(t("goal_starters.unknown", name=starter, keys=", ".join(STARTERS)))


def preview(starter: str, *, answer: str = "", title: str = "") -> StarterPreview:
    """Build the preview for ``starter``. Presets fall back to their example answer; Custom and
    Track only need ``title``. Pure: nothing is read from accounts and nothing is written."""
    _check(starter)
    if starter in PRESETS:
        title = t(f"goal_starters.{starter}.title")
    title = " ".join(title.split())
    if not title:
        raise StarterError(t("goal_starters.title_required"))
    if starter == TRACK_ONLY:
        return StarterPreview(starter, title, "", "", "", "", "")
    answer = " ".join(answer.split()) or default_answer(starter)
    if not answer:
        raise StarterError(t("goal_starters.answer_required"))
    return StarterPreview(
        starter=starter, title=title, question=question(starter), answer=answer,
        success=t(f"goal_starters.{starter}.success", answer=answer),
        first_step=t(f"goal_starters.{starter}.first_step", title=title),
        data_needed=t(f"goal_starters.{starter}.data"),
    )


def keep(plan: StarterPreview, *, add_first_step: bool) -> tuple[portfolio.TrackedGoal, Optional[portfolio.TrackedGoal]]:
    """Save the previewed goal; add its first step as a milestone only when accepted."""
    goal = portfolio.track(plan.title, intent=plan.success)
    if not add_first_step or not plan.first_step:
        return goal, None
    return goal, portfolio.track(plan.first_step, parent_id=goal.id)
