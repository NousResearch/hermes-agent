"""How much an automatic background review is asked to save (``auxiliary.background_review.level``).

Only the passages that decide WHETHER something is worth saving live here; how to write a good
skill or memory entry is the same at every level and stays in ``agent.background_review``.
``high`` is the default and holds the original wording.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class ReviewLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


DEFAULT_REVIEW_LEVEL = ReviewLevel.HIGH


def parse_review_level(value: object) -> ReviewLevel:
    """The configured level; unset is the default, and so (with a warning) is anything unknown."""
    if value is None or value == "":
        return DEFAULT_REVIEW_LEVEL
    try:
        return ReviewLevel(str(value).strip().lower())
    except ValueError:
        logger.warning(
            "auxiliary.background_review.level: %r is not one of %s; using %s",
            value, ", ".join(level.value for level in ReviewLevel), DEFAULT_REVIEW_LEVEL.value)
        return DEFAULT_REVIEW_LEVEL


@dataclass(frozen=True)
class ReviewLevelText:
    """The level-dependent passages, in prompt order. ``combined_*`` is the memory + skills review."""

    memory_rule: str
    skill_stance: str
    combined_stance: str
    skill_shape_note: str
    skill_technique_signal: str
    combined_technique_signal: str
    skill_create_step: str
    combined_create_step: str
    skill_close: str
    combined_close: str


_LOW_STANCE = (
    "Be CONSERVATIVE — change the skill library only when the user corrected how this kind of task "
    "should be done, explicitly asked you to remember something, or a skill used in this session "
    "proved wrong. 'Nothing to save.' is the expected outcome of most reviews.\n\n"
)
_LOW_CREATE_STEP = (
    "  4. Do NOT create a new skill unless the user explicitly asked for one. When no existing "
    "skill covers the lesson, mention it in your reply instead.\n\n"
)
_MEDIUM_STANCE = (
    "Be SELECTIVE — update the skill library only when this conversation produced a clear lesson "
    "that will help future sessions. 'Nothing to save.' is a normal, frequent outcome, not a "
    "failure.\n\n"
)
_MEDIUM_TECHNIQUE_SIGNAL = (
    "  • A non-trivial technique, fix, workaround, or debugging path was shown to WORK in this "
    "session and is likely to be needed again.\n"
)
_SHAPE_NOTE = "This shapes HOW you update; whether to update is decided by the signals below."
_SKILL_CREATE_STEP = (
    "  4. CREATE A NEW CLASS-LEVEL UMBRELLA SKILL when no existing skill covers the class. The "
    "name MUST be at the class level. The name MUST NOT be a specific PR number, error string, "
    "feature codename, library-alone name, or 'fix-X / debug-Y / audit-Z-today' session artifact. "
    "If the proposed name only makes sense for today's task, it's wrong — fall back to (1), (2), "
    "or (3).\n\n"
)
_COMBINED_CREATE_STEP = (
    "  4. CREATE A NEW CLASS-LEVEL UMBRELLA when nothing exists. Name at the class level — NOT a "
    "PR number, error string, codename, library-alone name, or 'fix-X / debug-Y' session artifact. "
    "If the name only fits today's task, fall back to (1), (2), or (3).\n\n"
)

REVIEW_LEVEL_TEXT: dict[ReviewLevel, ReviewLevelText] = {
    ReviewLevel.LOW: ReviewLevelText(
        memory_rule=(
            "This review is stricter than the store descriptions above: save only what the user "
            "explicitly asked you to remember, or stated as a standing preference or correction. Do "
            "not save facts you found out yourself, such as paths, ports or tool quirks.\n\n"),
        skill_stance=_LOW_STANCE,
        combined_stance=_LOW_STANCE,
        skill_shape_note=_SHAPE_NOTE,
        skill_technique_signal="",
        combined_technique_signal="",
        skill_create_step=_LOW_CREATE_STEP,
        combined_create_step=_LOW_CREATE_STEP,
        skill_close="If none of the signals above fired, say 'Nothing to save.' and stop.",
        combined_close=(
            "Act only on a dimension with a signal above. If neither has one, say 'Nothing to "
            "save.' and stop."),
    ),
    ReviewLevel.MEDIUM: ReviewLevelText(
        memory_rule="Save a fact only if it is durable and would change how a future session acts.\n\n",
        skill_stance=_MEDIUM_STANCE,
        combined_stance=_MEDIUM_STANCE,
        skill_shape_note=_SHAPE_NOTE,
        skill_technique_signal=_MEDIUM_TECHNIQUE_SIGNAL,
        combined_technique_signal=_MEDIUM_TECHNIQUE_SIGNAL,
        skill_create_step=_SKILL_CREATE_STEP,
        combined_create_step=_COMBINED_CREATE_STEP,
        skill_close=(
            "If the session ran smoothly with no corrections and produced no new technique, just "
            "say 'Nothing to save.' and stop. When in doubt, do not save."),
        combined_close=(
            "Act on whichever of the two dimensions has real signal. If nothing clearly stands out "
            "on either, say 'Nothing to save.' and stop. When in doubt, do not save."),
    ),
    ReviewLevel.HIGH: ReviewLevelText(
        memory_rule="",
        skill_stance=(
            "Be ACTIVE — most sessions produce "
            "at least one skill update, even if small. A pass that does nothing is a missed learning "
            "opportunity, not a neutral outcome.\n\n"),
        combined_stance=(
            "Be ACTIVE — most sessions produce at least one "
            "skill update. A pass that does nothing is a missed learning opportunity, not a neutral "
            "outcome.\n\n"),
        skill_shape_note="This shapes HOW you update, not WHETHER you update.",
        skill_technique_signal=(
            "  • Non-trivial technique, fix, workaround, debugging path, or tool-usage pattern emerged "
            "that a future session would benefit from. Capture it.\n"),
        combined_technique_signal="  • Non-trivial technique, fix, workaround, or debugging path emerged.\n",
        skill_create_step=_SKILL_CREATE_STEP,
        combined_create_step=_COMBINED_CREATE_STEP,
        skill_close=(
            "'Nothing to save.' is a real option but should NOT be the default. If the session ran "
            "smoothly with no corrections and produced no new technique, just say 'Nothing to save.' and "
            "stop. Otherwise, act."),
        combined_close=(
            "Act on whichever of the two dimensions has real signal. If genuinely nothing stands out on "
            "either, say 'Nothing to save.' and stop — but don't reach for that conclusion as a default."),
    ),
}
