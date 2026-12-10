"""Lane-forced skills, resolved against the assignee's own skill roots — read-only.

The review lane force-loads :data:`REVIEW_LANE_SKILL`. Skill resolution only scans the assignee
profile's own roots (``$HERMES_HOME/skills`` plus that profile's ``skills.create_dir`` /
``skills.external_dirs``), and the worker's preload treats a disabled, ambiguous or off-platform
name as *missing*. A claim that carries the forced name anyway dies pre-model with
``ValueError: kanban_skills_unavailable``: the retry budget is spent on a skill set that never
changes, the board reads "not done" about work that landed, and the only trace is
``managed-worker.log``.

So ask the assignee's roots before forcing anything, and let the caller decide what to do with a
profile that cannot load the skill (``kanban.review_skill_missing``: park the card, or run the
review without it).

Resolution here is a read-only scan (``tools.skills_tool._skill_catalog``), deliberately not the
worker's own loader: that one records usage counters and can seed a profile home, and the
dispatcher asks on every tick.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

REVIEW_LANE_SKILL = "sdlc-review"

logger = logging.getLogger(__name__)

# ``available``     the worker's own loader resolves it: force-load it.
# ``repairable``    absent from the profile, but that profile's launch seeds it from the bundle
#                   before loading, so forcing it is safe (and is what keeps a fresh profile's
#                   review cards moving).
# ``disabled``      named in the profile's ``skills.disabled``: the operator switched it off.
# ``ambiguous``     two different skills share the name in one tier; the loader refuses a bare name.
# ``missing``       present on disk but this host will not load it (platform / environment / apps),
#                   or absent and not seedable (``--no-skills`` profile, curator-suppressed).
# ``unknown_profile`` could not read the profile at all: fail open, legacy behaviour.
LaneSkillReason = Literal[
    "available", "repairable", "disabled", "ambiguous", "missing", "unknown_profile",
]

# Reasons a lane must not silently run without its skill: every one is a fact about the profile
# that its next launch will not fix by itself.
BLOCKING_REASONS = frozenset({"disabled", "ambiguous", "missing"})


@dataclass(frozen=True)
class LaneSkillVerdict:
    """What the assignee's own roots say about one lane-forced skill."""

    skill: str
    reason: LaneSkillReason

    @property
    def loadable(self) -> bool:
        """True when the worker's loader will load it."""
        return self.reason == "available"

    @property
    def injectable(self) -> bool:
        """Worth forcing into the claim: loadable now, seeded at launch, or unknowable."""
        return self.reason in {"available", "repairable", "unknown_profile"}

    @property
    def blocks_lane(self) -> bool:
        """Running this lane without the skill is the operator's call, not a fallback."""
        return self.reason in BLOCKING_REASONS


def resolve_lane_skill(assignee: str, skill: str = REVIEW_LANE_SKILL) -> LaneSkillVerdict:
    """Resolve *skill* under *assignee*'s own ``HERMES_HOME``, as that profile's worker would."""
    from hermes_cli.profiles import resolve_profile_env
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    try:
        home = resolve_profile_env(assignee)
    except Exception:
        return LaneSkillVerdict(skill, "unknown_profile")
    try:
        token = set_hermes_home_override(home)
    except Exception:
        return LaneSkillVerdict(skill, "unknown_profile")
    try:
        return _verdict_under_home(skill)
    except Exception as exc:  # cannot introspect: fail open, exactly as the profile gate does
        logger.debug("kanban lane skill %r unreadable for assignee %r: %s", skill, assignee, exc)
        return LaneSkillVerdict(skill, "unknown_profile")
    finally:
        reset_hermes_home_override(token)


def _verdict_under_home(skill: str) -> LaneSkillVerdict:
    from tools.skills_tool import _skill_catalog

    # Loadable now: the row this profile's own skill_view resolves the bare name to. Disabled,
    # platform-hidden, ambiguous and shadowed copies are already excluded from that catalog.
    if any(entry.get("load_name") == skill for entry in _skill_catalog()):
        return LaneSkillVerdict(skill, "available")
    named = [entry for entry in _skill_catalog(skip_disabled=True, include_hidden=True)
             if str(entry.get("name")) == skill]
    if any(entry.get("status") == "ambiguous" for entry in named):
        return LaneSkillVerdict(skill, "ambiguous")
    if named:
        # On disk, yet not loadable here: switched off, or hidden from this host.
        return LaneSkillVerdict(skill, "disabled" if skill in _disabled_names() else "missing")
    return LaneSkillVerdict(skill, "repairable" if _launch_sync_would_install(skill) else "missing")


def _disabled_names() -> set[str]:
    from agent.skill_utils import get_disabled_skill_names
    return set(get_disabled_skill_names())


def _launch_sync_would_install(skill: str) -> bool:
    """True when *skill* is absent only because this profile has not launched since it shipped.

    ``sync_skills()`` (every CLI/TUI launch, and the gateway's bootstrap) seeds bundled skills into
    the launching profile before the agent loads its preloaded set, so a profile that merely
    predates the skill repairs itself on the first launch it is given. Parking its review cards
    would be the one thing that stops that launch from happening. Opted-out profiles
    (``.no-bundled-skills``) and curator-suppressed skills are never seeded: those stay missing.
    """
    from tools import skills_sync

    try:
        if (Path(skills_sync._hermes_home()) / skills_sync.NO_BUNDLED_SKILLS_MARKER).exists():
            return False
        if skill in skills_sync._read_suppressed_names():
            return False
        bundled = skills_sync._get_bundled_dir()
        return any(name == skill for name, _src in skills_sync._discover_bundled_skills(bundled))
    except Exception:
        return False


def review_lane_skills(
    skills: Iterable[str] | None,
    assignee: str,
    *,
    verdict: LaneSkillVerdict | None = None,
) -> list[str]:
    """*skills* plus :data:`REVIEW_LANE_SKILL` where this assignee can load it.

    *verdict* is the caller's already-computed resolution, so a dispatch tick that gated on it does
    not scan the same profile twice.
    """
    skills = list(dict.fromkeys(skills or ()))
    if REVIEW_LANE_SKILL in skills:
        return skills
    verdict = verdict or resolve_lane_skill(assignee)
    if verdict.injectable:
        return [*skills, REVIEW_LANE_SKILL]
    logger.warning(
        "review lane: %s is %s for assignee %r; the review runs without it "
        "(install it in that profile's skills directory to have reviewers follow it)",
        verdict.skill, verdict.reason, assignee,
    )
    return skills


def skills_unavailable_comment(verdict: LaneSkillVerdict, assignee: str) -> str:
    """The card's ``skills_unavailable:`` note for a review that ran without its lane skill.

    One text for both writers (the dispatcher under ``kanban.review_skill_missing: run``, and the
    worker when a pinned skill does not resolve), so a dedupe by prefix catches either.
    """
    why = {
        "disabled": "is disabled in that profile's config",
        "ambiguous": "matches more than one skill in that profile",
        "missing": "is not installed in that profile and its launch will not install it",
    }.get(verdict.reason, f"could not be resolved ({verdict.reason})")
    return (
        f"skills_unavailable: {verdict.skill}\n\n"
        f"This review ran without it: the skill {why} for assignee {assignee!r}, so the reviewer "
        f"had no review-skill guidance. Install it in that profile's skills directory, or set "
        f"`kanban.review_skill_missing: skip` to leave such cards in review for a human."
    )
