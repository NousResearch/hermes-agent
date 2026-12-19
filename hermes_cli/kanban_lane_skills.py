"""Lane-forced skills, resolved against the assignee's own skill roots — read-only.

The review lane force-loads :data:`REVIEW_LANE_SKILL`. Skill resolution only scans the assignee
profile's own roots (``$HERMES_HOME/skills`` plus that profile's ``skills.create_dir`` /
``skills.external_dirs``), and the worker's preload treats a disabled, ambiguous or off-platform
name as *missing*. A claim that carries the forced name anyway dies pre-model with
``ValueError: kanban_skills_unavailable``: the retry budget is spent on a skill set that never
changes, the board reads "not done" about work that landed, and the only trace is
``managed-worker.log``.

So ask the assignee's roots before forcing anything, and make what happens next a policy the
operator picked (``kanban.review_skill_missing``: park the card, or run the review without the
skill). Everything the dispatcher does with that answer — the pre-claim gate, the event, the
injection, the card's note — lives here, beside the resolution it depends on.

Resolution is a read-only scan (``tools.skills_tool._skill_catalog``), deliberately not the worker's
own loader: that one records usage counters and can seed a profile home, and the dispatcher asks on
every tick.
"""
from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Optional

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

# ``kanban.review_skill_missing`` values.
SKIP, RUN = "skip", "run"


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


@dataclass(frozen=True)
class ReviewLaneDecision:
    """What the review lane should do with one card, before it claims it."""

    verdict: Optional[LaneSkillVerdict]
    parked: bool = False


def review_skill_missing_policy() -> str:
    """``kanban.review_skill_missing``: what to do when the reviewer cannot load the lane skill.

    ``skip`` (default) leaves the card in ``review`` for a human — an unguided reviewer must not be
    the silent fallback for a review lane. ``run`` claims it and runs the review without the skill,
    naming that on the card. An unreadable config, or any other spelling, reads as ``skip``: the
    declared default rather than a guess.
    """
    try:
        from hermes_cli.config import load_config
        value = str((load_config() or {}).get("kanban", {}).get("review_skill_missing", SKIP) or SKIP)
    except Exception:  # health: allow BLE001 -- mirrors review_dispatch_enabled: an unreadable config fails to the default
        logger.debug("kanban: review_skill_missing unreadable; using %r", SKIP, exc_info=True)
        return SKIP
    value = value.strip().lower()
    return value if value in (SKIP, RUN) else SKIP


def resolve_lane_skill(assignee: str, skill: str = REVIEW_LANE_SKILL) -> LaneSkillVerdict:
    """Resolve *skill* under *assignee*'s own ``HERMES_HOME``, as that profile's worker would."""
    from agent.runtime_scope import bind_profile_scope
    from hermes_cli.profiles import resolve_profile_env

    try:
        home = resolve_profile_env(assignee)
    except (ValueError, OSError, KeyError):
        return LaneSkillVerdict(skill, "unknown_profile")
    try:
        # hydrate_secrets=False: a skill scan reads config and SKILL.md, never the profile's keys.
        with bind_profile_scope(home, hydrate_secrets=False):
            return _verdict_under_home(skill)
    except Exception:  # health: allow BLE001 -- fail open: an unreadable profile must not park cards on a guess
        logger.warning("kanban lane skill %r unreadable for assignee %r; failing open",
                       skill, assignee, exc_info=True)
        return LaneSkillVerdict(skill, "unknown_profile")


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
    except Exception:  # health: allow BLE001 -- a seeding probe answers no when it cannot tell; it never parks on a guess
        logger.debug("kanban: cannot tell whether a launch would seed %r", skill, exc_info=True)
        return False


def review_lane_skills(
    skills: Iterable[str] | None,
    assignee: str,
    *,
    verdict: Optional[LaneSkillVerdict] = None,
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


def review_lane_gate(
    conn: sqlite3.Connection,
    *,
    lane: str,
    task_id: str,
    assignee: str,
    result: Any,
    dry_run: bool,
) -> ReviewLaneDecision:
    """Resolve the lane's forced skill for one candidate; park the card when the policy says so.

    ``result`` is the dispatcher's ``DispatchResult``, recorded here so one tick reports every card
    it left alone and why. A parked card gets one ``review_skill_unavailable`` event per cause —
    never one per tick — and nothing at all on a dry run.
    """
    if lane != "review":
        return ReviewLaneDecision(None)
    verdict = resolve_lane_skill(assignee)
    if not verdict.blocks_lane or review_skill_missing_policy() != SKIP:
        return ReviewLaneDecision(verdict)
    result.skipped_review_skill_unavailable.append((task_id, assignee, verdict.reason))
    if not dry_run:
        _append_unavailable_event(conn, task_id, assignee, verdict)
    return ReviewLaneDecision(verdict, parked=True)


def apply_review_lane_skill(
    conn: sqlite3.Connection, task: Any, *, verdict: Optional[LaneSkillVerdict] = None,
) -> list[str]:
    """The skill list a claimed review task runs with, and the card's note when it runs unguided."""
    assignee = task.assignee or ""
    skills = review_lane_skills(task.skills, assignee, verdict=verdict)
    if verdict is not None and verdict.blocks_lane:
        # ``kanban.review_skill_missing: run``: this lane is claiming a card it knows will run
        # without the skill. Name that on the card, once, so the review's verdict can be read for
        # what it is.
        _comment_unavailable(conn, task.id, assignee, verdict)
    return skills


def review_lane_parks(assignee: str, *, policy: Optional[str] = None) -> bool:
    """True when :func:`review_lane_gate` would leave this assignee's review cards alone."""
    return (policy or review_skill_missing_policy()) == SKIP and resolve_lane_skill(assignee).blocks_lane


def review_lane_spawnable(conn: sqlite3.Connection, profile_exists: Callable[[str], bool]) -> bool:
    """:func:`has_spawnable_review`'s predicate: a review row the gate would claim.

    A card the dispatcher will never claim is not "work waiting to spawn": reporting it as stuck
    sends the operator looking for a broken dispatcher instead of a profile missing its skill.
    """
    rows = conn.execute(
        "SELECT DISTINCT assignee FROM tasks "
        "WHERE status = 'review' AND assignee IS NOT NULL AND claim_lock IS NULL"
    ).fetchall()
    if not rows:
        return False
    if review_skill_missing_policy() == RUN:
        return any(profile_exists(row["assignee"]) for row in rows)
    return any(profile_exists(row["assignee"]) and not resolve_lane_skill(row["assignee"]).blocks_lane
               for row in rows)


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


def _append_unavailable_event(
    conn: sqlite3.Connection, task_id: str, assignee: str, verdict: LaneSkillVerdict,
) -> None:
    """Record why a review card was left in ``review`` — once per cause, not once per tick."""
    from hermes_cli import kanban_db as kb

    payload = {"assignee": assignee, "skill": verdict.skill, "reason": verdict.reason}
    try:
        with kb.write_txn(conn):
            last = conn.execute(
                "SELECT kind, payload FROM task_events WHERE task_id = ? "
                "ORDER BY created_at DESC, id DESC LIMIT 1", (task_id,)).fetchone()
            if (last is None or last["kind"] != "review_skill_unavailable"
                    or last["payload"] != kb._json_or_null(payload)):
                kb._append_event(conn, task_id, "review_skill_unavailable", payload)
    except Exception:  # health: allow BLE001 -- the note is diagnostics; a failed write must not fail the tick
        logger.warning("kanban dispatcher: could not record review_skill_unavailable on %s",
                       task_id, exc_info=True)


def _comment_unavailable(
    conn: sqlite3.Connection, task_id: str, assignee: str, verdict: LaneSkillVerdict,
) -> None:
    """One ``skills_unavailable:`` comment for a review this lane ran without its skill."""
    from hermes_cli import kanban_db as kb

    try:
        with kb.write_txn(conn):
            seen = conn.execute(
                "SELECT 1 FROM task_comments WHERE task_id = ? AND body LIKE 'skills_unavailable:%' "
                "LIMIT 1", (task_id,)).fetchone()
            if not seen:
                kb.add_comment(conn, task_id, "kanban-dispatcher",
                               skills_unavailable_comment(verdict, assignee))
    except Exception:  # health: allow BLE001 -- the note is diagnostics; a failed write must not fail the tick
        logger.warning("kanban dispatcher: could not comment on %s about %s", task_id, verdict.skill,
                       exc_info=True)
