"""K-A5 — automatic, independence-preserving routing of the review lane.

``request_review`` used to need the caller to name a ``reviewer`` (or to carry
a durable ``changes_requested`` provenance). Left implicit, the review lane
parked on whoever the operator guessed — including the implementer itself,
which is the one reviewer a card must never have. This module picks the
reviewer when the handoff names none.

Pool, in order (``C:/Hermes/bot-team/ROUTING.md`` rules 7/8):

1. ``x-studio`` — primary read-only auditor, one active card at a time;
2. ``orchestrator-2`` — read-only overflow auditor behind ``x-studio``, one
   active card at a time.

``opencode`` / ``workbuddy`` are external harnesses: preliminary auditors that
are never a Kanban assignee, so they are not pool candidates and an explicit
handoff naming one is refused.

What the router weighs for every candidate:

* **never the implementer** — the profile that did the work cannot review it;
* **installed** — a candidate this host cannot spawn would park the card in
  ``review`` forever (the same predicate the dispatcher uses);
* **free** — the candidate's host-wide running workers (every board) must stay
  under its capacity: its own ``kanban.max_in_progress_per_profile`` when set,
  else ``REVIEWER_MAX_ACTIVE``, because a review-only auditor holds one card at
  a time and "busy on another board" is busy;
* **no K-A4 cooldown** — the ``kanban.availability`` holds of the dispatching
  home (the ``default`` profile whose tick spawns the reviewer) and of the
  calling home, parsed with the K-A4 fail-safe rules;
* **no recent crash** — no ``crashed`` / ``timed_out`` / ``spawn_failed`` run
  for that profile inside ``REVIEWER_CRASH_WINDOW_SECONDS`` on this board.

An **explicit reviewer stays authoritative** while it is independent: an
operator-named profile is routed as given (the dispatcher's own gates — caps,
cooldowns, the K-A4 hold — still apply at spawn), and the router only refuses
it when it is the implementer or an external harness.

With no eligible candidate the handoff carries a structured
``review_routing_refused`` event (per-candidate diagnostics) and the card parks
in review UNASSIGNED — an unassigned review row is never claimable by
``claim_review_task``, so its own implementer cannot review it either. An
EXPLICIT handoff naming the implementer or an external harness is refused
outright instead: the operator named the wrong profile and must see it.

Falling back to the implementer is never an option.

The decision is a pure function of :class:`ReviewerSignals`, and every signal
fails open (an unreadable profile / count / config read means "no hold"), so a
broken read can only widen the pool — it can never gate the board shut.

Bounded limit: crash evidence is counted on the card's own board. Another
board's crash is not read here (the cross-board enumeration that load counts
uses is reserved for the dispatcher's cap), so a candidate that only ever
crashed elsewhere is judged free.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from dataclasses import dataclass
from dataclasses import field
from typing import Any
from typing import Callable
from typing import Mapping
from typing import Optional
from typing import Sequence

from hermes_cli.kanban_profile_availability import ProfileAvailability
from hermes_cli.kanban_profile_availability import parse_availability

_log = logging.getLogger("hermes_cli.kanban_db")

# Task-event kind written when the router refuses a handoff (mirrors the
# ``review_proof_refused`` pair of :mod:`hermes_cli.kanban_review_proof`).
REVIEW_ROUTING_REFUSED_EVENT = "review_routing_refused"

# Review-only auditor pool, in priority order (ROUTING rules 7/8). A module
# constant, not config: the pool is a roster decision Ro owns, and a config key
# nobody reads is worse than a visible one (root AGENTS.md, config drift).
DEFAULT_REVIEWER_POOL: tuple[str, ...] = ("x-studio", "orchestrator-2")

# External audit harnesses: preliminary, outside Hermes, NEVER a Kanban
# assignee (ROUTING rule 7). An explicit handoff naming one is refused.
EXTERNAL_AUDITORS = frozenset(
    {
        "opencode",
        "opencode-cli",
        "opencode-code",
        "opencode-zen",
        "workbuddy",
    }
)

# A review-only auditor holds one active card at a time (ROUTING: "une carte
# active max"), so a candidate already running a card anywhere on the host is
# not free. Applies whenever the profile declares no per-profile cap of its own.
REVIEWER_MAX_ACTIVE = 1

# How long a crashed / timed-out / spawn-failed run disqualifies its profile.
REVIEWER_CRASH_WINDOW_SECONDS = 900  # 15 minutes
REVIEWER_CRASH_THRESHOLD = 1

# Run outcomes that make a profile unsafe to review with right now.
_CRASH_OUTCOMES = ("crashed", "timed_out", "spawn_failed")

# Refusal codes carried by the ``review_routing_refused`` payload.
CODE_NO_ELIGIBLE = "no_eligible_reviewer"
CODE_IMPLEMENTER = "implementer"
CODE_PROFILE_MISSING = "profile_missing"
CODE_COOLDOWN = "cooldown"
CODE_BUSY = "busy"
CODE_RECENT_CRASH = "recent_crash"
CODE_EXTERNAL_AUDITOR = "external_auditor"
# Acceptance codes (the payload names WHY a reviewer was accepted).
CODE_ACCEPTED_POOL = "pool"
CODE_ACCEPTED_EXPLICIT = "explicit"

_CODE_PHRASES = {
    CODE_IMPLEMENTER: "this card's implementer (auto-audit is refused)",
    CODE_PROFILE_MISSING: "profile not installed on this host",
    CODE_COOLDOWN: "cooling down (K-A4 availability hold)",
    CODE_BUSY: "busy",
    CODE_RECENT_CRASH: "recent crash",
    CODE_EXTERNAL_AUDITOR: "external audit harness, never a Kanban assignee",
}


def _canonical(name: Optional[str]) -> Optional[str]:
    """Canonical profile name, or the stripped input when names cannot resolve."""
    if name is None:
        return None
    text = str(name).strip()
    if not text:
        return None
    try:
        from hermes_cli.profiles import normalize_profile_name

        return normalize_profile_name(text)
    except Exception:
        return text


def _iso(epoch: Optional[int]) -> str:
    """Epoch seconds as a compact UTC stamp for a refusal message."""
    if not epoch:
        return "unknown instant"
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(int(epoch)))


def _external_names() -> frozenset[str]:
    """Canonical form of :data:`EXTERNAL_AUDITORS` (names resolve at call time)."""
    return frozenset(_canonical(name) or name for name in EXTERNAL_AUDITORS)


def _count(mapping: Mapping[str, int], name: str) -> int:
    """``mapping[name]`` as a non-negative int (unknown name = 0)."""
    try:
        return max(0, int(mapping.get(name, 0)))
    except (AttributeError, TypeError, ValueError):
        return 0


@dataclass(frozen=True)
class CandidateAssessment:
    """One pool candidate's verdict: eligible, or the codes that exclude it.

    ``running`` / ``capacity`` / ``crashes`` / ``cooldown_until`` ride along so
    the refusal message and the dashboard show the measurement, not just the
    verdict.
    """

    profile: str
    eligible: bool
    codes: tuple[str, ...] = ()
    running: int = 0
    capacity: int = REVIEWER_MAX_ACTIVE
    crashes: int = 0
    cooldown_until: Optional[int] = None
    cooldown_reason: str = ""

    def as_payload(self) -> dict:
        return {
            "profile": self.profile,
            "eligible": self.eligible,
            "codes": list(self.codes),
            "running": self.running,
            "capacity": self.capacity,
            "crashes": self.crashes,
            "cooldown_until": self.cooldown_until,
            "cooldown_reason": self.cooldown_reason,
        }


@dataclass(frozen=True)
class ReviewerSignals:
    """Everything the router weighs, pre-read by :func:`reviewer_signals`.

    Plain mappings (tests build them directly) and fail-open semantics: a name
    missing from ``running`` / ``crashed`` counts 0, from ``capacity`` falls
    back to ``REVIEWER_MAX_ACTIVE``, from ``cooldowns`` has no hold, and
    ``exists=None`` trusts every name.
    """

    running: Mapping[str, int] = field(default_factory=dict)
    capacity: Mapping[str, int] = field(default_factory=dict)
    crashed: Mapping[str, int] = field(default_factory=dict)
    # Active K-A4 holds keyed by canonical profile name.
    cooldowns: Mapping[str, ProfileAvailability] = field(default_factory=dict)
    # ``profile_exists``-style predicate; None = cannot introspect, trust names.
    exists: Optional[Callable[[str], bool]] = None


@dataclass(frozen=True)
class ReviewerRouting:
    """The router's answer: the reviewer to use, or a structured refusal.

    ``reviewer`` None means the handoff must be refused: ``code`` is the stable
    refusal code, ``detail`` the actionable message shown to the implementer,
    and ``assessments`` the per-candidate diagnostics (empty for an explicit
    refusal, which weighs no pool candidate).
    """

    reviewer: Optional[str]
    code: str
    detail: str = ""
    assessments: tuple[CandidateAssessment, ...] = ()

    @property
    def ok(self) -> bool:
        return self.reviewer is not None

    def as_payload(self) -> dict:
        payload: dict = {
            "code": self.code,
            "detail": self.detail,
            # Present (and None) on every payload, refused or accepted, so a
            # consumer never has to special-case the key's absence.
            "reviewer": self.reviewer,
            "candidates": [a.as_payload() for a in self.assessments],
        }
        return payload


def _hold_for(signals: ReviewerSignals, profile: str) -> Optional[ProfileAvailability]:
    holds = signals.cooldowns or {}
    hit = holds.get(profile)
    if hit is not None:
        return hit
    return holds.get(_canonical(profile) or profile)


def _exists(signals: ReviewerSignals, profile: str) -> bool:
    if signals.exists is None:
        return True  # cannot introspect: trust the name (dispatcher buckets it later)
    try:
        return bool(signals.exists(profile))
    except Exception:
        return True


def assess_candidate(
    profile: str,
    *,
    implementer: Optional[str],
    signals: ReviewerSignals,
) -> CandidateAssessment:
    """One pool candidate's verdict against the implementer and the signals."""
    name = _canonical(profile) or str(profile)
    running = _count(signals.running, profile)
    capacity = _count(signals.capacity, profile) or REVIEWER_MAX_ACTIVE
    crashes = _count(signals.crashed, profile)
    hold = _hold_for(signals, profile)
    codes: list[str] = []
    if implementer and name == implementer:
        codes.append(CODE_IMPLEMENTER)
    if not _exists(signals, profile):
        codes.append(CODE_PROFILE_MISSING)
    if hold is not None:
        codes.append(CODE_COOLDOWN)
    if running >= capacity:
        codes.append(CODE_BUSY)
    if crashes >= REVIEWER_CRASH_THRESHOLD:
        codes.append(CODE_RECENT_CRASH)
    return CandidateAssessment(
        profile=name,
        eligible=not codes,
        codes=tuple(codes),
        running=running,
        capacity=capacity,
        crashes=crashes,
        cooldown_until=int(hold.unavailable_until) if hold is not None else None,
        cooldown_reason=hold.reason if hold is not None else "",
    )


def _phrases(assessment: CandidateAssessment) -> str:
    """Human-readable clause for one candidate's exclusion codes."""
    parts = []
    for code in assessment.codes:
        if code == CODE_COOLDOWN:
            reason = (
                f" — {assessment.cooldown_reason}" if assessment.cooldown_reason else ""
            )
            parts.append(
                f"{_CODE_PHRASES[code]} until {_iso(assessment.cooldown_until)}{reason}"
            )
        elif code == CODE_BUSY:
            parts.append(f"busy ({assessment.running}/{assessment.capacity} active)")
        elif code == CODE_RECENT_CRASH:
            parts.append(
                f"recent crash ({assessment.crashes} in the last "
                f"{REVIEWER_CRASH_WINDOW_SECONDS}s)"
            )
        else:
            parts.append(_CODE_PHRASES[code])
    return ", ".join(parts)


def _no_eligible_detail(assessments: Sequence[CandidateAssessment]) -> str:
    clauses = "; ".join(f"{a.profile}: {_phrases(a) or 'unknown'}" for a in assessments)
    return (
        "review routing refused — no independent reviewer is eligible right "
        f"now ({clauses or 'the review pool is empty'}). The card stays with "
        "you and nothing was changed. Retry when a reviewer frees up (a K-A4 "
        "cooldown lifts itself), or pass reviewer=<an installed profile that "
        "did not implement this card> explicitly."
    )


def _accepted(reviewer: str, code: str) -> ReviewerRouting:
    return ReviewerRouting(
        reviewer=reviewer,
        code=code,
        detail="",
        assessments=(CandidateAssessment(profile=reviewer, eligible=True),),
    )


def _refused(code: str, detail: str, profile: str) -> ReviewerRouting:
    return ReviewerRouting(
        reviewer=None,
        code=code,
        detail=detail,
        assessments=(
            CandidateAssessment(profile=profile, eligible=False, codes=(code,)),
        ),
    )


def _route_pool(
    pool: Sequence[str],
    implementer: Optional[str],
    signals: ReviewerSignals,
) -> ReviewerRouting:
    """Walk the pool in order: first eligible candidate wins, and EVERY
    candidate's verdict rides along on the payload (accepted or refused), so an
    acceptance is as auditable as a refusal."""
    assessments = tuple(
        assess_candidate(name, implementer=implementer, signals=signals)
        for name in pool
        if str(name).strip()
    )
    for assessment in assessments:
        if assessment.eligible:
            return ReviewerRouting(
                reviewer=assessment.profile,
                code=CODE_ACCEPTED_POOL,
                detail="",
                assessments=assessments,
            )
    return ReviewerRouting(
        reviewer=None,
        code=CODE_NO_ELIGIBLE,
        detail=_no_eligible_detail(assessments),
        assessments=assessments,
    )


def _route_explicit(explicit: str, implementer: Optional[str]) -> ReviewerRouting:
    """An operator-named reviewer: authoritative while independent."""
    name = _canonical(explicit) or str(explicit).strip()
    if name in _external_names():
        return _refused(
            CODE_EXTERNAL_AUDITOR,
            f"explicit reviewer {name!r} is an external audit harness, never a "
            "Kanban assignee (ROUTING rule 7). Pass an installed Hermes "
            "profile that did not implement this card, or omit reviewer to "
            "let the router choose one.",
            name,
        )
    if implementer and name == implementer:
        return _refused(
            CODE_IMPLEMENTER,
            f"explicit reviewer {name!r} is this card's implementer — a card "
            "may not be reviewed by the profile that implemented it. Pass an "
            "independent reviewer, or omit reviewer and let the router choose "
            "one.",
            name,
        )
    return _accepted(name, CODE_ACCEPTED_EXPLICIT)


def route_reviewer(
    implementer: Optional[str],
    signals: Optional[ReviewerSignals] = None,
    *,
    explicit: Optional[str] = None,
    pool: Sequence[str] = DEFAULT_REVIEWER_POOL,
) -> ReviewerRouting:
    """Pick the reviewer for a handoff, or refuse it structurally.

    ``explicit`` (an operator-named reviewer) wins while it is independent;
    otherwise the pool is walked in order and the first eligible candidate is
    chosen. Never returns the implementer: with no eligible candidate the
    answer is a refusal carrying the per-candidate codes.
    """
    data = signals if signals is not None else ReviewerSignals()
    actor = _canonical(implementer)
    if explicit is not None and str(explicit).strip():
        return _route_explicit(explicit, actor)
    return _route_pool(pool, actor, data)


# --- Signal readers (IO; every one fails open) ----------------------------


def _profile_exists() -> Optional[Callable[[str], bool]]:
    """The dispatcher's own existence predicate, or None when unimportable.

    Reuses ``kanban_db_dispatch._profile_exists_fn`` so the router applies the
    same ``kanban.dispatch_profiles`` allowlist gate the spawn path does: a
    profile this home may not claim is not a reviewer here either.
    """
    try:
        from hermes_cli import kanban_db_dispatch as _kbd

        return _kbd._profile_exists_fn()
    except Exception:
        return None


def _host_running(conn: sqlite3.Connection, board: Optional[str], profile: str) -> int:
    """Host-wide ``running`` count for one profile (this board + every other)."""
    try:
        from hermes_cli import kanban_db_dispatch as _kbd

        return int(_kbd._host_running_for_profile(conn, board, profile))
    except Exception:
        return 0  # unknown load reads as free (fail-open)


def _candidate_capacity(profile: str) -> int:
    """The profile's own ``kanban.max_in_progress_per_profile``, else the
    review-only single slot."""
    try:
        from hermes_cli import kanban_db_dispatch as _kbd

        cap = _kbd._profile_configured_cap(profile)
    except Exception:
        cap = None
    return int(cap) if cap else REVIEWER_MAX_ACTIVE


def _recent_crashes(conn: sqlite3.Connection, profile: str, now: float) -> int:
    """This board's non-success runs for ``profile`` inside the crash window."""
    cutoff = now - REVIEWER_CRASH_WINDOW_SECONDS
    placeholders = ",".join("?" * len(_CRASH_OUTCOMES))
    try:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM task_runs "
            f"WHERE profile = ? AND outcome IN ({placeholders}) "
            "AND COALESCE(ended_at, started_at) >= ?",
            (profile, *_CRASH_OUTCOMES, cutoff),
        ).fetchone()
    except Exception:
        return 0  # an unreadable run history reads as no crash
    return int(row["n"]) if row is not None else 0


def _availability_mappings() -> list[Any]:
    """Raw ``kanban.availability`` blocks worth parsing.

    The calling home first, then the DISPATCHING home — the ``default``
    profile whose tick spawns the reviewer, which is where an operator
    declares a K-A4 hold and which a worker's own home rarely repeats.
    Unreadable home: skipped (fail-open, exactly like K-A4's parser).
    """
    blocks: list[Any] = []

    def _read() -> Any:
        from hermes_cli.config import load_config

        kanban = (load_config() or {}).get("kanban") or {}
        return kanban.get("availability") if isinstance(kanban, Mapping) else None

    try:
        blocks.append(_read())
    except Exception:
        pass
    try:
        from hermes_cli import kanban_db_dispatch as _kbd
        from hermes_cli.profiles import normalize_profile_name, resolve_profile_env

        home = resolve_profile_env(normalize_profile_name("default"))
        with _kbd._worker_profile_scope(home):
            blocks.append(_read())
    except Exception:
        pass
    return [block for block in blocks if block]


def _active_holds(now: Optional[float] = None) -> dict[str, ProfileAvailability]:
    """Active K-A4 holds across the readable homes, keyed by canonical name."""
    holds: dict[str, ProfileAvailability] = {}
    try:
        blocks = _availability_mappings()
    except Exception:
        return holds  # an unreadable home reads as no hold (fail-open)
    for raw in blocks:
        try:
            holds.update(parse_availability(raw, now=now))
        except Exception:
            continue  # K-A4 fail-safe: a half-readable hold never gates anything
    return holds


def reviewer_signals(
    conn: sqlite3.Connection,
    *,
    board: Optional[str] = None,
    pool: Sequence[str] = DEFAULT_REVIEWER_POOL,
    now: Optional[float] = None,
) -> ReviewerSignals:
    """Read every signal the router weighs for ``pool`` (once per handoff).

    Called OUTSIDE the review handoff's write transaction: the host-wide
    running count enumerates the other boards' DBs, which must not happen
    under this board's write lock. Counts are therefore a snapshot; the
    dispatcher re-checks caps and holds at spawn, so staleness can only make
    the router slightly optimistic, never wrong on disk.
    """
    now = time.time() if now is None else now
    names = [str(name).strip() for name in pool if str(name).strip()]
    return ReviewerSignals(
        running={name: _host_running(conn, board, name) for name in names},
        capacity={name: _candidate_capacity(name) for name in names},
        crashed={name: _recent_crashes(conn, name, now) for name in names},
        cooldowns=_active_holds(now),
        exists=_profile_exists(),
    )
