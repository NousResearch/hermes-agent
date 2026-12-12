"""The respawn guard: the policy that decides whether a ready/review card may be
re-spawned on this tick, plus the row-window helpers it reads.

Split out of ``hermes_cli.kanban_db_dispatch`` under the file-line ratchet
(t_b13a4839): the guard is the cohesive topic inside the over-cap dispatcher
module that nothing else there owns. ``kanban_db_dispatch`` re-exports
:func:`check_respawn_guard`, so ``kbd.check_respawn_guard`` and the facade
attribute path keep resolving. Origin-resident helpers are reached late-bound
via ``_kb`` exactly as in the sibling dispatcher modules.
"""

from __future__ import annotations

import re
import sqlite3
import time
from typing import Any
from typing import Iterator
from typing import Optional

# ---------------------------------------------------------------------------
# Respawn guard constants
# ---------------------------------------------------------------------------

# Patterns in last_failure_error that indicate a quota / auth blocker.
# These errors won't resolve by retrying immediately — auto-block instead.
# The auth family is a curated list, not an open `auth\w*` stem: that stem
# also matched ordinary English words like "author"/"authored"/"authoring"/
# "authoritative" in worker progress prose, parking a healthy card forever
# (#117009).
_RESPAWN_BLOCKER_RE = re.compile(
    r"\b(quota|rate[\s_\-]?limit|429|403|"
    r"auth|authenticat(?:e|es|ed|ing|ion)|authoriz(?:e|es|ed|ing|ation)|"
    r"authoris(?:e|es|ed|ing|ation)|authz|"
    r"unauthorized|forbidden|billing|subscription|"
    r"access[\s_]denied|permission[\s_]denied|"
    r"invalid[\s_]api[\s_]key)\b",
    re.IGNORECASE,
)

# Within this window a completed run counts as "recent proof"; don't re-spawn.
_RESPAWN_GUARD_SUCCESS_WINDOW = 3600  # 1 hour

# Within this window a GitHub PR URL in a comment blocks re-spawn.
_RESPAWN_GUARD_PR_WINDOW = 86400  # 24 hours

_RESPAWN_GUARD_PR_URL_RE = re.compile(
    r"https?://github\.com/[^/\s]+/[^/\s]+/pull/\d+",
    re.IGNORECASE,
)

# house: t_3ed53b2b — repeated owner-attach deaths get one short per-card backoff.
#
# The measured amplifier (hermes-agent board DB, 2026-12-08): 461 runs died at owner attach and
# 107 of the following runs on the SAME card started within 2 s of the death (floor 0 s). Every
# one of those waits the full ~300 s owner deadline before dying again, so an attach-class defect
# spends wall-clock and spawn budget forever at tick rate — the zero-backoff amplifier
# t_09402976's implementer scoped out of the boot-ceiling fix ("direction 3") and filed as its
# own card. This is the damper: one flat, expiring window, keyed on CONSECUTIVE deaths of this
# class on THIS card, never on a global rate.
#
# Deliberately NOT escalated into a ladder: the failure breaker and the healer's retry ladder
# already escalate. This only removes the 0 s gap between two doomed spawns.
ATTACH_BACKOFF_SECONDS = 45
ATTACH_BACKOFF_ENV = "HERMES_KANBAN_ATTACH_BACKOFF_SECONDS"  # 0 = disabled (ops escape hatch)
ATTACH_BACKOFF_REASON = "attach_backoff"

# The class, read STRUCTURALLY: a run that ended ``crashed`` without ever producing the
# ``owner_admitted`` receipt. That marker is written by the profile owner itself, inside the same
# write transaction that validates the claim (``gateway/session_kanban.py``), so its absence means
# the worker was launched and never reached its owner — which is what "attach failure" means here.
# No string is consulted: the census that killed prose classification for worker deaths
# (t_de9e74d4 round 2) found the diagnostic words living inside the worker's own output, where any
# card bug can quote them. A card that QUOTES "Kanban owner refused" therefore still retries at
# full speed; only a host that really cannot attach two attempts in a row gets the pause.
_NO_ADMISSION_RUNS_SQL = (
    "SELECT outcome, ended_at, "
    "       EXISTS (SELECT 1 FROM task_events e "
    "                WHERE e.task_id = task_runs.task_id AND e.run_id = task_runs.id "
    "                  AND e.kind = 'owner_admitted') AS admitted "
    "  FROM task_runs "
    " WHERE task_id = ? AND ended_at IS NOT NULL "
    " ORDER BY ended_at DESC, id DESC LIMIT 2"  # runs end on whole seconds: the later insert wins a tie
)


# house: t_9dbdf1af — the deployer seat's work item IS the reviewed open PR.
#
# The ship chain ends with the decider's ``VERDICT: go`` completion handing the
# card to the deployer seat (``hermes_cli.kanban_db.deployer_seat``): status
# ``ready``, ``assignee`` = the deployer profile, one ``deployer_handoff``
# event, and a verdict comment quoting the PR URL — the very signal
# ``active_pr`` exists to hold. Measured twice on the hermes-agent board
# (t_5f1679d2 rounds 3-4, t_624b33f2): the step-4 release list never learned
# ``deployer_handoff`` exists, so the seat whose entire job is to merge that
# open PR was refused *because the PR is open* — ~18 holds / ~9130 s in one
# cycle, ~3 holds / ~2224 s in the next, CI green and verdict go.
#
# The release is a STATE, not another event-kind tie in step 4: while the
# newest ``deployer_handoff`` names the card's current assignee and no later
# transition has moved the card off the seat, both implementer-seat holds are
# skipped — ``recent_success`` (the reviewer's completed run is not recent
# proof FOR THE DEPLOYER) and ``active_pr`` (the open PR is the deployer's
# work item, not a duplicate-work risk). Everything seat-blind keeps full
# precedence: the infrastructure/rate-limit cooldowns and ``blocker_auth``
# answer BEFORE the release (a doomed spawn is still doomed), and
# ``attach_backoff`` still answers after it (a deployer that cannot attach to
# its owner burns the same wall and slot as any other worker). A hand-off that
# names no deployer (malformed payload) never releases: fail closed, hold as
# before.
_DEPLOYER_SEAT_EVENT = "deployer_handoff"
# Transitions that move the card off the deployer seat: an operator/reviewer
# hand-off, changes sent back to the author, or the card re-entering review.
_SEAT_EXIT_EVENT_KINDS = ("assigned", "changes_requested", "review_reopened", "review_requested")


def _deployer_seat_active(conn: sqlite3.Connection, task_id: str,
                          assignee: Optional[str]) -> bool:
    """True while ``task_id`` sits in the deployer seat: the newest
    ``deployer_handoff`` event names ``assignee`` (case-insensitive, as
    :func:`hermes_cli.kanban_db.deployer_seat._apply_deployer_handoff` wrote
    it in the same transaction as the PR-quoting verdict comment) and no later
    seat-exit event has moved the card on. ``id`` ordering (insertion order),
    not timestamps: the seat-exit check must not mis-fire on a same-second
    transition the way a strict-after epoch compare would.
    """
    seat = conn.execute(
        "SELECT id, payload FROM task_events WHERE task_id = ? AND kind = ? "
        "ORDER BY id DESC LIMIT 1", (task_id, _DEPLOYER_SEAT_EVENT)).fetchone()
    if seat is None:
        return False
    deployer = _kb._json_dict(seat["payload"]).get("deployer")
    if not isinstance(deployer, str) or not deployer.strip() or not assignee:
        return False
    if deployer.strip().lower() != str(assignee).strip().lower():
        return False
    moved = conn.execute(
        f"SELECT 1 FROM task_events WHERE task_id = ? AND id > ? "
        f"AND kind IN ({', '.join('?' * len(_SEAT_EXIT_EVENT_KINDS))}) LIMIT 1",
        (task_id, int(seat["id"]), *_SEAT_EXIT_EVENT_KINDS)).fetchone()
    return moved is None


# Latest-run outcomes that RETIRE a ``last_failure_error`` auth/quota stamp:
# the run ended with its worker/reviewer having done its job (or crashed, where
# the stored text is context rather than diagnosis, #117097), so quota/auth
# text left on the task row by an EARLIER run is superseded history, not the
# current condition. A superseded stamp guarded healthy review cards forever
# (gpud t_75c0a3cb / t_d889f53e): no later failure re-stamped the row,
# ``unblock`` refuses non-blocked statuses, and this guard reason never matches
# the escalation sentinel, so nothing ever cleared it (t_b13a4839).
_RESPAWN_STAMP_SUPERSEDED = frozenset({
    "crashed",
    "completed",
    "review_requested",
    "changes_requested",
})


# house: t_fce58510 — owner-wire loss is infrastructure: respawn, never block the card
def check_respawn_guard(
    conn: sqlite3.Connection, task_id: str, *, lane: str = "ready",
    now: Optional[float] = None,
) -> Optional[str]:
    """Return a guard reason if ``task_id`` should NOT be re-spawned, else None.

    ``now`` is injectable for tests, matching :func:`hermes_cli.kanban_db_healer.heal_board`.
    It matters for ``"attach_backoff"`` specifically: the healer runs on its own clock, and a
    guard reading wall time behind its back makes the two disagree about how old a death is,
    which is how a bounded retry ladder gets held forever in a fake-clocked test.

    Called per ready/review row before any claim attempt. Priority order:
    ``"infrastructure_cooldown"`` (latest run is a ``spawn_failed`` the host
    refused — no restart-safe scope — within the cooldown; never counted),
    ``"rate_limit_cooldown"`` (latest run ``rate_limited`` within the cooldown;
    checked BEFORE ``blocker_auth`` because the requeue stamps a quota-flavored
    ``last_failure_error`` that would otherwise park the task forever — that
    path never increments ``consecutive_failures``), ``"blocker_auth"``
    (quota/auth pattern not yet retired by a superseding successful-handoff
    latest run; the breaker still trips eventually). The deployer seat
    releases BOTH ready-lane holds below (t_9dbdf1af,
    :func:`_deployer_seat_active`): a card whose newest ``deployer_handoff``
    names its current assignee IS the seat that must merge that open PR, so
    ``recent_success`` / ``active_pr`` are skipped for it while
    ``attach_backoff`` still guards it. Then, ready lane only:
    ``"recent_success"`` (completed run within the window, unless a
    re-queue event arrived after it — a deliberate re-run) and ``"active_pr"``
    (PR URL in a recent comment; re-spawning risks a duplicate PR — unless a
    handoff event at or after the comment names the profile that must work on
    that PR; review handoffs count on a same-second tie). The review lane skips
    the last two: they are the *inputs* to a review handoff. Finally, on BOTH
    lanes, ``"attach_backoff"`` — two consecutive runs that ended ``crashed``
    without ever receiving their owner's ``owner_admitted`` receipt, inside one
    short per-card window (:func:`_repeated_attach_failure`). It is checked last
    on purpose so no reason above changes precedence, and it covers the review
    lane too: a review worker that cannot attach burns the same ~300 s wall and
    the same spawn slot. Stale / dead claim
    locks are NOT a guard reason — the reclaim passes own those.
    """
    row = conn.execute(
        "SELECT last_failure_error, assignee FROM tasks WHERE id = ?",
        (task_id,),
    ).fetchone()
    if row is None:
        return None

    now = int(time.time() if now is None else now)

    # 1. Rate-limit cooldown — see docstring for why this precedes blocker_auth.
    #    LATEST run only: a newer crash/completion supersedes the rate-limit run.
    #    An infrastructure spawn refusal (#114720) shares the cooldown: the host
    #    condition is not the card's (its text may still say 403), so it retries
    #    forever, spaced, and reaches neither the breaker nor blocker_auth.
    #    A crash-path infrastructure death (t_fce58510: the owner-wire-loss exit code) carries
    #    the same flag under outcome ``crashed``, because that worker really did die. Keying on
    #    ``spawn_failed`` alone would let it respawn at tick rate forever — ready, claimed, dead
    #    in seconds — which is exactly the stampede this spacing exists to prevent.
    rl_cooldown = _kb._resolve_rate_limit_cooldown_seconds()
    latest_run = conn.execute(
        "SELECT outcome, ended_at, metadata FROM task_runs "
        "WHERE task_id = ? AND ended_at IS NOT NULL "
        "ORDER BY ended_at DESC, id DESC LIMIT 1",  # runs end on whole seconds: the later insert wins a tie
        (task_id,),
    ).fetchone()
    infrastructure = (latest_run is not None
                      and latest_run["outcome"] in ("spawn_failed", "crashed")
                      and bool(_kb._json_dict(latest_run["metadata"]).get("infrastructure")))
    ended_at = _kb._to_epoch(latest_run["ended_at"]) if latest_run is not None and infrastructure else None
    if rl_cooldown > 0 and ended_at is not None and (now - ended_at) < rl_cooldown:
        return "infrastructure_cooldown"
    if latest_run is not None and latest_run["outcome"] == "rate_limited":
        if rl_cooldown <= 0:
            # Cooldown disabled — respawn immediately, skipping blocker_auth so
            # the stamped rate-limit text doesn't re-trap the task.
            return None
        ended_at = _kb._to_epoch(latest_run["ended_at"])
        if ended_at is not None and (now - ended_at) < rl_cooldown:
            return "rate_limit_cooldown"
        # Cooldown elapsed — return early so blocker_auth doesn't catch the
        # stamped rate-limit text; this path intentionally retries forever
        # (spaced by the cooldown) until quota returns or a real run supersedes it.
        return None

    # 2. Quota / auth blocker: retrying immediately will not help.  A plain
    # crash is different: its persisted error includes the worker's last
    # captured output, which is context rather than a diagnosis and may contain
    # benign commands such as ``claude auth status`` (#117097). The same holds
    # for a stamp left by a SUPERSEDED run: once a later run ends as a
    # successful handoff (completed / review_requested / changes_requested),
    # the quota condition is history — keeping it parked healthy review cards
    # forever, because no failure re-stamped the row and ``unblock`` refuses
    # non-blocked statuses (t_b13a4839). An infrastructure spawn refusal is
    # never blocker_auth either: its text is the host's deferral, not this
    # card's wall (#114720) — it retries on the shared cooldown above.
    err = _kb._lossy_text(row["last_failure_error"])
    latest_outcome = latest_run["outcome"] if latest_run is not None else None
    if (err and latest_outcome not in _RESPAWN_STAMP_SUPERSEDED and not infrastructure
            and _RESPAWN_BLOCKER_RE.search(err)):
        return "blocker_auth"

    # Review-lane spawns stop here: a recent completed run and a fresh PR URL
    # are the canonical *inputs* to a review handoff, not duplicate-work signals.
    if lane == "review":
        # ...but a review worker that cannot attach to its owner costs the same
        # ~300 s wall and the same spawn slot as a ready-lane one, so the attach
        # backoff covers both lanes. It answers LAST in both: every reason above
        # keeps reporting exactly what it reported before this guard existed.
        if _repeated_attach_failure(conn, task_id, now):
            return ATTACH_BACKOFF_REASON
        return None

    # house: t_9dbdf1af — deployer-seat release (see _deployer_seat_active):
    # steps 3 and 4 are IMPLEMENTER-seat duplicate-work signals. A card whose
    # newest hand-off names its current assignee waits on a different seat to
    # act on that very PR — holding it is what starved PR #278 for hours. The
    # seat-blind walls above keep precedence; the attach backoff below still
    # applies to the deployer's own spawn deaths.
    if _deployer_seat_active(conn, task_id, row["assignee"]):
        if _repeated_attach_failure(conn, task_id, now):
            return ATTACH_BACKOFF_REASON
        return None

    # 3. Completed run within guard window. Exception: an explicit re-queue
    #    AFTER that success (done→ready drag, re-promotion, unblock, reclaim) is
    #    a deliberate "run it again" — otherwise a manual done→ready would sit
    #    silently held until the window elapses.
    success = max((t for t, _ in _rows_since(
        conn, "task_runs", task_id, now - _RESPAWN_GUARD_SUCCESS_WINDOW, "AND outcome = 'completed'")), default=None)
    if success is not None and not any(_rows_since(
            conn, "task_events", task_id, success, "AND kind IN ('status', 'promoted', 'unblocked', 'reclaimed')")):
        return "recent_success"

    # 4. GitHub PR URL in a recent comment — prior worker already opened a PR.
    #    Exception: a handoff AFTER the newest PR comment (operator reassign,
    #    reviewer changes_requested, review reopen) names the profile that must
    #    now work on THAT PR — a closer or the implementer finishing it, not a
    #    duplicate implementation (#111910). A crash/reclaim is not a handoff,
    #    so the worker that opened the PR is still not re-spawned against it.
    #    ``changes_requested`` / ``review_reopened`` write their PR-quoting
    #    reason comment in the SAME second as their event, and stamps are
    #    second-granularity: strict-after could never order the two, so those
    #    handoffs lift on a tie — the fail-closed tie deadlocked the whole
    #    review loop (t_b13a4839: 6/6 island cards + gpud t_50117016 held for
    #    1000+ ticks). An operator ``assigned`` is not causally linked to the
    #    comment, so it must still POSTDATE it, exactly as #111910 requires.
    pr_times = [t for t, c in _rows_since(conn, "task_comments", task_id, now - _RESPAWN_GUARD_PR_WINDOW,
                                          cols=", body", unreadable=now)  # duplicate-PR risk: fail closed
                if _RESPAWN_GUARD_PR_URL_RE.search(_kb._lossy_text(c["body"]) or "")]
    if pr_times:
        newest = max(pr_times)
        if any(_is_handoff_event(e["kind"], e["payload"])
               and (t > newest or e["kind"] != "assigned")
               for t, e in _rows_since(
                   conn, "task_events", task_id, newest,
                   "AND kind IN ('assigned', 'changes_requested', 'review_reopened')", cols=", kind, payload")):
            return None
        return "active_pr"

    # 5. Attach backoff — LAST, so every reason above keeps its current precedence and the
    #    healthy-card path pays one extra indexed two-row read and nothing else.
    if _repeated_attach_failure(conn, task_id, now):
        return ATTACH_BACKOFF_REASON
    return None


def _repeated_attach_failure(conn: sqlite3.Connection, task_id: str, now: int) -> bool:
    """True while ``task_id`` is inside its post-attach-failure backoff window.

    Holds the next dispatch for :data:`ATTACH_BACKOFF_SECONDS` (default 45 s, env
    ``HERMES_KANBAN_ATTACH_BACKOFF_SECONDS``) after the SECOND of two consecutive runs that
    both ended ``crashed`` without ever being admitted by their profile owner. The shape is
    deliberate:

    * **One death never slows anything.** The first retry keeps today's zero-backoff cadence —
      a single attach failure is usually a boot or a restart the next tick survives, which is
      exactly what the boot-aware ceiling (t_09402976) is for.
    * **Keyed per card, on consecutive same-class deaths.** A global rate would punish every
      card on a busy board for one profile's owner being down; the profile-level gates
      (``skipped_parked_profile``, the boot ceiling, the healer's owner-fault lane) already own
      that shape.
    * **Flat, expiring, and never sticky.** When the window passes, the card dispatches again on
      the next tick with no event to clear. Escalation belongs to the failure breaker and the
      healer ladder, not here.

    Both runs must be in the class, so one healthy run between two attach deaths resets the
    streak (evidence, not elapsed time — the same rule the healer's ladder follows). A newest
    death stamped in the FUTURE (clock skew, or a caller passing its own earlier clock) never
    arms the hold: an unreadable or impossible age fails open, exactly as the guard's other
    time reads do, because a backoff that cannot be dated must not stop a healthy card.
    """
    window = _kb._env_int(ATTACH_BACKOFF_ENV, ATTACH_BACKOFF_SECONDS)
    if window <= 0:
        return False
    runs = conn.execute(_NO_ADMISSION_RUNS_SQL, (task_id,)).fetchall()
    if len(runs) < 2:
        return False
    for run in runs:
        if run["outcome"] != "crashed" or run["admitted"]:
            return False
    ended_at = _kb._to_epoch(runs[0]["ended_at"])
    return ended_at is not None and 0 <= (now - ended_at) < window


_GUARD_TIME_COLS = {"task_runs": "ended_at", "task_events": "created_at", "task_comments": "created_at"}


def _rows_since(conn: sqlite3.Connection, table: str, task_id: str, since: int, where: str = "", *,
                cols: str = "", unreadable: Optional[int] = None) -> Iterator[tuple[int, Any]]:
    """``(epoch, row)`` for ``task_id``'s ``table`` rows timed at/after ``since``.
    SQLite sorts TEXT above every INTEGER, so the indexed range also returns every text stamp (written
    outside the mutators, #97455); those are decided on their parsed epoch. An unreadable time is
    dropped (never guards or lifts) unless the caller substitutes ``unreadable``."""
    col = _GUARD_TIME_COLS[table]
    sql = f"SELECT {col}{cols} FROM {table} WHERE task_id = ? {where} AND {col} >= ?"
    for row in conn.execute(sql, (task_id, since)):
        t = _kb._to_epoch(row[0])
        t = unreadable if t is None else t
        if t is not None and t >= since:
            yield t, row


def _is_handoff_event(kind: str, payload: Optional[str]) -> bool:
    """Only an ``assigned`` event that moves the card to a DIFFERENT profile is
    a handoff. A no-op re-assign (dev→dev via CLI/dashboard/``reassign
    --reclaim``), an unassign, or the dispatcher's own
    ``kanban.default_assignee`` write would otherwise lift ``active_pr`` for
    the very implementer that opened the PR. Events without ``from`` (written
    before it was recorded) are not trusted as handoffs — fail closed."""
    if kind != "assigned":
        return True
    data = _kb._json_or(payload, {})
    if not isinstance(data, dict) or data.get("source") == "kanban.default_assignee":
        return False
    to = data.get("assignee")
    return bool(to) and "from" in data and data["from"] != to


# Late-bound origin namespace (see module docstring); imported LAST so this
# module is fully populated before ``kanban_db`` imports from it.
from hermes_cli import kanban_db as _kb
