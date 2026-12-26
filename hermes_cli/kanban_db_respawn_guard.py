"""Respawn guard: the per-card decision whether a ready/review task may be
re-spawned on this tick.

Split out of ``hermes_cli.kanban_db_dispatch``; origin-resident helpers are
reached late-bound via ``_kb`` (import-cycle breaking) so monkeypatching
``kanban_db.<name>`` keeps working. ``kanban_db_dispatch`` re-imports
:func:`check_respawn_guard` at the bottom of the module — callers and tests
keep reading/patching ``kanban_db_dispatch.check_respawn_guard``.
"""

from __future__ import annotations

import re
import sqlite3
import time
from typing import Any
from typing import Iterator
from typing import Optional

# Patterns in a failed run's recorded error that indicate a quota / auth
# blocker. These errors won't resolve by retrying immediately — auto-block
# instead. The auth family is a curated list, not an open `auth\w*` stem: that
# stem also matched ordinary English words like "author"/"authored"/
# "authoring"/"authoritative" in worker progress prose, parking a healthy card
# forever (#117009).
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


def check_respawn_guard(
    conn: sqlite3.Connection, task_id: str, *, lane: str = "ready",
) -> Optional[str]:
    """Return a guard reason if ``task_id`` should NOT be re-spawned, else None.

    Called per ready/review row before any claim attempt. Priority order:
    ``"infrastructure_cooldown"`` (latest run is a ``spawn_failed`` the host
    refused — no restart-safe scope — within the cooldown; never counted),
    ``"rate_limit_cooldown"`` (latest run ``rate_limited`` within the cooldown;
    checked BEFORE ``blocker_auth`` because the run's own recorded error is
    quota-flavored and would otherwise park the task forever — that path never
    increments ``consecutive_failures``), ``"blocker_auth"`` (the evidence
    picked by ``_blocker_evidence`` matches a quota/auth pattern while the
    task's ``last_failure_error`` stamp still stands — ``unblock_task``,
    ``complete_task`` or ``assign_task`` to a different profile NULLs the stamp, and a cleared
    stamp is the operator's "retry"; the breaker still trips eventually), then
    for the ready lane only ``"recent_success"`` (completed run within the window, unless
    a re-queue event arrived after it — a deliberate re-run) and ``"active_pr"``
    (PR URL in a recent comment; re-spawning risks a duplicate PR — unless a
    handoff event followed the comment: the named profile must work on that
    PR). The review lane skips those two — they are the *inputs* to a review
    handoff — and applies ``"verdict_parked"`` instead: the newest review
    handoff is a terminal self-park awaiting a human gate (see
    :func:`_review_verdict_park`). Stale / dead claim locks are NOT a guard
    reason — the reclaim passes own those.
    """
    row = conn.execute(
        "SELECT last_failure_error FROM tasks WHERE id = ?",
        (task_id,),
    ).fetchone()
    if row is None:
        return None

    now = int(time.time())

    # 1. Rate-limit cooldown — see docstring for why this precedes blocker_auth.
    #    LATEST run only: a newer crash/completion supersedes the rate-limit run.
    #    An infrastructure spawn refusal (#114720) shares the cooldown: the host
    #    condition is not the card's (its text may still say 403), so it retries
    #    forever, spaced, and reaches neither the breaker nor blocker_auth.
    rl_cooldown = _kb._resolve_rate_limit_cooldown_seconds()
    latest_run = conn.execute(
        "SELECT outcome, ended_at, metadata, error FROM task_runs "
        "WHERE task_id = ? AND ended_at IS NOT NULL "
        "ORDER BY ended_at DESC, id DESC LIMIT 1",  # runs end on whole seconds: the later insert wins a tie
        (task_id,),
    ).fetchone()
    infrastructure = (latest_run is not None and latest_run["outcome"] == "spawn_failed"
                      and bool(_kb._json_dict(latest_run["metadata"]).get("infrastructure")))
    ended_at = _kb._to_epoch(latest_run["ended_at"]) if infrastructure else None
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

    # 2. Quota / auth blocker: retrying immediately will not help.  The text
    #    judged is normally the LATEST ended run's own ``error`` (fallbacks in
    #    ``_blocker_evidence``), not the task-level ``last_failure_error``:
    #    that stamp is only written on failures and cleared only on success,
    #    unblock, a manual reclaim, reassignment or a board transfer, so a later run ending ``blocked``/
    #    ``review_requested``/``changes_requested`` leaves a stale quota
    #    string parked over evidence that no longer holds it (#119070).  The
    #    stamp still gates the match (``_blocker_evidence`` returns None while
    #    it is NULL) because NULLing it is the operator's "retry"; without the
    #    gate, a cleared task would re-park on the same run's error with no CLI
    #    escape left.  A plain crash is different: its
    #    persisted error includes the worker's last captured output, which is
    #    context rather than a diagnosis and may contain benign commands such
    #    as ``claude auth status`` (#117097).
    err = _blocker_evidence(row["last_failure_error"], latest_run)
    latest_outcome = latest_run["outcome"] if latest_run is not None else None
    if err and latest_outcome != "crashed" and not infrastructure and _RESPAWN_BLOCKER_RE.search(err):
        return "blocker_auth"

    # The review lane skips the two ready-lane guards below: a recent completed
    # run and a fresh PR URL are the canonical *inputs* to a review handoff,
    # not duplicate-work signals. Its own guard is the verdict park — a card
    # whose newest review handoff is a terminal self-park has no review work
    # left for the dispatcher (re-claiming it re-spawns the profile that just
    # finished, every tick, forever).
    if lane == "review":
        return _review_verdict_park(conn, task_id)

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
    pr_times = [t for t, c in _rows_since(conn, "task_comments", task_id, now - _RESPAWN_GUARD_PR_WINDOW,
                                          cols=", body", unreadable=now)  # duplicate-PR risk: fail closed
                if _RESPAWN_GUARD_PR_URL_RE.search(_kb._lossy_text(c["body"]) or "")]
    if pr_times:
        # Strictly after: a same-second tie stays guarded (fail closed).
        if any(_is_handoff_event(e["kind"], e["payload"]) for _, e in _rows_since(
                conn, "task_events", task_id, max(pr_times),
                "AND kind IN ('assigned', 'changes_requested', 'review_reopened')", cols=", kind, payload", strict=True)):
            return None
        return "active_pr"

    return None


# Event kinds that mean a human or the board deliberately moved the card on
# AFTER a park handoff: the verdict is stale and dispatch resumes. Dispatcher
# bookkeeping (``respawn_guarded``, ``worker_result``, ``commented``, ...) is
# deliberately absent — it is not a state change, and the guard's own (deduped)
# event must not lift the park it wrote.
_VERDICT_PARK_INVALIDATORS = (
    "changes_requested",
    "assigned",
    "unblocked",
    "reclaimed",
    "promoted",
    "status",
    "review_reopened",
    "dependency_wait",
)


def _review_verdict_park(conn: sqlite3.Connection, task_id: str) -> Optional[str]:
    """``"verdict_parked"`` when ``task_id``'s newest review handoff is a
    terminal self-park; ``None`` otherwise (fail open — dispatch as before).

    ``review_dispatch`` re-claims every unclaimed ``review`` row each tick, so
    a card parked for a human gate (JD sign-off after QA PASS) was
    indistinguishable from one awaiting its first review and got re-spawned —
    and re-parked — forever (board card t_3ebc7a00; production t_f4800267
    needed four manual orchestrator reclaims in one day, and QA worked around
    the loop by blocking the card). The structural signal is a SELF-handoff:
    the run that wrote the newest ``review_requested`` event carries the named
    reviewer's own profile (qa parks -> ``reviewer == "qa"``) and was claimed
    from ``review``. Re-dispatching that card would re-spawn the profile that
    just finished — churn by definition. Cross-profile handoffs (dev->reviewer,
    reviewer->qa) are real review work and stay dispatchable; a
    ``reviewer=None`` handoff (first review, no provenance) and an implementer
    ready-lane handoff that resolved to the actor's own profile (a provenance
    defect, not a verdict) keep the pre-existing behavior. Any deliberate
    invalidator event after the park lifts it; events are append-only, so once
    lifted the park stays lifted for that handoff — a crash-retry after a
    deliberate resume keeps working.
    """
    event = conn.execute(
        "SELECT id, run_id, payload FROM task_events "
        "WHERE task_id = ? AND kind = 'review_requested' "
        "ORDER BY id DESC LIMIT 1",
        (task_id,),
    ).fetchone()
    if event is None or event["run_id"] is None:
        return None
    reviewer = _kb._json_dict(event["payload"]).get("reviewer")
    if not isinstance(reviewer, str) or not reviewer.strip():
        return None
    run = conn.execute(
        "SELECT profile FROM task_runs WHERE id = ?", (event["run_id"],),
    ).fetchone()
    if run is None:
        return None
    reviewer = _kb._canonical_assignee(reviewer)
    if _kb._canonical_assignee(run["profile"]) != reviewer:
        # Cross-profile handoff: real review work — dispatch the named reviewer.
        return None
    # The park must be the review lane's own output: the handing-off run was
    # claimed from ``review``. A never-claimed (synthesized) handoff has no
    # claimed event for its run and fails open here.
    claimed = _kb._latest_event(conn, task_id, "claimed", event["run_id"])
    if claimed is None or _kb._json_dict(claimed["payload"]).get("source_status") != "review":
        return None
    placeholders = ",".join("?" * len(_VERDICT_PARK_INVALIDATORS))
    lifted = conn.execute(
        "SELECT 1 FROM task_events WHERE task_id = ? AND id > ? "
        f"AND kind IN ({placeholders}) LIMIT 1",
        (task_id, event["id"], *_VERDICT_PARK_INVALIDATORS),
    ).fetchone()
    return None if lifted is not None else "verdict_parked"


def _append_guard_event(conn: sqlite3.Connection, task_id: str, reason: str) -> None:
    """Write the dispatcher's ``respawn_guarded`` row for *reason*, at the
    cadence the reason earns. The time-boxed reasons (``blocker_auth``,
    ``recent_success``, ``active_pr``) restate every tick, so ``hermes kanban
    tail`` keeps showing why the card looks stuck; the verdict park never
    expires on its own — only an invalidator event lifts it — so it follows
    the ``skipped_nonspawnable`` write-once cadence (#122422): one row per
    parking episode, repeated only when something else happened on the card
    since. Owns its write transaction: the dedup read and the append commit
    together."""
    with _kb.write_txn(conn):
        if reason != "verdict_parked":
            _kb._append_event(conn, task_id, "respawn_guarded", {"reason": reason})
            return
        last = conn.execute(
            "SELECT kind, payload FROM task_events WHERE task_id = ? "
            "ORDER BY created_at DESC, id DESC LIMIT 1", (task_id,),
        ).fetchone()
        if (last is None or last["kind"] != "respawn_guarded"
                or last["payload"] != _kb._json_or_null({"reason": reason})):
            _kb._append_event(conn, task_id, "respawn_guarded", {"reason": reason})


_GUARD_TIME_COLS = {"task_runs": "ended_at", "task_events": "created_at", "task_comments": "created_at"}

# Failing outcomes whose ``_record_task_failure`` path stamps ``last_failure_error`` together
# with closing the run: when such a run carries no text of its own, the stamp stands in for it.
_STAMPING_OUTCOMES = frozenset({"spawn_failed", "timed_out", "gave_up"})


def _blocker_evidence(stamp: Any, latest_run: Optional[sqlite3.Row]) -> Optional[str]:
    """Text that may still claim a quota/auth blocker, or None.

    None while the stamp is cleared (the operator's retry latch). Otherwise the latest ended run's
    own ``error``; the stamp stands in when there is no ended run at all (boards migrated from
    ``last_spawn_error``) or the latest run is a stamping failure that recorded no text."""
    if stamp is None:
        return None
    if latest_run is None:
        return _kb._lossy_text(stamp)
    if latest_run["error"] is not None:
        return _kb._lossy_text(latest_run["error"])
    return _kb._lossy_text(stamp) if latest_run["outcome"] in _STAMPING_OUTCOMES else None


def _rows_since(conn: sqlite3.Connection, table: str, task_id: str, since: int, where: str = "", *,
                cols: str = "", strict: bool = False, unreadable: Optional[int] = None) -> Iterator[tuple[int, Any]]:
    """``(epoch, row)`` for ``task_id``'s ``table`` rows timed at/after ``since`` (after, if ``strict``).
    SQLite sorts TEXT above every INTEGER, so the indexed range also returns every text stamp (written
    outside the mutators, #97455); those are decided on their parsed epoch. An unreadable time is
    dropped (never guards or lifts) unless the caller substitutes ``unreadable``."""
    col = _GUARD_TIME_COLS[table]
    sql = f"SELECT {col}{cols} FROM {table} WHERE task_id = ? {where} AND {col} {'>' if strict else '>='} ?"
    for row in conn.execute(sql, (task_id, since)):
        t = _kb._to_epoch(row[0])
        t = unreadable if t is None else t
        if t is not None and (t > since if strict else t >= since):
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


from hermes_cli import kanban_db as _kb
