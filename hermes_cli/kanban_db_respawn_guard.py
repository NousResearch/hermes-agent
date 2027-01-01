"""Respawn guard: the per-card decision whether a ready/review task may be
re-spawned on this tick.

Split out of ``hermes_cli.kanban_db_dispatch``; origin-resident helpers are
reached late-bound via ``_kb`` (import-cycle breaking) so monkeypatching
``kanban_db.<name>`` keeps working. ``kanban_db_dispatch`` re-imports
:func:`check_respawn_guard` at the bottom of the module — callers and tests
keep reading/patching ``kanban_db_dispatch.check_respawn_guard``.

A provider quota wall is not the card's failure: the run is requeued without
counting a failure and the guard spaces the next attempt. Two rules replace
the old fixed cooldown:

* the provider's own reset instant, when the failed run recorded one, is honoured;
* otherwise the hold doubles per consecutive quota-wall run up to a ceiling.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import sqlite3
import time
from typing import Any
from typing import Iterator
from typing import Optional

logger = logging.getLogger(__name__)

# Failure reasons eligible for reset-instant holds and exponential backoff (exit 75 also covers
# transient timeouts, 5xx server errors, and overload, which must stay on the flat cooldown).
_QUOTA_BACKOFF_REASONS = frozenset({"rate_limit", "upstream_rate_limit", "billing"})
_QUOTA_TEXT_RE = re.compile(
    r"\b(rate[\s_\-]?limit|429|402|quota|billing|usage[\s_\-]?(?:limit|window)|"
    r"daily[\s_\-]?limit|weekly[\s_\-]?limit|credits?\s+exhausted|too\s+many\s+requests)\b",
    re.IGNORECASE,
)
_TEMPORARY_TEXT_RE = re.compile(
    r"\b(500|502|503|504|529|overloaded|server[\s_\-]?error|service[\s_\-]?unavailable|"
    r"bad[\s_\-]?gateway|timed?[\s_\-]?out|timeout|temporarily[\s_\-]?unavailable)\b",
    re.IGNORECASE,
)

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

# Cooldown after a rate-limited (quota-wall) requeue before re-spawning. Without
# it the task would re-spawn on the very next tick and bounce off the same quota
# wall, burning a worker slot every tick for hours. Overridable via
# ``HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS``.
DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS = 300  # 5 minutes

# A quota wall that keeps returning must not be probed at the base cooldown for days: the hold
# doubles per consecutive rate-limited run and stops widening here. A weekly plan window then
# costs a handful of spaced attempts instead of one every few minutes.
DEFAULT_RATE_LIMIT_MAX_COOLDOWN_SECONDS = 21600  # 6 hours

# A provider that names when its window reopens ("resets Nov 20, 3pm (Asia/Tokyo)") is held to
# that instant instead of a guessed backoff. A hint further out than this is not trusted.
DEFAULT_RATE_LIMIT_RESET_MAX_SECONDS = 1209600  # 14 days


def _resolve_rate_limit_max_cooldown_seconds() -> int:
    """``HERMES_KANBAN_RATE_LIMIT_MAX_COOLDOWN_SECONDS``, never below the base cooldown.

    A ceiling under the base would make the first hold the longest one.
    """
    ceiling = _kb._env_int("HERMES_KANBAN_RATE_LIMIT_MAX_COOLDOWN_SECONDS",
                           DEFAULT_RATE_LIMIT_MAX_COOLDOWN_SECONDS)
    return max(ceiling, _kb._resolve_rate_limit_cooldown_seconds())


def _resolve_rate_limit_reset_max_seconds() -> int:
    """``HERMES_KANBAN_RATE_LIMIT_RESET_MAX_SECONDS`` else the class constant."""
    return _kb._env_int("HERMES_KANBAN_RATE_LIMIT_RESET_MAX_SECONDS", DEFAULT_RATE_LIMIT_RESET_MAX_SECONDS)

# Within this window a GitHub PR URL in a comment blocks re-spawn.
_RESPAWN_GUARD_PR_WINDOW = 86400  # 24 hours

_RESPAWN_GUARD_PR_URL_RE = re.compile(
    r"https?://github\.com/[^/\s]+/[^/\s]+/pull/\d+",
    re.IGNORECASE,
)


def _iso_utc(epoch: float) -> str:
    """``YYYY-MM-DDTHH:MM:SSZ`` for board copy (no locale, no local-time guess)."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(float(epoch)))


def _finite_positive_float(value: Any) -> Optional[float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fval = float(value)
        if math.isfinite(fval) and fval > 0:
            return fval
    return None


def _run_worker_result(
    conn: sqlite3.Connection, task_id: str, run_id: int,
) -> tuple[dict[str, Any], Optional[float], bool]:
    """``(payload, created_at_epoch, exists)`` for ``run_id``'s newest ``worker_result`` event."""
    row = conn.execute(
        "SELECT payload, created_at FROM task_events WHERE task_id = ? AND run_id = ? "
        "AND kind = 'worker_result' ORDER BY id DESC LIMIT 1",
        (task_id, run_id),
    ).fetchone()
    if row is None:
        return {}, None, False
    return _kb._json_dict(row["payload"]), _kb._to_epoch(row["created_at"]), True


def _run_claimed_route(
    conn: sqlite3.Connection, task_id: str, run_id: int,
) -> tuple[bool, Optional[str], Optional[str], Optional[str]]:
    """``(has_override_snapshot, assignee, provider_override, model_override)`` from ``claimed``."""
    row = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND run_id = ? "
        "AND kind = 'claimed' ORDER BY id DESC LIMIT 1",
        (task_id, run_id),
    ).fetchone()
    if row is None:
        return False, None, None, None
    payload = _kb._json_dict(row["payload"])
    has_overrides = "provider_override" in payload or "model_override" in payload
    return (
        has_overrides,
        payload.get("assignee"),
        payload.get("provider_override"),
        payload.get("model_override"),
    )


def _run_log_offset(conn: sqlite3.Connection, task_id: str, run_id: int) -> Optional[int]:
    """Byte offset recorded at launch on ``spawned`` for ``run_id``, or None."""
    row = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND run_id = ? "
        "AND kind = 'spawned' ORDER BY id DESC LIMIT 1",
        (task_id, run_id),
    ).fetchone()
    if row is None:
        return None
    offset = _kb._json_dict(row["payload"]).get("log_offset")
    if isinstance(offset, int) and not isinstance(offset, bool) and offset >= 0:
        return offset
    return None


def _attempt_log_text(
    conn: Optional[sqlite3.Connection], task_id: str, run_id: Optional[int],
    run_started_at: Optional[float], *, board: Optional[str] = None,
) -> str:
    """Return ONLY the current attempt's worker-log text (never prior attempts' output)."""
    if run_id is None:
        return ""
    log_offset = _run_log_offset(conn, task_id, run_id) if conn is not None else None
    if log_offset is not None:
        from hermes_cli.kanban_worker_log import read_worker_log_from_offset
        return read_worker_log_from_offset(task_id, log_offset, board=board)
    if run_started_at is None:
        return ""
    try:
        log_mtime = _kb.worker_log_path(task_id, board=board).stat().st_mtime
    except (OSError, ValueError):  # ValueError: the id names no log file
        return ""
    if log_mtime < run_started_at:
        return ""
    from hermes_cli.kanban_db_dispatch import _worker_final_output
    return _worker_final_output(task_id, board=board)


def _is_temporary_failure(failure_reason: Any, texts: list[str]) -> bool:
    """True for transient non-quota exit-75 failures (5xx, timeout, overloaded) -> flat cooldown."""
    if isinstance(failure_reason, str) and failure_reason.strip():
        return failure_reason.strip() not in _QUOTA_BACKOFF_REASONS
    combined = " ".join(t for t in texts if t)
    if not combined:
        return False
    return bool(_TEMPORARY_TEXT_RE.search(combined) and not _QUOTA_TEXT_RE.search(combined))


def _resolve_run_id(conn: sqlite3.Connection, task_id: str, run_id: Optional[int]) -> Optional[int]:
    if run_id is not None:
        return int(run_id)
    current = _kb._current_run_id(conn, task_id)
    if current is not None:
        return int(current)
    closed = conn.execute(
        "SELECT id FROM task_runs WHERE task_id = ? AND ended_at IS NOT NULL "
        "ORDER BY ended_at DESC, id DESC LIMIT 1",
        (task_id,),
    ).fetchone()
    return int(closed["id"]) if closed is not None else None


def _agent_route_fingerprint(agent: Any) -> Optional[str]:
    """Digest of the agent's configured model and fallback settings, or None when unreadable.

    A card with no model of its own runs on these, so changing them moves the card off the provider
    that refused it. Only a digest is stored: these settings may hold an API key.
    """
    from hermes_cli.config_effective import load_user_config_effective
    from hermes_cli.profiles import get_profile_dir

    try:
        cfg = load_user_config_effective(get_profile_dir(str(agent)) / "config.yaml")
    except (OSError, ValueError) as exc:
        logger.debug("kanban: model settings of agent %s unreadable: %s", agent, exc)
        return None
    route = {key: cfg.get(key) for key in ("model", "fallback_providers", "fallback")}
    return hashlib.sha256(json.dumps(route, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _run_route_snapshot(
    conn: sqlite3.Connection, task_id: str, run_id: int, wr_payload: dict[str, Any],
) -> dict[str, Any]:
    """Provider, model, and agent that executed ``run_id`` (for lifting holds on route change)."""
    has_ov, cl_agent, cl_po, cl_mo = _run_claimed_route(conn, task_id, run_id)
    trow = conn.execute(
        "SELECT assignee, provider_override, model_override FROM tasks WHERE id = ?", (task_id,),
    ).fetchone()
    rrow = conn.execute("SELECT profile FROM task_runs WHERE id = ?", (run_id,)).fetchone()
    agent = cl_agent or (rrow["profile"] if rrow else None) or wr_payload.get("agent")
    if agent is None and trow is not None:
        agent = trow["assignee"]
    out: dict[str, Any] = {}
    if agent is not None:
        out["rate_limit_agent"] = agent
        if (fingerprint := _agent_route_fingerprint(agent)) is not None:
            out["rate_limit_agent_route"] = fingerprint
    if has_ov:
        out["rate_limit_provider_override"] = cl_po
        out["rate_limit_model_override"] = cl_mo
    elif trow is not None:
        out["rate_limit_provider_override"] = trow["provider_override"]
        out["rate_limit_model_override"] = trow["model_override"]
    for src_key, dst_key in (("provider", "rate_limit_provider"), ("model", "rate_limit_model")):
        val = wr_payload.get(src_key)
        if isinstance(val, str) and val:
            out[dst_key] = val
    return out


def _record_rate_limit_reset(
    conn: Optional[sqlite3.Connection], task_id: str, dead: Any, *, board: Optional[str] = None,
) -> None:
    """Stamp route, ``failure_reason``, and ``quota_resets_at`` onto a rate-limited booking."""
    if conn is not None:
        run_id = _resolve_run_id(conn, task_id, None)
        if run_id is not None:
            wr_payload, _, _ = _run_worker_result(conn, task_id, run_id)
            dead.event_payload.update(_run_route_snapshot(conn, task_id, run_id, wr_payload))
            reason = wr_payload.get("failure_reason")
            if isinstance(reason, str) and reason.strip():
                dead.event_payload["failure_reason"] = reason.strip()
    resets_at, is_temp = _inspect_rate_limit_evidence(conn, task_id, board=board)
    if is_temp:
        return
    if resets_at is not None:
        now = time.time()
        stored = math.ceil(resets_at) if resets_at > now else int(resets_at)
        dead.event_payload["quota_resets_at"] = stored
        if resets_at > now:
            dead.error_text += f" — estimated route recovery at {_iso_utc(resets_at)}"


def _inspect_rate_limit_evidence(
    conn: Optional[sqlite3.Connection], task_id: str, *, board: Optional[str] = None,
    run_id: Optional[int] = None,
) -> tuple[Optional[float], bool]:
    """Single-pass read of one run's ``(reset_epoch_or_None, is_temporary_failure)``."""
    from agent.retry_utils import reset_instant_from_message

    now = time.time()
    horizon = _resolve_rate_limit_reset_max_seconds()
    texts: list[str] = []
    anchor = now
    run_started_at = None
    has_worker_result = False
    failure_reason = None
    if conn is not None:
        run_id = _resolve_run_id(conn, task_id, run_id)
        if run_id is not None:
            ended = conn.execute(
                "SELECT started_at, ended_at FROM task_runs WHERE id = ?", (run_id,),
            ).fetchone()
            run_started_at = _kb._to_epoch(ended["started_at"]) if ended is not None else None
            ended_at = _kb._to_epoch(ended["ended_at"]) if ended is not None else None
            payload, event_at, has_worker_result = _run_worker_result(conn, task_id, run_id)
            anchors = [t for t in (event_at, ended_at) if t is not None]
            if anchors:
                anchor = min(anchors)
            failure_reason = payload.get("failure_reason")
            if _is_temporary_failure(failure_reason, []):
                return None, True
            if payload.get("failure_resets_at_cleared") is True:
                # The worker cleared the reset on purpose (a local retry timer reopens first);
                # the reset sentence in its text must not re-assert the dismissed window.
                return None, False
            for key in ("failure_resets_at", "resets_at", "quota_resets_at"):
                val = _finite_positive_float(payload.get(key))
                if val is not None:
                    # A structured reset that already passed must return directly so the guard
                    # releases immediately instead of falling through to message text.
                    if val <= now:
                        return val, False
                    return (val if (val - anchor) <= horizon else None), False
            if isinstance(payload.get("last_output"), str):
                texts.append(payload["last_output"])
    if not has_worker_result and run_id is not None:
        log_text = _attempt_log_text(conn, task_id, run_id, run_started_at, board=board)
        if log_text:
            texts.append(log_text)
    if _is_temporary_failure(failure_reason, texts):
        return None, True
    for text in texts:
        instant = reset_instant_from_message(text, now=anchor)
        if instant is not None and 0 < instant - anchor <= horizon:
            return instant, False
    return None, False


def _rate_limit_reset_hint(
    conn: Optional[sqlite3.Connection], task_id: str, *, board: Optional[str] = None,
    run_id: Optional[int] = None,
) -> Optional[float]:
    """Epoch the failed run's provider said its usage window reopens, or None."""
    resets_at, _ = _inspect_rate_limit_evidence(conn, task_id, board=board, run_id=run_id)
    return resets_at


def _run_route_key(row: sqlite3.Row) -> tuple[Any, Any, Any]:
    meta = _kb._json_dict(row["metadata"])
    agent = meta.get("rate_limit_agent") or row["profile"]
    provider = meta.get("rate_limit_provider_override") or meta.get("rate_limit_provider")
    model = meta.get("rate_limit_model_override") or meta.get("rate_limit_model")
    return (agent, provider, model)


def _rate_limit_route_changed(
    conn: sqlite3.Connection, task_id: str, latest_run: sqlite3.Row,
) -> bool:
    """True when the task's agent, provider, or model changed since ``latest_run`` hit the limit."""
    trow = conn.execute(
        "SELECT assignee, provider_override, model_override FROM tasks WHERE id = ?", (task_id,),
    ).fetchone()
    if trow is None:
        return False
    meta = _kb._json_dict(latest_run["metadata"])
    run_id = int(latest_run["id"])
    has_cl_ov, cl_agent, cl_po, cl_mo = _run_claimed_route(conn, task_id, run_id)
    run_agent = meta.get("rate_limit_agent") or cl_agent or latest_run["profile"]
    if run_agent is not None and trow["assignee"] != run_agent:
        return True
    if (old_route := meta.get("rate_limit_agent_route")) is not None:
        new_route = _agent_route_fingerprint(run_agent)
        if new_route is not None and new_route != old_route:
            return True
    cur_po, cur_mo = trow["provider_override"], trow["model_override"]
    rt_p, rt_m = meta.get("rate_limit_provider"), meta.get("rate_limit_model")
    if "rate_limit_provider_override" in meta or "rate_limit_model_override" in meta:
        old_po, old_mo = meta.get("rate_limit_provider_override"), meta.get("rate_limit_model_override")
        has_ov = True
    else:
        old_po, old_mo, has_ov = cl_po, cl_mo, has_cl_ov
    if has_ov:
        if (cur_po, cur_mo) == (old_po, old_mo):
            return False
        # Pinning the exact same resolved runtime (provider, model) that just failed is a no-op.
        if rt_p and rt_m and (cur_po, cur_mo) == (rt_p, rt_m):
            return False
        return True
    # Legacy/direct-SQL run with no claimed snapshot: lift if an override was set after run start.
    started_at = _kb._to_epoch(latest_run["started_at"]) if "started_at" in latest_run.keys() else None
    if started_at is None:
        started_at = _kb._to_epoch(latest_run["ended_at"])
    if started_at is not None and any(
        _rows_since(conn, "task_events", task_id, int(started_at), "AND kind = 'model_override_set'")
    ):
        if rt_p and rt_m and (cur_po, cur_mo) == (rt_p, rt_m):
            return False
        return True
    return False


def _unblocked_since_limit(conn: sqlite3.Connection, task_id: str, run_id: int) -> bool:
    """True when someone unblocked the card after ``run_id`` was booked as rate-limited.

    That is the "I topped up, retry now" action: provider, model and agent all stay the same, so
    no other signal lifts the hold. Ordered by event id (timestamps tie within a second); a
    ``scheduled`` park waking on its own timer says nothing about quota and does not count.
    """
    from hermes_cli.kanban_db_schedule import SCHEDULED_WAKE_REASON

    rows = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'unblocked' AND id > ("
        "SELECT MAX(id) FROM task_events WHERE task_id = ? AND run_id = ? AND kind = 'rate_limited')",
        (task_id, task_id, run_id),
    )
    return any(_kb._json_dict(row["payload"]).get("reason") != SCHEDULED_WAKE_REASON for row in rows)


def _rate_limit_streak(
    conn: sqlite3.Connection, task_id: str, *, route: Optional[tuple[Any, Any, Any]] = None,
    limit: int = 12,
) -> int:
    """Consecutive quota/billing ``rate_limited`` runs at the newest closed run on the same route."""
    rows = conn.execute(
        "SELECT id, profile, outcome, metadata FROM task_runs "
        "WHERE task_id = ? AND ended_at IS NOT NULL "
        "ORDER BY ended_at DESC, id DESC LIMIT ?",
        (task_id, max(1, int(limit))),
    ).fetchall()
    streak = 0
    for row in rows:
        if row["outcome"] != "rate_limited":
            break
        meta = _kb._json_dict(row["metadata"])
        reason = meta.get("failure_reason")
        if isinstance(reason, str) and reason.strip() and reason.strip() not in _QUOTA_BACKOFF_REASONS:
            break
        if route is not None and _run_route_key(row) != route:
            break
        streak += 1
    return streak


def rate_limit_hold(
    conn: sqlite3.Connection, task_id: str, latest_run, now: int, base_cooldown: int,
    *, board: Optional[str] = None,
) -> Optional[str]:
    """``"rate_limit_cooldown"`` while a provider-wall run's next attempt is still held, else None.

    Lifted immediately if the operator switched the task's agent, provider, or model, or unblocked
    the card. Temporary failures (timeouts, 5xx server errors, overload) stay on the flat
    ``base_cooldown``. Quota and billing failures honour a recorded reset instant (releasing once it
    passed, but a card that keeps hitting the limit never retries faster than ``base_cooldown``) and
    otherwise double per consecutive quota-wall run up to ``rate_limit_max_cooldown_seconds``.
    """
    ended_at = _kb._to_epoch(latest_run["ended_at"])
    if ended_at is None:
        return None
    if (_rate_limit_route_changed(conn, task_id, latest_run)
            or _unblocked_since_limit(conn, task_id, int(latest_run["id"]))):
        return None
    meta = _kb._json_dict(latest_run["metadata"])
    meta_reason = meta.get("failure_reason")
    if isinstance(meta_reason, str) and meta_reason.strip():
        if meta_reason.strip() not in _QUOTA_BACKOFF_REASONS:
            return "rate_limit_cooldown" if (now - ended_at) < base_cooldown else None
    resets_at = _finite_positive_float(meta.get("quota_resets_at"))
    if resets_at is None:
        resets_at, is_temp = _inspect_rate_limit_evidence(
            conn, task_id, board=board, run_id=int(latest_run["id"]),
        )
        if is_temp:
            return "rate_limit_cooldown" if (now - ended_at) < base_cooldown else None
    streak = _rate_limit_streak(conn, task_id, route=_run_route_key(latest_run))
    if resets_at is not None:
        horizon = _resolve_rate_limit_reset_max_seconds()
        if now >= resets_at:
            # A per-minute limit announces a reset seconds away on every 429; once the retry hit it
            # again, honouring only that would spawn a worker on every tick.
            return "rate_limit_cooldown" if streak > 1 and (now - ended_at) < base_cooldown else None
        if 0 < resets_at - now <= horizon:
            return "rate_limit_cooldown"
    hold = base_cooldown
    ceiling = _resolve_rate_limit_max_cooldown_seconds()
    for _ in range(max(0, streak - 1)):
        if hold >= ceiling:
            break
        hold = min(hold * 2, ceiling)
    return "rate_limit_cooldown" if (now - ended_at) < hold else None


def check_respawn_guard(
    conn: sqlite3.Connection, task_id: str, *, lane: str = "ready",
    board: Optional[str] = None,
) -> Optional[str]:
    """Return a guard reason if ``task_id`` should NOT be re-spawned, else None.

    Called per ready/review row before any claim attempt. Priority order:
    ``"infrastructure_cooldown"`` (latest run is a ``spawn_failed`` the host
    refused — no restart-safe scope — or a ``crashed`` one its gateway never
    admitted, within the cooldown; counted only after too many stalls in a row),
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
        "SELECT id, profile, outcome, started_at, ended_at, metadata, error FROM task_runs "
        "WHERE task_id = ? AND ended_at IS NOT NULL "
        "ORDER BY ended_at DESC, id DESC LIMIT 1",  # runs end on whole seconds: the later insert wins a tie
        (task_id,),
    ).fetchone()
    infrastructure = (latest_run is not None and latest_run["outcome"] in ("spawn_failed", "crashed")
                      and not {"infrastructure", "infrastructure_exhausted"}.isdisjoint(
                          _kb._json_dict(latest_run["metadata"])))
    ended_at = _kb._to_epoch(latest_run["ended_at"]) if infrastructure else None
    if rl_cooldown > 0 and ended_at is not None and (now - ended_at) < rl_cooldown:
        return "infrastructure_cooldown"
    if latest_run is not None and latest_run["outcome"] == "rate_limited":
        if rl_cooldown <= 0:
            # Cooldown disabled — respawn immediately, skipping blocker_auth so
            # the stamped rate-limit text doesn't re-trap the task.
            return None
        # Hold elapsed returns None here (not a fall-through): the stamped quota text would
        # otherwise re-trap the task in ``blocker_auth``.
        return rate_limit_hold(conn, task_id, latest_run, now, rl_cooldown, board=board)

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
# event must not lift the park it wrote. ``assigned`` candidates are still
# filtered through ``_is_handoff_event``: a no-op re-assign, an unassign or the
# dispatcher's ``kanban.default_assignee`` fill-in stamps an ``assigned`` event
# too, and none of those is new review work.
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
    invalidator event after the park lifts it — an ``assigned`` row counts only
    as a handoff to a *different* profile (``_is_handoff_event``), since a
    no-op re-assign, an unassign or the ``kanban.default_assignee`` fill-in is
    not new review work. Events are append-only, so once lifted the park stays
    lifted for that handoff — a crash-retry after a deliberate resume keeps
    working.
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
    if _kb._retry_status_for_run(conn, task_id, event["run_id"]) != "review":
        return None
    placeholders = ",".join("?" * len(_VERDICT_PARK_INVALIDATORS))
    rows = conn.execute(
        "SELECT kind, payload FROM task_events WHERE task_id = ? AND id > ? "
        f"AND kind IN ({placeholders})",
        (task_id, event["id"], *_VERDICT_PARK_INVALIDATORS),
    ).fetchall()
    lifted = any(_is_handoff_event(r["kind"], r["payload"]) for r in rows)
    return None if lifted else "verdict_parked"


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
