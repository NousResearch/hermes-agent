"""Stamp a worker's own token/cost usage onto the kanban card it completes.

Why this exists: cost per card is only measurable if the card carries the number.
The dispatcher already stamps ``worker_session_id`` into the completion metadata,
so the *key* survives; what was missing was the rollup — a reader had to join
``task_runs.metadata`` back to whichever ``state.db`` held the session, and those
rows are not guaranteed to outlive the card.

So at completion time, the worker reads its own session from the state store and
writes the totals into the handoff metadata::

    "usage": {
        "session_id": "...",
        "api_calls": 34,
        "input_tokens": 120345,
        "output_tokens": 8123,
        "cache_read_tokens": 98765,
        "cache_write_tokens": 0,
        "reasoning_tokens": 512,
        "cost_usd": 0.4213,
        "cost_status": "estimated",
        "models": ["deepseek/deepseek-v4.1-flash-1017"],
        "source": "state.db",
    }

Everything here is best-effort and side-effect free with respect to the
completion: a missing db, a locked file or an unknown session returns ``None``
and the card still completes. Telemetry must never be able to fail a handoff.
"""
from __future__ import annotations

import glob
import logging
import os
import sqlite3
from pathlib import Path
from typing import Any, Optional

from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)


def _candidate_dbs(home: Optional[str] = None, profile: Optional[str] = None) -> list[str]:
    """State stores to try, in order of likelihood, de-duplicated."""
    # Profile-safe: get_hermes_home() honours the context-local override and the
    # HERMES_HOME env var, so a profile-scoped process resolves its own store.
    # A caller that passes ``home`` explicitly (tests, backfills) gets exactly that
    # tree: falling back to the real fleet from there would read the operator's
    # live stores behind a fixture's back - and the suite's home-IO guard is right
    # to call that a test bug.
    explicit = home is not None
    raw_home = str(Path(home).expanduser()) if home else str(get_hermes_home())
    profile = profile or os.environ.get("HERMES_PROFILE") or ""
    roots = [raw_home]
    # Deliberately the operator's fleet root, not the profile home: the dispatcher
    # session that owns the card is recorded there even when the worker runs in a
    # profile-scoped process.
    fleet_root = str(Path.home() / ".hermes")  # health: allow HX001 -- fleet-root fallback for the dispatch store
    if not explicit and os.path.abspath(raw_home) != os.path.abspath(fleet_root):
        roots.append(fleet_root)          # the dispatcher's store is the fallback
    out: list[str] = []
    for root in roots:
        if profile and profile != "default":
            out.append(os.path.join(root, "profiles", profile, "state.db"))
        out.append(os.path.join(root, "state.db"))          # profile dir used as root
        # Fallback: any profile store holding this session (a worker can be routed to
        # a profile whose env it did not inherit, e.g. after a dispatch handoff).
        out.extend(sorted(glob.glob(os.path.join(root, "profiles", "*", "state.db"))))
    seen, uniq = set(), []
    for path in out:
        real = os.path.abspath(path)
        if real not in seen and os.path.exists(real):
            seen.add(real)
            uniq.append(real)
    return uniq


def usage_for_session(session_id: str, *, home: Optional[str] = None,
                      profile: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Token and cost totals for one session, or None when nothing is recorded."""
    if not session_id:
        return None
    for db in _candidate_dbs(home, profile):
        try:
            conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=2.0)
        except sqlite3.Error:
            continue
        try:
            row = conn.execute(
                """select coalesce(sum(api_call_count),0),
                          coalesce(sum(input_tokens),0),
                          coalesce(sum(output_tokens),0),
                          coalesce(sum(cache_read_tokens),0),
                          coalesce(sum(cache_write_tokens),0),
                          coalesce(sum(reasoning_tokens),0),
                          coalesce(sum(estimated_cost_usd),0),
                          coalesce(sum(actual_cost_usd),0)
                     from session_model_usage where session_id = ?""",
                (session_id,),
            ).fetchone()
        except sqlite3.Error:
            conn.close()
            continue
        if not row or not row[0]:
            conn.close()
            continue                       # session not in this store; keep looking
        calls, inp, out, cr, cw, rt, est, act = row
        models = [r[0] for r in conn.execute(
            "select distinct model from session_model_usage where session_id = ? and model is not null",
            (session_id,))]
        statuses = [r[0] for r in conn.execute(
            "select distinct cost_status from session_model_usage where session_id = ?", (session_id,))]
        conn.close()
        statuses = [s for s in statuses if s]
        if not statuses:
            cost_status = "none"
        elif "unknown" in statuses or "none" in statuses:
            cost_status = "partial"
        else:
            cost_status = statuses[0]
        return {
            "session_id": session_id,
            "api_calls": int(calls),
            "input_tokens": int(inp),
            "output_tokens": int(out),
            "cache_read_tokens": int(cr),
            "cache_write_tokens": int(cw),
            "reasoning_tokens": int(rt),
            "cost_usd": round(float(est) + float(act), 6),
            "cost_status": cost_status,
            "models": models,
            "source": db,
        }
    return None


def stamp(metadata: Optional[dict], session_id: Optional[str], *,
          home: Optional[str] = None, profile: Optional[str] = None) -> Optional[dict]:
    """Return ``metadata`` with a ``usage`` block, or unchanged on any failure.

    Never raises: the caller is a completion path, and a telemetry failure must
    not turn a successful handoff into a tool error.
    """
    if not session_id:
        return metadata
    try:
        usage = usage_for_session(session_id, home=home, profile=profile)
    except Exception:                      # deliberately total: this is a completion boundary
        logger.debug("kanban usage stamp failed for session %s", session_id, exc_info=True)
        return metadata
    if not usage:
        return metadata
    merged = dict(metadata or {})
    merged["usage"] = usage
    return merged
