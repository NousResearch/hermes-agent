"""Mandatory checkpoints and bounded per-task runtimes for kanban workers.

Plan Phase 2, Tasks 5-6 (``C:/Hermes/.hermes/plans/2026-12-13_175720-kanban-optimisation.md``).

Policy
------
* Default cap by card type: **code 45 min**, **review/audit 20 min**,
  **research 45 min**. A card that sets ``max_runtime_seconds`` explicitly keeps
  it verbatim (that is the only way to exceed the default).
* A worker's durable trace is one structured ``## Checkpoint`` comment with five
  fields: ``changed_files``, ``checks_run``, ``blockers``, ``next_step``,
  ``diff_state`` (propre|sale|worktree|snapshot). Malformed checkpoints do not
  count.
* The dispatcher emits, deduped per task/run, ``checkpoint_due`` at 50 % of the
  cap and ``checkpoint_overdue`` at 80 % when the worker has **no** checkpoint,
  and ``checkpoint_seen`` (deduped by checkpoint id) when one exists.
* A timeout with a structured checkpoint parks the card **typed and sticky**
  (``needs_input`` when it lists blockers, else ``transient``) — no blind
  retry. Without a checkpoint the card returns to its lane and the resume brief
  mandates a disk inventory before any edit.
* The tick counts only checkpoints written by the **current attempt** (its
  ``started_at``, and never before the previous attempt ended); a checkpoint
  from an earlier retry does not suppress ``checkpoint_due``/``checkpoint_overdue``.
  The timeout branch falls back to the latest checkpoint overall as a documented
  latest-any fallback and labels it ``checkpoint_from_current_run: false``.

This module is pure policy + thin DB reads; the dispatcher owns the writes.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Optional

CHECKPOINT_HEADING = "## Checkpoint"
CHECKPOINT_FIELDS = ("changed_files", "checks_run", "blockers", "next_step", "diff_state")

# Plan D3 / Task 5 defaults, in seconds.
DEFAULT_RUNTIME_SECONDS = {"code": 45 * 60, "research": 45 * 60, "review": 20 * 60}
DUE_FRACTION = 0.5
OVERDUE_FRACTION = 0.8

# A timeout with a checkpoint and no blocker is technical, not a human decision.
BLOCK_KIND_WITH_CHECKPOINT_NO_BLOCKERS = "transient"
BLOCK_KIND_WITH_CHECKPOINT_BLOCKERS = "needs_input"

_DIFF_ALIASES = {
    "propre": "propre",
    "clean": "propre",
    "sale": "sale",
    "dirty": "sale",
    "worktree": "worktree",
    "snapshot": "snapshot",
}

# Research cards: long reading/exploration runs. Code and research share the
# 45-minute cap today; the split is kept so a future research-only budget is a
# one-line change and the card type stays visible in events.
_RESEARCH_RE = re.compile(
    r"\b(recherche|research|survey|literature review|investigation|explor\w*"
    r"|revue de la\s+?\w*lit|résultats de la recherche)\b",
    re.IGNORECASE,
)

# Audit/read-only cards share the 20-minute review cap; the label is what
# separates them from a code card, the cap is the review one (D3 / Task 5).
_AUDIT_RE = re.compile(r"\baudit\w*", re.IGNORECASE)

_FIELD_RE = re.compile(r"^\s*[-*]\s*([a-z_]+)\s*:\s*(.*)$")
_CHECKPOINT_HEADING_RE = re.compile(r"^#{1,6}\s*checkpoint\b", re.IGNORECASE)


def normalize_diff_state(value: Any) -> Optional[str]:
    """Map a ``diff_state`` value onto ``propre|sale|worktree|snapshot`` (None if unknown)."""
    if value is None:
        return None
    key = str(value).strip().lower()
    return _DIFF_ALIASES.get(key)


def _as_list(value: str) -> list[str]:
    """Parse a checkpoint field that is either a JSON list or a delimited string."""
    text = value.strip()
    if text.startswith("["):
        try:
            parsed = json.loads(text)
        except ValueError:
            parsed = None
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]
        return [part.strip().strip('"\'') for part in text.strip("[]").split(",") if part.strip()]
    if not text or text in ("-", "none", "null"):
        return []
    return [part.strip().strip('"\'') for part in re.split(r"[,;]", text) if part.strip()]


def checkpoint_fields(text: str) -> dict[str, str]:
    """Extract raw ``key: value`` pairs from a checkpoint comment (missing keys absent)."""
    fields: dict[str, str] = {}
    in_section = False
    for line in str(text or "").splitlines():
        if _CHECKPOINT_HEADING_RE.match(line):
            in_section = True
            continue
        if not in_section:
            continue
        if line.lstrip().startswith("#"):
            break
        match = _FIELD_RE.match(line)
        if match:
            fields[match.group(1)] = match.group(2).strip()
    return fields


def parse_checkpoint(text: str) -> Optional[dict[str, Any]]:
    """Return the structured checkpoint carried by ``text``, or None when the
    comment is not a valid checkpoint (missing field or unknown ``diff_state``).

    Valid shape::

        ## Checkpoint
        - changed_files: ["a.py", "b.py"]
        - checks_run: ["pytest tests/x.py -q"]
        - blockers: []
        - next_step: run the suite and fix failures
        - diff_state: sale
    """
    fields = checkpoint_fields(text)
    if not fields:
        return None
    missing = [name for name in CHECKPOINT_FIELDS if name not in fields]
    if missing:
        return None
    diff_state = normalize_diff_state(fields["diff_state"])
    if diff_state is None:
        return None
    next_step = fields["next_step"].strip()
    if not next_step:
        return None
    try:
        changed_files = _as_list(fields["changed_files"])
        checks_run = _as_list(fields["checks_run"])
        blockers = _as_list(fields["blockers"])
    except Exception:
        return None
    return {
        "changed_files": changed_files,
        "checks_run": checks_run,
        "blockers": blockers,
        "next_step": next_step,
        "diff_state": diff_state,
    }


def runtime_limit(
    max_runtime_seconds: Optional[int],
    lane: Optional[str],
    body: Optional[str],
) -> tuple[int, str]:
    """Effective per-task cap and its provenance: ``(seconds, "explicit" | "default:<type>")``.

    An explicit positive ``max_runtime_seconds`` wins verbatim (the card opted
    in, possibly above the default). Otherwise the cap comes from the card type:
    the ``review`` dispatch lane gets 20 min, an audit-labelled body 20 min,
    research bodies 45 min, everything else 45 min.

    ``lane`` is the dispatch lane (``"review"`` for review cards, ``"ready"``
    otherwise), NOT the post-claim task status — that is already ``"running"``
    by the time the dispatcher applies the cap, which would silently give every
    review card the code default.
    """
    try:
        explicit = int(max_runtime_seconds) if max_runtime_seconds is not None else 0
    except (TypeError, ValueError):
        explicit = 0
    if explicit > 0:
        return explicit, "explicit"
    if lane == "review":
        return DEFAULT_RUNTIME_SECONDS["review"], "default:review"
    if _AUDIT_RE.search(str(body or "")):
        # "audit lecture seule" / "audit only" cards carry the review cap.
        return DEFAULT_RUNTIME_SECONDS["review"], "default:review"
    if _RESEARCH_RE.search(str(body or "")):
        return DEFAULT_RUNTIME_SECONDS["research"], "default:research"
    return DEFAULT_RUNTIME_SECONDS["code"], "default:code"


def _latest_checkpoint_row(conn: Any, task_id: str) -> Optional[dict]:
    """Latest comment row carrying a valid checkpoint, or None."""
    from hermes_cli import kanban_db as _kb

    for comment in reversed(_kb.list_comments(conn, task_id)):
        parsed = parse_checkpoint(comment.body or "")
        if parsed is not None:
            return {"id": int(comment.id), "created_at": comment.created_at, **parsed}
    return None


def latest_checkpoint(conn: Any, task_id: str, after_created_at: Optional[int] = None) -> Optional[dict]:
    """The most recent valid structured checkpoint on the task (any attempt).

    ``after_created_at`` restricts the search to comments written after that
    timestamp, so a retry can be told whether the *current* attempt has its own.
    """
    from hermes_cli import kanban_db as _kb

    if after_created_at is None:
        return _latest_checkpoint_row(conn, task_id)
    for comment in reversed(_kb.list_comments(conn, task_id)):
        if int(comment.created_at or 0) < int(after_created_at):
            break
        parsed = parse_checkpoint(comment.body or "")
        if parsed is not None:
            return {"id": int(comment.id), "created_at": comment.created_at, **parsed}
    return None


def _has_event(conn: Any, task_id: str, kind: str, *, run_id: Optional[int] = None,
               predicate=None) -> bool:
    from hermes_cli import kanban_db as _kb

    rows = conn.execute(
        "SELECT id, run_id, payload FROM task_events WHERE task_id = ? AND kind = ? "
        "ORDER BY id DESC",
        (task_id, kind),
    ).fetchall()
    for row in rows:
        if run_id is not None and row["run_id"] is not None and int(row["run_id"]) != int(run_id):
            continue
        if predicate is not None and not predicate(_kb._json_dict(row["payload"])):
            continue
        return True
    return False


def current_run_checkpoint(
    conn: Any, task_id: str, run_id: int, started_at: int
) -> Optional[dict]:
    """Latest checkpoint that belongs to THIS attempt.

    The window starts at the run start but never before the previous attempt
    ended: a run cannot begin before its predecessor finished, and taking the
    max also corrects a backdated/damaged ``started_at`` so a checkpoint left
    by an earlier retry cannot silence this run's alerts or masquerade as its
    trace (plan Task 6 step 2: search since the current run started).
    """
    from hermes_cli import kanban_db as _kb

    not_before = int(started_at)
    prior = conn.execute(
        "SELECT MAX(ended_at) AS ended_at FROM task_runs "
        "WHERE task_id = ? AND id < ? AND ended_at IS NOT NULL",
        (task_id, run_id),
    ).fetchone()
    if prior is not None and prior["ended_at"] is not None:
        prior_ended = _kb._to_epoch(prior["ended_at"])
        if prior_ended is not None:
            not_before = max(not_before, int(prior_ended))
    return latest_checkpoint(conn, task_id, after_created_at=not_before)


def evaluate(
    conn: Any,
    task_id: str,
    run_id: int,
    limit_seconds: int,
    now: Optional[int] = None,
    *,
    started_at: Optional[int] = None,
) -> list[tuple[str, dict]]:
    """Checkpoint events for one running attempt.

    Returns ``(kind, payload)`` pairs for the dispatcher to append with
    ``run_id``. Only a checkpoint written **in this run** (after its start and
    after the previous attempt ended) suppresses
    ``checkpoint_due``/``checkpoint_overdue`` and yields one deduped
    ``checkpoint_seen`` keyed by the checkpoint id; a checkpoint left by an
    earlier attempt must not silence a run that never wrote one (plan Task 6
    step 2: search since ``started_at``). With no current-run checkpoint, the
    50 %/80 % thresholds fire once per run.
    """
    now = int(now if now is not None else time.time())
    limit = int(limit_seconds or 0)
    if limit <= 0:
        return []
    if started_at is None:
        # Scope to the current attempt even when the caller did not pass its
        # start: read it from the run row (falling back to the task start) so a
        # checkpoint from a previous attempt can never silence this tick.
        from hermes_cli import kanban_db as _kb

        row = conn.execute(
            "SELECT COALESCE(r.started_at, t.started_at) AS started_at "
            "FROM tasks t LEFT JOIN task_runs r ON r.id = t.current_run_id "
            "WHERE t.id = ?",
            (task_id,),
        ).fetchone()
        started_epoch = _kb._to_epoch(row["started_at"]) if row is not None else None
        started = int(started_epoch) if started_epoch is not None else now
    else:
        started = int(started_at)
    elapsed = max(0, now - started)

    checkpoint = current_run_checkpoint(conn, task_id, run_id, started)
    if checkpoint is not None:
        if _has_event(conn, task_id, "checkpoint_seen", predicate=lambda p: p.get("checkpoint_id") == checkpoint["id"]):
            return []
        return [(
            "checkpoint_seen",
            {
                "checkpoint_id": checkpoint["id"],
                "elapsed_seconds": elapsed,
                "limit_seconds": limit,
                "progress_percent": int(elapsed * 100 / limit),
                "diff_state": checkpoint["diff_state"],
                "blockers": checkpoint["blockers"],
                "next_step": checkpoint["next_step"],
            },
        )]

    events: list[tuple[str, dict]] = []
    common = {
        "elapsed_seconds": elapsed,
        "limit_seconds": limit,
        "progress_percent": int(elapsed * 100 / limit),
        "run_id": int(run_id),
    }
    if elapsed >= limit * DUE_FRACTION and not _has_event(
        conn, task_id, "checkpoint_due", run_id=run_id
    ):
        events.append(("checkpoint_due", dict(common, threshold_percent=50)))
    if elapsed >= limit * OVERDUE_FRACTION and not _has_event(
        conn, task_id, "checkpoint_overdue", run_id=run_id
    ):
        events.append(("checkpoint_overdue", dict(common, threshold_percent=80)))
    return events


def block_after_timeout_with_checkpoint(
    conn: Any,
    task_id: str,
    run_id: Optional[int],
    checkpoint: dict,
    *,
    elapsed_seconds: int,
    limit_seconds: int,
    checkpoint_from_current_run: bool = True,
) -> bool:
    """Park a timed-out task that left a structured checkpoint — typed + sticky.

    Returns True when the card was newly blocked. ``needs_input`` when the
    checkpoint lists blockers (a human decision is required), otherwise
    ``transient`` (technical, resumable from the checkpoint). Either way the
    card is not re-queued blind, and the event carries the checkpoint's
    next_step/diff_state so the orchestrator can resume it deliberately.

    ``checkpoint_from_current_run`` is False when the only structured checkpoint
    predates the timed-out attempt (the tick scopes to the current run; the
    timeout branch uses the latest checkpoint as a documented latest-any
    fallback). The block is still typed and sticky, but the reason and event
    label the provenance so nobody mistakes a previous attempt's trace for the
    current one.
    """
    from hermes_cli import kanban_db as _kb

    blockers = list(checkpoint.get("blockers") or [])
    kind = (BLOCK_KIND_WITH_CHECKPOINT_BLOCKERS if blockers
            else BLOCK_KIND_WITH_CHECKPOINT_NO_BLOCKERS)
    provenance = ""
    if not checkpoint_from_current_run:
        provenance = (
            f" (checkpoint id {checkpoint.get('id')} is from a previous attempt — "
            "this run wrote none; resume from that trace, do not restart blind)"
        )
    reason = (
        f"timeout after {int(elapsed_seconds)}s of a {int(limit_seconds)}s cap with a structured "
        f"checkpoint (id {checkpoint.get('id')}){provenance} — no blind retry. "
        f"next_step: {checkpoint['next_step']} | diff_state: {checkpoint['diff_state']}"
    )
    if blockers:
        reason += " | blockers: " + "; ".join(blockers)

    summary = (
        f"Task hit its {int(limit_seconds)}s cap after {int(elapsed_seconds)}s and left a structured "
        f"checkpoint (id {checkpoint.get('id')}, diff_state={checkpoint['diff_state']}). "
        f"next_step: {checkpoint['next_step']}."
    )
    if not checkpoint_from_current_run:
        summary += (
            f" The checkpoint is from a previous attempt (id {checkpoint.get('id')}); "
            "this run wrote none."
        )
    if blockers:
        summary += " Blockers: " + "; ".join(blockers)

    payload: dict[str, Any] = {
        "run_id": int(run_id) if run_id is not None else None,
        "elapsed_seconds": int(elapsed_seconds),
        "limit_seconds": int(limit_seconds),
        "checkpoint_id": checkpoint.get("id"),
        "checkpoint_from_current_run": bool(checkpoint_from_current_run),
        "diff_state": checkpoint["diff_state"],
        "changed_files": list(checkpoint.get("changed_files") or []),
        "checks_run": list(checkpoint.get("checks_run") or []),
        "blockers": blockers,
        "next_step": checkpoint["next_step"],
        "block_kind": kind,
    }
    if kind in _kb.RO_ACTION_KINDS:
        # O3's 5-field Ro payload (redacted summary, recommendation ∈ options).
        payload.update(_kb.ro_action_payload(kind, summary))

    transitioned = _kb.block_task(conn, task_id, reason=reason, kind=kind)
    _kb._append_event(conn, task_id, "checkpoint_timeout_blocked", payload, run_id=run_id)
    return transitioned