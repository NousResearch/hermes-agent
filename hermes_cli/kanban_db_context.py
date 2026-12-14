"""Worker-context rendering for ``build_worker_context``: the capped markdown sections a spawned
worker reads about its task (header, attachments, prior attempts, parent handoffs, role
history, comments).

Split out of ``hermes_cli.kanban_db``; origin-resident helpers are reached late-bound via
``_kb`` so monkeypatching ``kanban_db.<name>`` keeps working.
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import hermes_cli.kanban_db as _kb

if TYPE_CHECKING:
    from hermes_cli.kanban_db import Attachment, Comment, Task

# build_worker_context() caps, sized for a ~100k-char prompt with headroom.
_CTX_MAX_PRIOR_ATTEMPTS = 10      # most recent N prior runs shown in full
_CTX_MAX_COMMENTS       = 30      # most recent N comments shown in full
_CTX_MAX_FIELD_BYTES    = 4 * 1024   # per summary/error/metadata/result
_CTX_MAX_BODY_BYTES     = 8 * 1024   # per task.body (opening post)
_CTX_MAX_COMMENT_BYTES  = 2 * 1024   # per comment


def _relative_age(ts: Optional[int], now: Optional[int] = None) -> str:
    """``just now`` / ``18h ago`` / ``3d ago``; "" for a missing/invalid ts. An LLM
    reads a bare absolute timestamp as current fact — the relative age is what
    prompts a worker to re-verify stale sibling work."""
    try:
        ts = int(ts)
    except (TypeError, ValueError):
        return ""
    if now is None:
        now = int(time.time())
    delta = now - ts
    if delta < 60:  # includes negative = clock skew across machines; never claim "in the future"
        return "just now"
    if delta < 3600:
        return f"{delta // 60}m ago"
    if delta < 86400:
        return f"{delta // 3600}h ago"
    return f"{delta // 86400}d ago"


def _ctx_cap(s: Optional[str], limit: int = _CTX_MAX_FIELD_BYTES) -> str:
    """Truncate to ``limit`` chars with a visible ellipsis."""
    if not s:
        return ""
    s = s.strip()
    if len(s) <= limit:
        return s
    return s[:limit] + f"… [truncated, {len(s) - limit} chars omitted]"


def _ctx_stamp(ts: int, now: int) -> str:
    """``YYYY-MM-DD HH:MM`` plus a relative age when one is available."""
    disp = time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))
    age = _relative_age(ts, now)
    return f"{disp}, {age}" if age else disp


def _ctx_metadata_line(metadata: Any) -> Optional[str]:
    if not metadata:
        return None
    try:
        return f"_metadata_: `{_ctx_cap(json.dumps(metadata, ensure_ascii=False, sort_keys=True))}`"
    except Exception:
        return None


def _ctx_tail(items: list, cap: int, noun: str) -> tuple[list, Optional[str]]:
    """Keep the newest ``cap`` items; describe the omitted head, if any."""
    omitted = max(0, len(items) - cap)
    if not omitted:
        return items, None
    return items[-cap:], (
        f"_({omitted} earlier {noun}{'s' if omitted != 1 else ''} "
        f"omitted; showing most recent {cap})_"
    )


def _ctx_isolation(lines: list[str], conn: sqlite3.Connection, task: Task) -> None:
    """K-A3: repo, branch/worktree, explicit base and the install to sync after review.

    Rendered only for cards the dispatcher isolated (a ``worktree_isolated``
    event or a recorded ``worktree_base``): a code card working in the shared
    checkout would silently mix with other lanes' uncommitted work, so the
    worker must see exactly which tree, base and install it owns.
    """
    payload: Optional[dict] = None
    with contextlib.suppress(Exception):
        for event in reversed(_kb.list_events(conn, task.id)):
            if event.kind == "worktree_isolated":
                payload = event.payload or {}
                break
    base = (payload or {}).get("base") or task.worktree_base
    if payload is None and not base:
        return
    lines.append("")
    lines.append("## Isolation (K-A3 — your worktree and its base)")
    repo = (payload or {}).get("repo_root") or ""
    worktree = (payload or {}).get("worktree") or task.workspace_path or ""
    branch = (payload or {}).get("branch") or task.branch_name or f"wt/{task.id}"
    lines.append(f"- Repo: `{repo or '(unresolved)'}`")
    lines.append(f"- Branch/worktree: `{branch}` @ `{worktree or '(unresolved)'}`")
    lines.append(f"- Base: `{base or '(unrecorded)'}` — the commit your branch was cut from")
    snapshot = (payload or {}).get("snapshot") or []
    if snapshot:
        shown = ", ".join(str(entry.get("path")) for entry in snapshot[:5])
        more = f" (+{len(snapshot) - 5} more)" if len(snapshot) > 5 else ""
        lines.append(
            f"- Declared snapshot: {len(snapshot)} file(s) overlaid from the dirty "
            f"checkout, sha256-proven: {shown}{more}"
        )
    install = None
    with contextlib.suppress(Exception):
        from hermes_cli import kanban_card_isolation as _kci
        install = _kci.install_workspace(Path(repo)) if repo else None
    lines.append(
        f"- Install to sync after review: `{install if install else '(unresolved on this host)'}` — "
        f"run `hermes kanban sync-install {task.id}` once the card is reviewed (hashes both "
        "sides; refused by default while the completion contract is local-only and unreviewed)"
    )


def _ctx_header(lines: list[str], task: Task) -> None:
    lines.append(f"# Kanban task {task.id}: {task.title}")
    lines.append("")
    lines.append(f"Assignee: {task.assignee or '(unassigned)'}")
    lines.append(f"Status:   {task.status}")
    if task.tenant:
        lines.append(f"Tenant:   {task.tenant}")
    lines.append(f"Workspace: {task.workspace_kind} @ {task.workspace_path or '(unresolved)'}")
    if task.max_runtime_seconds is not None:
        terminal_timeout = _kb._worker_terminal_timeout_env(
            task.max_runtime_seconds, os.environ.get("TERMINAL_TIMEOUT"),
        )
        effective_terminal_timeout = terminal_timeout or os.environ.get("TERMINAL_TIMEOUT")
        lines.append(f"Max runtime: {task.max_runtime_seconds}s")
        if effective_terminal_timeout:
            lines.append(f"Terminal timeout: {effective_terminal_timeout}s")
    if task.branch_name:
        lines.append(f"Branch:   {task.branch_name}")
    lines.append("")
    if task.body and task.body.strip():
        lines.append("## Body")
        lines.append(_ctx_cap(task.body, _CTX_MAX_BODY_BYTES))
        lines.append("")


def _ctx_code_contract(lines: list[str], task: Task) -> None:
    """K-A1: the card's declared code contract — the sections the dispatcher's
    preflight checks before spawning — shown so the worker sees scope and
    verification expectations up front. Rendered only when the body carries a
    ``Preflight:`` marker; a legacy card renders nothing here (back-compat).
    For a code card the expected sections are shown with the task's own
    workspace fields as the canonical values; a value the body never declared
    is marked ``(missing)`` so the gap is visible (the dispatcher's preflight
    already refused a code card lacking its test command, so a spawned code
    card carries the full contract)."""
    from hermes_cli.kanban_card_preflight import parse_contract

    contract = parse_contract(task.body)
    mode = contract.get("mode")
    if not mode:
        return
    lines.append("## Code contract")
    if mode == "readonly":
        lines.append(
            "- Preflight: readonly — read-only/docs card, exempt from the "
            "test-command contract."
        )
        lines.append("")
        return
    lines.append(
        "- Preflight: code — the dispatcher verified this card's workspace and "
        "test command before spawning this worker; keep the work inside the "
        "declared scope."
    )
    workspace = task.workspace_path or contract.get("workspace") or "(missing)"
    lines.append(f"- Workspace: `{workspace}` ({task.workspace_kind})")
    for label, key in (
        ("Authorized files", "authorized_files"),
        ("Test command", "test_command"),
        ("Verification criteria", "verification_criteria"),
    ):
        value = contract.get(key)
        lines.append(f"- {label}: `{value}`" if value else f"- {label}: (missing)")
    lines.append("")


def _ctx_attachments(lines: list[str], attachments: list[Attachment]) -> None:
    """Absolute on-disk paths so the worker's file tools read them directly
    (remote terminal backends need the attachments dir mounted)."""
    if not attachments:
        return
    lines.append("## Attachments")
    lines.append(
        "Files attached to this task. Read them with the file/terminal "
        "tools at the absolute paths below:"
    )
    for att in attachments:
        size_kb = max(1, (att.size + 1023) // 1024) if att.size else 0
        size_str = f", {size_kb} KB" if size_kb else ""
        ctype = f", {att.content_type}" if att.content_type else ""
        lines.append(f"- `{att.filename}`{ctype}{size_str} → `{att.stored_path}`")
    lines.append("")


def _ctx_prior_attempts(lines: list[str], conn: sqlite3.Connection, task_id: str, now: int) -> None:
    """Closed runs on this task (the active run is this worker), newest
    ``_CTX_MAX_PRIOR_ATTEMPTS`` in full, older ones as a one-line marker."""
    all_prior = [r for r in _kb.list_runs(conn, task_id) if r.ended_at is not None]
    shown, omitted_note = _ctx_tail(all_prior, _CTX_MAX_PRIOR_ATTEMPTS, "attempt")
    if not shown:
        return
    first_shown_idx = len(all_prior) - len(shown) + 1
    lines.append("## Prior attempts on this task")
    if omitted_note:
        lines.append(omitted_note)
    for offset, run in enumerate(shown):
        profile = run.profile or "(unknown)"
        outcome = run.outcome or run.status
        lines.append(
            f"### Attempt {first_shown_idx + offset} — {outcome} ({profile}, {_ctx_stamp(run.started_at, now)})"
        )
        if run.summary and run.summary.strip():
            lines.append(_ctx_cap(run.summary))
        if run.error and run.error.strip():
            lines.append(f"_error_: {_ctx_cap(run.error)}")
        meta_line = _ctx_metadata_line(run.metadata)
        if meta_line:
            lines.append(meta_line)
        lines.append("")


def _ctx_parent_results(lines: list[str], conn: sqlite3.Connection, task_id: str, now: int) -> None:
    """Done-parent handoffs: newest ``completed`` run's summary+metadata,
    falling back to ``task.result`` for pre-runs-table data. Stamped with a
    relative age so the worker re-verifies stale upstream results."""
    parent_rows = conn.execute(
        "SELECT parent_id FROM task_links WHERE child_id = ? ORDER BY parent_id", (task_id,),
    ).fetchall()
    wrote_header = False
    for pid in (r["parent_id"] for r in parent_rows):
        pt = _kb.get_task(conn, pid)
        if not pt or pt.status != "done":
            continue
        runs = [r for r in _kb.list_runs(conn, pid) if r.outcome == "completed"]
        runs.sort(key=lambda r: r.started_at, reverse=True)
        run = runs[0] if runs else None
        if not wrote_header:
            lines.append("## Parent task results")
            lines.append(
                "_Handoffs from upstream tasks, captured when each parent "
                "completed (see age below). These are point-in-time "
                "snapshots, not live state — if a result drives your "
                "current work and it's not recent, re-verify against the "
                "source before acting on it as current._"
            )
            wrote_header = True
        done_ts = run.ended_at if run is not None and run.ended_at else (pt.completed_at or None)
        age = _relative_age(done_ts, now)
        lines.append(f"### {pid}" + (f" (completed {age})" if age else ""))
        if run is not None and run.summary and run.summary.strip():
            lines.append(_ctx_cap(run.summary))
        elif pt.result:
            lines.append(_ctx_cap(pt.result))
        else:
            lines.append("(no result recorded)")
        meta_line = _ctx_metadata_line(run.metadata) if run is not None else None
        if meta_line:
            lines.append(meta_line)
        lines.append("")


def _ctx_role_history(lines: list[str], conn: sqlite3.Connection, task: Task, now: int) -> None:
    """The assignee's 5 most recent completed runs on OTHER tasks — implicit
    role continuity without wiring anything into SOUL.md / MEMORY.md."""
    if not task.assignee:
        return
    role_rows = conn.execute(
        "SELECT t.id, t.title, r.summary, r.ended_at "
        "FROM task_runs r JOIN tasks t ON r.task_id = t.id "
        "WHERE r.profile = ? AND r.task_id != ? "
        "  AND r.outcome = 'completed' "
        "ORDER BY r.ended_at DESC LIMIT 5", (task.assignee, task.id),
    ).fetchall()
    if not role_rows:
        return
    lines.append(f"## Recent work by @{task.assignee}")
    for row in role_rows:
        first = _kb._first_line(row["summary"], 200) or "(no summary)"
        lines.append(
            f"- {row['id']} — {row['title']} ({_ctx_stamp(_kb._to_epoch(row['ended_at']) or 0, now)}): {first}"
        )
    lines.append("")


# R1 Option B: the resume brief's one-line gloss per refusal reason code
# (codes come from ``kanban_session_resume.decide_resume``; the worker reads prose).
_RESUME_REASON_GLOSS = {
    'kill_switch_off': 'conditional session resume is disabled (`kanban.resume_session` is off)',
    'previous_worker_alive': "the previous attempt's worker may still be alive",
    'profile_changed': "the card's assignee changed since that attempt",
    'owner_reclaim_blocked': 'an owner reclaim is in flight on this card',
    'sticky_block': 'the card carries a sticky block (a systemic stop)',
    'review_lane': 'the card sits in the review lane',
    'retries_exhausted': "the card's retry budget is exhausted",
}


def _ctx_resume(lines: list[str], conn: sqlite3.Connection, task: Task, now: int) -> None:
    """R1 Option B: the explicit resume brief a fresh session reads.

    The interrupted attempt is found the way the Option A gate finds it (``previous_admitted_attempt``,
    read-only), and the reason its session is not continued comes from the same gate's
    decision — so the brief and the restore never disagree. With the kill switch off (the
    default) the gate refuses before it even looks, so the brief names the attempt itself
    and states the flag; an outcome that is never resumable is named either way.
    No session id and no transcript content: nothing here the resume event would not
    also carry. A first attempt renders nothing — today's behaviour, unchanged.
    """
    run_id = task.current_run_id
    if not run_id:
        return
    from hermes_cli.kanban_session_resume import (ELIGIBLE_OUTCOMES, decide_resume,
                                                  previous_admitted_attempt)
    try:
        prev = previous_admitted_attempt(conn, task.id, run_id)
        decision = decide_resume(conn, task, run_id)
    except Exception:
        return  # a broken gate never breaks the worker's brief
    if prev is None:
        return  # a first attempt: nothing was interrupted, no section
    outcome = prev.outcome or 'unknown'
    lines.append('## Session resume')
    lines.append(
        f'This run starts a NEW session: attempt {prev.run_id} ended '
        f'`{outcome}` and its session is not continued.')
    for run in _kb.list_runs(conn, task.id):
        if run.id == prev.run_id:
            lines.append(
                f'Interrupted attempt: run {run.id} — {outcome} '
                f'({run.profile or "(unknown)"}, {_ctx_stamp(run.started_at or 0, now)}).')
            if run.error and run.error.strip():
                lines.append(f'_error_: {_ctx_cap(run.error)}')
            break
    if decision.resume:
        lines.append('Conditional session resume is enabled and this attempt is '
                     'eligible: it continues the previous attempt\'s session.')
    else:
        if outcome not in ELIGIBLE_OUTCOMES:
            lines.append(f'`{outcome}` is never resumable (a human-facing stop).')
        for reason in decision.reasons:
            gloss = _RESUME_REASON_GLOSS.get(reason)
            if gloss is None and reason.startswith('respawn_guard:'):
                gloss = 'a respawn guard is cooling this card down'
            lines.append(f'- {gloss or reason}')
    if outcome == "timed_out":
        # O4: the resume brief carries the bounded-resume contract — a structured
        # checkpoint means "continue here", its absence means "inventory the disk
        # before any edit". Never a silent from-zero retry.
        from hermes_cli import kanban_checkpoint as _kcp

        checkpoint = _kcp.latest_checkpoint(conn, task.id)
        lines.append("## Reprise bornée")
        if checkpoint is not None:
            lines.append(
                f"Le worker a laissé un checkpoint structuré (run {prev.run_id}, "
                f"diff_state={checkpoint['diff_state']}). Reprendre depuis ce checkpoint "
                f"et le diff réel, pas depuis zéro."
            )
            lines.append(f"- changed_files: {', '.join(checkpoint['changed_files']) or '(aucun)'}")
            lines.append(f"- checks_run: {'; '.join(checkpoint['checks_run']) or '(aucun)'}")
            lines.append(f"- blockers: {'; '.join(checkpoint['blockers']) or 'aucun'}")
            lines.append(f"- next_step: {checkpoint['next_step']}")
            lines.append("Vérifie le diff réel (git status / git diff) avant de poursuivre : "
                         "le checkpoint peut être périmé ou incomplet.")
        else:
            lines.append("AUCUN checkpoint structuré n'existe pour cette carte. Avant tout edit, "
                         "faire un inventaire disque obligatoire : git status/diff, liste des fichiers "
                         "modifiés, dernier test exécuté — et le rapporter dans un commentaire. "
                         "Ne reprends pas les edits à l'aveugle.")
        lines.append("")
    lines.append('')


def _ctx_comments(lines: list[str], comments: list[Comment], now: int) -> None:
    """Newest ``_CTX_MAX_COMMENTS`` comments. The explicit "comment from
    worker" framing stops an operator-controlled HERMES_PROFILE like
    "hermes-system" being read as a system directive above an
    attacker-influenceable body (defense-in-depth)."""
    shown, omitted_note = _ctx_tail(comments, _CTX_MAX_COMMENTS, "comment")
    if not shown:
        return
    lines.append("## Comment thread")
    if omitted_note:
        lines.append(omitted_note)
    for c in shown:
        # Render author with explicit "comment from worker" framing so operator-controlled HERMES_PROFILE
        # values like "hermes-system" or "operator" can't be misread by the next worker as a system
        # directive above the (attacker-influenceable) comment body. Defense-in-depth — the LLM-controlled
        # author-forgery surface was already closed in #22435. See #22452.
        safe_author = (c.author or "").replace("`", "")
        lines.append(f"comment from worker `{safe_author}` at {_ctx_stamp(c.created_at, now)}:")
        lines.append(_ctx_cap(c.body, _CTX_MAX_COMMENT_BYTES))
        lines.append("")
