# house: t_08f15124 — a card held by active_pr must never sit in ready silently
"""PR-hold resolution: the dispatcher-side companion of the ``active_pr`` respawn guard.

The guard (``kanban_db_respawn_guard.check_respawn_guard`` step 4) is a pure DB
policy: a GitHub PR URL in a recent comment holds a ready card so two workers
never open two PRs for one card. Nothing else ever released that hold, so a
finished PR whose worker never reached ``request_review`` kept its card in
``ready``, skipped every tick, silently (t_c5701324: PR green at 04:23 UTC,
still held at 06:22 until a human swept it). This module runs at the dispatcher
call site — never inside the guard, which the healer reads on a path that must
never pay network I/O — and applies the ruling approved on t_08f15124:

C — PR-state awareness. Read the PR's live state through the fail-closed client
    in ``hermes_cli.pr_pipeline``. Merged or closed-unmerged: lift the hold —
    the duplicate-PR risk is gone. Unreadable (no token, API down): keep
    holding; never lift on an unverified read.
B — Route an orphaned PR to review. Hold older than ``route_after_s`` with the
    PR open and CI green at head: hand the card to review through the normal
    ``request_review`` kernel path, synthesized, with a hand-off comment naming
    the PR URL, the head sha and the CI state.
D — Escalate when routing cannot happen. Hold older than ``escalate_after_s``
    with B's preconditions unmet (PR unreadable, CI red or pending):
    ``block_task(kind="needs_input")`` naming the PR, plus one ``heal_pr_hold``
    WARNING line on the healer digest logger.

Config ``kanban.pr_hold`` — default-ON (the reviewer ruling: a dark flag leaves
the ready-forever trap armed for every card that does not opt in; ``enabled:
false`` is the kill switch): ``route_after_s`` (default 1800), ``escalate_after_s``
(default 1800), ``reviewer`` (default ``principal-engineer``). The hold clock is
the oldest persisted ``respawn_guarded{reason:"active_pr"}`` event at/after the
newest PR comment — the dispatcher already writes one per held tick, so no new
state table is needed. PR/CI reads are TTL-cached per PR and fail closed; a
dead GitHub must not stall the dispatch loop (single attempt, capped timeout).
``dry_run`` performs the C read so intent reports truthfully, but routes and
escalates nothing.
"""

from __future__ import annotations

import logging
import re
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Optional

from hermes_cli import pr_pipeline as _pp

# The healer's digest greps ``heal_*`` lines on this logger; escalation rides
# that channel so a broken stall finally surfaces where a human looks.
_DIGEST = logging.getLogger("hermes.kanban.healer")

DEFAULT_ROUTE_AFTER_S = 1800
DEFAULT_ESCALATE_AFTER_S = 1800
DEFAULT_REVIEWER = "principal-engineer"

# One fetch attempt and a hard timeout cap: the guard's hold may outlive
# GitHub, but a dispatch tick must never queue behind it. Anything the API
# cannot answer inside the cap reads as UNREADABLE — which holds (C) and later
# escalates (D).
_FETCH_CAP_S = 5
# Re-read each PR at most this often. B's window is 30 min, so a 15 min cache
# costs at most half a window of routing delay and keeps even an unauthenticated
# token budget calm (the fleet holds a handful of PRs, not hundreds).
_STATE_TTL_S = 900

# github.com/owner/repo/pull/123 — same shape the guard's URL regex admits.
_PR_REF_RE = re.compile(r"github\.com/([\w.-]+)/([\w.-]+)/pull/(\d+)", re.IGNORECASE)

# ("pr", repo, number) | ("ci", repo, sha) -> (epoch, value). ``None`` value is
# the UNREADABLE sentinel; failures are cached too so a dead API is not
# re-probed every tick. Tests patch ``read_pr_state``/``read_ci_state`` and
# clear this cache.
_PR_CACHE: dict[tuple, tuple[int, Any]] = {}

_CLIENT: Optional[_pp.GitHub] = None


@dataclass(frozen=True)
class _Settings:
    enabled: bool = True
    route_after_s: int = DEFAULT_ROUTE_AFTER_S
    escalate_after_s: int = DEFAULT_ESCALATE_AFTER_S
    reviewer: str = DEFAULT_REVIEWER


def _settings() -> _Settings:
    """``kanban.pr_hold`` read per tick (mtime-cached config load), like
    ``review_dispatch_enabled`` — garbage in the block falls back to defaults
    rather than throwing the dispatcher's tick."""
    block: Any = {}
    try:
        from hermes_cli.config import load_config
        block = ((load_config() or {}).get("kanban") or {}).get("pr_hold") or {}
    except Exception:  # health: allow BLE001 — config failure keeps the safe defaults
        block = {}
    if not isinstance(block, dict):
        block = {}

    def seconds(key: str, default: int) -> int:
        try:
            return max(0, int(block.get(key, default)))
        except (TypeError, ValueError):
            return default

    reviewer = block.get("reviewer")
    return _Settings(
        enabled=bool(block.get("enabled", True)),
        route_after_s=seconds("route_after_s", DEFAULT_ROUTE_AFTER_S),
        escalate_after_s=seconds("escalate_after_s", DEFAULT_ESCALATE_AFTER_S),
        reviewer=(reviewer.strip()
                  if isinstance(reviewer, str) and reviewer.strip()
                  else DEFAULT_REVIEWER),
    )


# --- GitHub reads (test seams: read_pr_state / read_ci_state) ---------------

def _clamped_opener(request, timeout: float = _pp.FETCH_TIMEOUT_S):
    return urllib.request.urlopen(request, timeout=min(timeout, _FETCH_CAP_S))


def _client() -> _pp.GitHub:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = _pp.GitHub(attempts=1, opener=_clamped_opener)
    return _CLIENT


def read_pr_state(repo: str, number: int) -> dict:
    """GitHub truth for one PR: ``{"status": "open"|"merged"|"closed", "head": sha|None}``.

    Raises :class:`hermes_cli.pr_pipeline.PipelineError` when the fact cannot be
    established. Callers MUST treat that as UNREADABLE — never as liftable.
    """
    pr = _client().pull_request(repo, number)
    state = str(pr.get("state") or "").lower()
    head = (pr.get("head") or {}).get("sha") or None
    if state == "open":
        return {"status": "open", "head": head}
    if pr.get("merged_at"):
        # GitHub reports merged PRs as closed with a merged_at stamp.
        return {"status": "merged", "head": head}
    if state == "closed":
        return {"status": "closed", "head": head}
    raise _pp.PipelineError(f"PR {repo}#{number}: unrecognized state {state!r}")


def read_ci_state(repo: str, sha: str) -> tuple[str, list]:
    """Combined CI state at head: ``(state, non_green_contexts)``.

    Legacy commit statuses are the operative gate on this fork (the Woodpecker
    ``gate`` job posts there), which is exactly what ``ci_state_at_head`` reads.
    """
    return _client().ci_state_at_head(repo, sha)


def _cached(kind: str, key: tuple, fetch: Callable[[], Any]) -> Any:
    """TTL cache over one GitHub fact; ``None`` = UNREADABLE (fail closed)."""
    now = int(time.time())
    full = (kind,) + key
    hit = _PR_CACHE.get(full)
    if hit is not None and now - hit[0] < _STATE_TTL_S:
        return hit[1]
    try:
        value = fetch()
    except Exception as exc:  # health: allow BLE001 — any read failure is UNREADABLE: hold, never lift
        # The cached None keeps the hold fail-closed; this line keeps the CAUSE visible.
        # t_bc8e2598: three cards held ~17 h on `state=unreadable ci=unknown` while the
        # reads died on a missing daemon token — the sentinel was the only signal, and it
        # blamed the PR. The TTL bounds this to one WARNING per PR per window.
        _DIGEST.warning("heal_pr_hold read_failed kind=%s key=%s error=%s: %s",
                        kind, "/".join(str(part) for part in key),
                        type(exc).__name__, exc)
        value = None
    if len(_PR_CACHE) > 256:
        _PR_CACHE.clear()
    _PR_CACHE[full] = (now, value)
    return value


def _pr_state(repo: str, number: int) -> Optional[dict]:
    return _cached("pr", (repo, number),
                   lambda: read_pr_state(repo, number))


def _ci_for(repo: str, head: str) -> Optional[tuple]:
    """``(state, non_green)`` or None when unreadable."""
    return _cached("ci", (repo, head),
                   lambda: read_ci_state(repo, head))


# --- board-side reads ---------------------------------------------------------

def _newest_pr_refs(conn, task_id: str):
    """``(epoch, [(repo, number, url), ...])`` from the NEWEST comment carrying
    a PR URL inside the guard's window — mirroring the guard's own read (same
    regex, same ``unreadable=now`` substitution). None when no such comment
    resolves: hold, fail closed (the guard saw a PR we cannot re-derive).
    Guard symbols import late: this module is a dispatcher sibling and must not
    pull ``kanban_db`` (via the guard's late import) during the dispatch
    package's own load — see the load-order notes in ``kanban_db``'s tail."""
    from hermes_cli import kanban_db as _kb
    from hermes_cli.kanban_db_respawn_guard import (
        _RESPAWN_GUARD_PR_URL_RE,
        _RESPAWN_GUARD_PR_WINDOW,
        _rows_since,
    )

    now = int(time.time())
    newest_ts: Optional[int] = None
    urls: list[str] = []
    for t, row in _rows_since(conn, "task_comments", task_id,
                              now - _RESPAWN_GUARD_PR_WINDOW,
                              cols=", body", unreadable=now):
        body = _kb._lossy_text(row["body"]) or ""
        found = _RESPAWN_GUARD_PR_URL_RE.findall(body)
        if not found:
            continue
        if newest_ts is None or t > newest_ts:
            newest_ts, urls = t, list(found)
        elif t == newest_ts:
            urls.extend(found)
    if newest_ts is None:
        return None
    refs: list[tuple] = []
    seen: set = set()
    for url in urls:
        m = _PR_REF_RE.search(url)
        if not m:
            continue
        repo = f"{m.group(1)}/{m.group(2)}"
        key = (repo, int(m.group(3)))
        if key not in seen:
            seen.add(key)
            refs.append((repo, int(m.group(3)), url))
    return (newest_ts, refs) if refs else None


def _hold_age_s(conn, task_id: str, since: int) -> int:
    """Seconds since the OLDEST ``respawn_guarded{reason:"active_pr"}`` event
    at/after the newest PR comment. The dispatcher persists one per held tick,
    so this is the already-durable hold clock. No event yet (this is the first
    held tick) → 0: the clock starts now. While a card is held by ``active_pr``
    every such event carries that reason (the guard returns it before any
    later reason), so the scan breaks on the first row in the common case."""
    from hermes_cli import kanban_db as _kb

    rows = conn.execute(
        "SELECT created_at, payload FROM task_events "
        "WHERE task_id = ? AND kind = 'respawn_guarded' AND created_at >= ? "
        "ORDER BY id ASC", (task_id, since),
    )
    for row in rows:
        if row["payload"] is None:
            continue
        if _kb._json_dict(row["payload"]).get("reason") != "active_pr":
            continue
        t = _kb._to_epoch(row["created_at"])
        if t is None:
            continue
        return max(0, int(time.time()) - t)
    return 0


# --- actions ------------------------------------------------------------------

def _route_to_review(conn, task_id, age, settings: _Settings, board) -> bool:
    """B: first open PR with CI green at head routes the card to review.

    Returns True only when the transition actually happened. A refused
    hand-off (kernel gate, race) keeps the hold and says why on the digest
    logger — D catches it on a later tick."""
    from hermes_cli import kanban_db as _kb

    for repo, number, url, state in _open_with_head(conn, task_id):
        ci = _ci_for(repo, state["head"])
        if ci is None or ci[0] != "success":
            continue
        head = state["head"]
        summary = (f"auto-routed: implementer never requested review. PR {url} "
                   f"state=open head={head} ci={ci[0]}.")
        try:
            # house: t_9dbdf1af — this route is the dispatcher's act — book the
            # synthesized run dispatcher-origin, never under the assignee's
            # name (the deployer-seat fabrication, runs 2709/2755).
            ret = _kb.request_review(conn, task_id, summary=summary,
                                     reviewer=settings.reviewer, with_reason=True,
                                     dispatcher_origin="dispatcher.pr_hold_auto_route")
        except ValueError as exc:
            # NoDeliverableError is the expected shape; a refused hand-off is
            # not a dispatcher crash and must not take the tick down.
            ret = (False, f"{type(exc).__name__}")
        ok, reason = ret if isinstance(ret, tuple) else (bool(ret), None)
        if not ok:
            _DIGEST.warning(
                "heal_pr_hold board=%s task=%s action=route_refused pr=%s reason=%s",
                board or "default", task_id, f"{repo}#{number}", reason or "?")
            return False
        tail = f" (non-green: {', '.join(ci[1])})" if ci[1] else ""
        _kb.add_comment(conn, task_id, "dispatcher", (
            "auto-routed: implementer never requested review. The dispatcher "
            f"moved this card to review because the active_pr guard held it "
            f"~{age}s with a finished, green PR. The hand-off is synthesized "
            "— work from the PR itself; the implementer left no summary.\n\n"
            f"- PR: {url}\n- Head: {head}\n- CI at head: {ci[0]}{tail}\n"))
        _DIGEST.warning(
            "heal_pr_hold board=%s task=%s action=routed pr=%s head=%s ci=%s age_s=%d",
            board or "default", task_id, f"{repo}#{number}", head, ci[0], age)
        return True
    return False


def _escalate(conn, task_id, age, board) -> None:
    """D: make the stall visible. Block ``needs_input`` naming the PRs, plus
    one digest line. The reason carries NO raw PR URL on purpose: a URL here
    would become the newest PR comment and reset the hold clock, re-arming 30
    minutes of silence on every escalation."""
    from hermes_cli import kanban_db as _kb

    parts = _describe_held(conn, task_id)
    reason = (
        f"respawn guard (active_pr) held this card for ~{age}s without routing: "
        f"{'; '.join(parts)}; auto-route preconditions not met (needs an open "
        f"PR with CI green at head). Merge or close the PR, or reassign the "
        f"card to continue the branch.")
    try:
        _kb.block_task(conn, task_id, reason=reason, kind="needs_input")
    except Exception:  # health: allow BLE001 — a refused block still leaves the digest line
        _DIGEST.warning(
            "heal_pr_hold board=%s task=%s action=block_refused prs=%s",
            board or "default", task_id, ";".join(parts), exc_info=True)
    _DIGEST.warning(
        "heal_pr_hold board=%s task=%s action=escalated age_s=%d prs=%s",
        board or "default", task_id, age, ";".join(parts))


def _open_with_head(conn, task_id):
    """Yield ``(repo, number, url, state)`` for open PRs with a known head sha.

    Unreadable or head-less refs are skipped: B cannot certify green CI on a
    sha it cannot name."""
    refs = _newest_pr_refs(conn, task_id)
    if refs is None:
        return
    for repo, number, url in refs[1]:
        state = _pr_state(repo, number)
        if state is not None and state.get("status") == "open" and state.get("head"):
            yield repo, number, url, state


def _describe_held(conn, task_id) -> list:
    """One honest clause per PR the hold rides: ``owner/repo#N state=S ci=C``."""
    refs = _newest_pr_refs(conn, task_id)
    if refs is None:
        return ["<unreadable>"]
    parts = []
    for repo, number, url in refs[1]:
        state = _pr_state(repo, number)
        if state is None:
            parts.append(f"{repo}#{number} state=unreadable ci=unknown")
            continue
        ci = "unknown"
        if state.get("head"):
            c = _ci_for(repo, state["head"])
            ci = "unknown" if c is None else str(c[0])
        parts.append(f"{repo}#{number} state={state['status']} ci={ci}")
    return parts


# --- entry points --------------------------------------------------------------

def resolve_pr_hold(conn, task_id, *, dry_run: bool, board: Optional[str] = None) -> Optional[str]:
    """Apply C/B/D to one ``active_pr`` hold on a ready card.

    Returns ``None`` when the hold LIFTED (C — spawn may proceed) or the pass
    RESOLVED the card (B routed it / D blocked it — the follow-up claim then
    fails its status CAS, the intended no-op), else ``"active_pr"`` to keep
    holding.
    """
    settings = _settings()
    if not settings.enabled:
        return "active_pr"
    refs = _newest_pr_refs(conn, task_id)
    if refs is None:
        return "active_pr"  # fail closed: the guard saw a PR we cannot re-derive
    newest_ts, urls = refs
    open_seen = False
    for repo, number, _url in urls:
        state = _pr_state(repo, number)
        # C: merged or closed-unmerged PRs cannot be duplicated by a respawn.
        # Unreadable keeps the card held; so does any still-open PR.
        if state is None or state.get("status") == "open":
            open_seen = True
            break
    if not open_seen:
        _DIGEST.warning(
            "heal_pr_hold board=%s task=%s action=lifted prs=%s",
            board or "default", task_id,
            ";".join(f"{r}#{n}={(_pr_state(r, n) or {}).get('status', 'gone')}"
                     for r, n, _ in urls))
        return None
    age = _hold_age_s(conn, task_id, newest_ts)
    if dry_run:
        return "active_pr"  # intent only — routing and blocking are writes
    if age >= settings.route_after_s and _route_to_review(
            conn, task_id, age, settings, board):
        return None
    if age >= settings.escalate_after_s:
        _escalate(conn, task_id, age, board)
        return None
    return "active_pr"


def guard_and_resolve_pr_hold(conn, task_id, *, lane: str, dry_run: bool,
                              board: Optional[str] = None) -> Optional[str]:
    """``check_respawn_guard`` plus the PR-hold policy — the dispatcher's one
    call for the guard seam.

    The guard resolves through the dispatch facade attribute AT CALL TIME
    (late-bound import of the parent package), not a private module binding:
    dispatch tests monkeypatch ``kanban_db_dispatch.check_respawn_guard`` to
    pin guard behavior, and the seam must stay patchable from that one module
    attribute (the same reload-safe pattern the facade's tail re-export exists
    to serve)."""
    from hermes_cli import kanban_db_dispatch as _kbd

    reason = _kbd.check_respawn_guard(conn, task_id, lane=lane)
    if reason != "active_pr" or lane != "ready":
        return reason
    return resolve_pr_hold(conn, task_id, dry_run=dry_run, board=board)
