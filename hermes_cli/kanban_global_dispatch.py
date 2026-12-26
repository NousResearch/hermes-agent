"""Opt-in cross-board card-priority dispatch (``kanban.dispatch_strategy``).

The legacy ``"board"`` strategy ticks every active board in enumeration
order, so board order — not card priority — decides who gets the shared
host-wide ``max_in_progress`` budget: a P4 card on the first board spawns
before a P10 card on the second. This sibling module adds the opt-in
``"global_priority"`` strategy: one sweep enumerates every active board,
collects the eligible ready/review cards, and spends the budget on the
highest-priority cards first (priority DESC, oldest first, deterministic
``(slug, id)`` tie-break).

Everything a per-board tick already guarantees is preserved here: the
reclaim/promotion phase runs unchanged per board, per-board ``max_spawn``
headroom still caps each board inside the global budget, the per-profile cap
is aggregated across boards, the review reservation keeps its starvation-
guard semantics (now global — a documented scoped exception: a board's
review backlog also protects other boards' reviews, strictly more
protective, never less), claims stay atomic through
:func:`hermes_cli.kanban_db_dispatch._dispatch_lane_task`, and the tick hook
fires once for the aggregated result. Pure SQL + the existing spawn
machinery; no model calls.
"""

from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path
from typing import Any, Optional, TYPE_CHECKING

from hermes_cli.kanban_constants import DEFAULT_FAILURE_LIMIT

if TYPE_CHECKING:
    from hermes_cli.kanban_db_dispatch import DispatchResult

STRATEGY_BOARD = "board"
STRATEGY_GLOBAL_PRIORITY = "global_priority"
VALID_DISPATCH_STRATEGIES = (STRATEGY_BOARD, STRATEGY_GLOBAL_PRIORITY)


def resolve_dispatch_strategy(kanban_cfg: Optional[dict] = None) -> str:
    """Resolve ``kanban.dispatch_strategy``: ``"board"`` (default) or ``"global_priority"``.

    An unrecognized or non-string value warns once and falls back to the
    legacy ``"board"`` strategy, matching the forgiving style of the other
    kanban config parsing. ``None`` re-reads the kanban section from config.
    """
    if kanban_cfg is None:
        kanban_cfg = _kanban_config()
    raw = kanban_cfg.get("dispatch_strategy")
    if raw is None:
        return STRATEGY_BOARD
    if isinstance(raw, str):
        normed = raw.strip().lower()
        if normed in VALID_DISPATCH_STRATEGIES:
            return normed
    _kb._log.warning(
        "kanban: invalid dispatch_strategy=%r (expected 'board' or 'global_priority'); using 'board'",
        raw,
    )
    return STRATEGY_BOARD


def _kanban_config() -> dict:
    try:
        from hermes_cli.config import load_config_readonly
        section = (load_config_readonly() or {}).get("kanban")
    except Exception:  # health: allow BLE001 -- an unreadable config must not stop a dispatch tick
        return {}
    return section if isinstance(section, dict) else {}


def dispatch_all_once(
    *,
    spawn_fn=None,
    ttl_seconds: Optional[int] = None,
    dry_run: bool = False,
    max_spawn: Optional[int] = None,
    max_in_progress: Optional[int] = None,
    failure_limit: int = DEFAULT_FAILURE_LIMIT,
    stale_timeout_seconds: int = 0,
    default_assignee: Optional[str] = None,
    max_in_progress_per_profile: Optional[int] = None,
    reconcile_orphans: bool = True,
) -> DispatchResult:
    """One global-priority dispatcher sweep across every active board.

    Same keyword contract as :func:`hermes_cli.kanban_db_dispatch.dispatch_once`
    minus the single-``conn``/``board`` pair: boards are enumerated here, each
    locked under the same non-blocking ``_dispatch_tick_lock`` (sorted slug
    order, contended boards recorded as ``skipped_locked``), reclaimed and
    promoted unchanged, then their eligible ready/review cards compete for
    one shared budget ordered ``priority DESC, created_at ASC`` with a
    deterministic ``(slug, id)`` tie-break. Returns ONE aggregated
    :class:`DispatchResult`; ``_fire_dispatch_tick_hook`` fires once with
    ``board=None`` strictly after the locks are released.
    """
    result = _kbd().DispatchResult()
    boards = _active_boards()
    conns: dict[str, sqlite3.Connection] = {}
    with contextlib.ExitStack() as stack:
        included: list[tuple[str, str]] = []
        for slug, resolved in boards:
            held = stack.enter_context(_kbc()._dispatch_tick_lock(Path(resolved)))
            if held:
                included.append((slug, resolved))
            else:
                # Another dispatcher owns this board's lock: it is making
                # progress there; this sweep simply does not include it.
                result.skipped_locked = True
        if included:
            try:
                conns = _connect_boards(included)
                try:
                    _run_sweep(
                        conns, included, result,
                        spawn_fn=spawn_fn, ttl_seconds=ttl_seconds, dry_run=dry_run,
                        max_spawn=max_spawn, max_in_progress=max_in_progress,
                        failure_limit=failure_limit,
                        stale_timeout_seconds=stale_timeout_seconds,
                        default_assignee=default_assignee,
                        max_in_progress_per_profile=max_in_progress_per_profile,
                        reconcile_orphans=reconcile_orphans,
                    )
                finally:
                    for conn in conns.values():
                        with contextlib.suppress(Exception):
                            conn.close()
            except Exception:
                _log().exception("kanban global dispatch: sweep failed")
                raise
    _kb._fire_dispatch_tick_hook(result, board=None, dry_run=dry_run)
    return result


def run_daemon_tick(caps: dict, failure_limit: int, dispatch_once_fn, connect_fn):
    """One ``run_daemon`` tick: the same strategy gate as the CLI and the
    embedded dispatcher, with the legacy per-connection tick as fallback.

    Lives here so the 2710-line ``kanban_db_dispatch.py`` keeps its ratchet
    budget (over its 2000-line target it may only go down): the daemon's
    call site stays a two-line swap.
    """
    if resolve_dispatch_strategy() == STRATEGY_GLOBAL_PRIORITY:
        return dispatch_all_once(failure_limit=failure_limit, **caps)
    with contextlib.closing(connect_fn()) as conn:
        return dispatch_once_fn(conn, failure_limit=failure_limit, **caps)


def _active_boards() -> list[tuple[str, str]]:
    """Active board slugs, sorted, deduped by resolved DB path.

    ``HERMES_KANBAN_DB`` pinning collapses every slug onto one file, so the
    sweep must dedup by path or it would tick the same DB once per slug.
    Archived boards are excluded (``list_boards(include_archived=False)``).
    """
    kb = _kb
    try:
        metas = kb.list_boards(include_archived=False)
    except Exception:  # health: allow BLE001 -- enumeration failure falls back to the default board, mirroring the gateway's _board_slugs
        metas = [{"slug": kb.DEFAULT_BOARD}]
    slugs = sorted({str(m.get("slug") or kb.DEFAULT_BOARD) for m in metas})
    boards: list[tuple[str, str]] = []
    seen: set[str] = set()
    with kb.pin_first_board_resolution():
        for slug in slugs:
            try:
                resolved = str(kb.kanban_db_path(board=slug).expanduser().resolve())
            except Exception:  # health: allow BLE001 -- an unresolvable board path is skipped, never bricking the sweep
                continue
            if resolved in seen:
                continue
            seen.add(resolved)
            boards.append((slug, resolved))
    return boards


def _connect_boards(included: list[tuple[str, str]]) -> dict[str, sqlite3.Connection]:
    """One dedicated connection per included board, under the same scopes the
    embedded dispatcher ticks use (env-pin-first path resolution + the
    launch profile's secret scope, so ``get_secret`` works off-turn)."""
    kb = _kb
    conns: dict[str, sqlite3.Connection] = {}
    for slug, _resolved in included:
        with kb.pin_first_board_resolution(), _secret_scope():
            conns[slug] = _kbc().connect(board=slug)
    return conns


@contextlib.contextmanager
def _secret_scope():
    """Best-effort gateway secret scope; a no-op where the gateway is absent."""
    try:
        from gateway.kanban_watchers_dispatcher import _default_profile_secret_scope
    except Exception:  # health: allow BLE001 -- no gateway importable means no secret scope to install (CLI/daemon context)
        yield
        return
    with _default_profile_secret_scope():
        yield


def _run_sweep(
    conns: dict[str, sqlite3.Connection],
    included: list[tuple[str, str]],
    result: DispatchResult,
    *,
    spawn_fn,
    ttl_seconds: Optional[int],
    dry_run: bool,
    max_spawn: Optional[int],
    max_in_progress: Optional[int],
    failure_limit: int,
    stale_timeout_seconds: int,
    default_assignee: Optional[str],
    max_in_progress_per_profile: Optional[int],
    reconcile_orphans: bool,
) -> None:
    """Reclaim, budget, collect, order and consume — all under the board locks."""
    kbd = _kbd()
    for slug, _resolved in included:
        board_res = kbd.DispatchResult()
        kbd._run_reclaim_phase(
            conns[slug], board_res,
            stale_timeout_seconds=stale_timeout_seconds,
            failure_limit=failure_limit,
            reconcile_orphans=reconcile_orphans,
            board=slug,
        )
        _merge_reclaim(result, board_res)

    budget, headroom = _global_budget(conns, included, max_spawn, max_in_progress, result)
    per_profile_cap, per_profile_running = _aggregate_profile_counts(
        conns, included, max_in_progress_per_profile,
    )
    candidates = _collect_candidates(
        conns, included, default_assignee, result, dry_run,
        per_profile_cap, per_profile_running,
    )
    ordered_ready, ordered_review = _order_candidates(candidates)

    # Review reservation (global starvation guard): when spawnable review work
    # exists and there is any budget, hold one slot back for it. NOT a priority
    # bypass — within the review lane, priority ordering applies. The two lanes
    # share ONE budget like legacy ``_dispatch_once_locked``: ready spends at
    # most ``budget - 1`` here, review at most what ready did not consume.
    ready_budget = budget
    if budget is not None and budget > 0 and ordered_review:
        ready_budget = max(budget - 1, 0)

    ready_used = _consume(
        ordered_ready, ready_budget, result, lane="ready",
        spawn_fn=spawn_fn, ttl_seconds=ttl_seconds, dry_run=dry_run,
        failure_limit=failure_limit, per_profile_cap=per_profile_cap,
        per_profile_running=per_profile_running, headroom=headroom,
    )
    _consume(
        ordered_review,
        None if budget is None else max(budget - ready_used, 0),
        result, lane="review",
        spawn_fn=spawn_fn, ttl_seconds=ttl_seconds, dry_run=dry_run,
        failure_limit=failure_limit, per_profile_cap=per_profile_cap,
        per_profile_running=per_profile_running, headroom=headroom,
    )
    _checkpoint_wals(conns, included)


def _merge_reclaim(total: DispatchResult, part: DispatchResult) -> None:
    """Fold one board's reclaim-phase outcome into the aggregated result."""
    total.reclaimed += part.reclaimed
    total.promoted += part.promoted
    for name in (
        "reconciled_orphans", "reaped_terminal_workers", "crashed",
        "auto_blocked", "timed_out", "stale", "rate_limited",
    ):
        getattr(total, name).extend(getattr(part, name))


def _global_budget(
    conns: dict[str, sqlite3.Connection],
    included: list[tuple[str, str]],
    max_spawn: Optional[int],
    max_in_progress: Optional[int],
    result: DispatchResult,
) -> tuple[Optional[int], dict[str, Optional[int]]]:
    """``(spawn_budget, per-board max_spawn headroom)``; ``None`` = uncapped.

    ``max_in_progress`` bounds the HOST: every included board's running tasks
    count against it. ``max_spawn`` keeps its per-board semantics inside the
    global budget. The memory-pressure guard applies once, globally.
    """
    kbd = _kbd()
    running = {slug: kbd.count_running_tasks(conns[slug]) for slug, _ in included}
    budget: Optional[int] = None
    if max_in_progress is not None:
        budget = max(max_in_progress - sum(running.values()), 0)
    headroom: dict[str, Optional[int]] = {
        slug: None if max_spawn is None else max(max_spawn - running[slug], 0)
        for slug, _ in included
    }
    pressure = kbd._memory_pressure_level()
    if pressure == "critical":
        result.memory_pressure = pressure
        _log().warning(
            "kanban dispatch: system memory pressure is critical; "
            "spawning no new workers this sweep (deferred, not dropped)"
        )
        budget = 0
    elif pressure == "elevated":
        result.memory_pressure = pressure
        if budget is None or budget > 1:
            _log().warning(
                "kanban dispatch: system memory pressure is elevated; "
                "limiting to at most 1 new worker this sweep"
            )
            budget = 1
    return budget, headroom


def _aggregate_profile_counts(
    conns: dict[str, sqlite3.Connection],
    included: list[tuple[str, str]],
    max_in_progress_per_profile: Optional[int],
) -> tuple[Optional[int], dict[str, int]]:
    """Per-profile cap resolved and its running counts AGGREGATED across boards.

    The per-board tick counts one board's running rows only; a global sweep
    must sum every included board, else the cap multiplies by board count.
    Fails open per board, like :func:`count_running_tasks_other_boards`.
    """
    cap = (
        max_in_progress_per_profile
        if isinstance(max_in_progress_per_profile, int) and max_in_progress_per_profile > 0
        else None
    )
    counts: dict[str, int] = {}
    if cap is None:
        return cap, counts
    for slug, _ in included:
        try:
            for prow in conns[slug].execute(
                "SELECT assignee, COUNT(*) AS n FROM tasks "
                "WHERE status = 'running' AND assignee IS NOT NULL "
                "GROUP BY assignee"
            ):
                counts[prow["assignee"]] = counts.get(prow["assignee"], 0) + int(prow["n"])
        except Exception:  # health: allow BLE001 -- fails open per board, like count_running_tasks_other_boards
            continue
    return cap, counts


def _collect_candidates(
    conns: dict[str, sqlite3.Connection],
    included: list[tuple[str, str]],
    default_assignee: Optional[str],
    result: DispatchResult,
    dry_run: bool,
    per_profile_cap: Optional[int],
    per_profile_running: dict[str, int],
) -> list[tuple[tuple, str, sqlite3.Connection, str, sqlite3.Row, str]]:
    """Eligible ready/review rows across boards, each tagged for consumption.

    Mirrors the :func:`_dispatch_lane_task` gates exactly (default-assignee
    fill, profile-exists, per-profile cap, respawn guard) so the global order
    is computed over what would actually spawn; the claim itself stays atomic
    inside ``_dispatch_lane_task``.

    The default-assignee fill runs at COLLECTION time, not inside the budget
    loop as legacy does: a candidate must carry its resolved assignee to be
    gated and ordered, so an unassigned P10 card can compete on priority
    against assigned cards. Known deviation: rows beyond the consumed budget
    are filled too (legacy fills only the rows it reaches), leaving them
    assigned-but-ready for a later sweep.
    """
    kbd = _kbd()
    kb = _kb
    profile_exists = kbd._profile_exists_fn()
    default_assignee = kbd._resolve_default_assignee(default_assignee)
    review_on = kbd.review_dispatch_enabled()
    candidates = []
    for slug, _ in included:
        conn = conns[slug]
        lanes = (("ready", _lane_rows_ordered(conn, "ready")),)
        if review_on:
            lanes += (("review", _lane_rows_ordered(conn, "review")),)
        for lane, rows in lanes:
            for row in rows:
                assignee = row["assignee"]
                if not assignee:
                    if lane == "ready":
                        assignee = kbd._kbda.fill_default_assignee(
                            conn, row["id"], default_assignee, result, dry_run=dry_run,
                        )
                        if not assignee:
                            continue
                    else:
                        result.skipped_unassigned.append(row["id"])
                        continue
                if profile_exists is not None and not profile_exists(assignee):
                    result.skipped_nonspawnable.append(row["id"])
                    if not dry_run:
                        _record_nonspawnable_event(kb, conn, row["id"], assignee)
                    continue
                if per_profile_cap is not None:
                    current = per_profile_running.get(assignee, 0)
                    if current >= per_profile_cap:
                        result.skipped_per_profile_capped.append((row["id"], assignee, current))
                        continue
                guard_reason = kbd.check_respawn_guard(conn, row["id"], lane=lane)
                if guard_reason is not None:
                    result.respawn_guarded.append((row["id"], guard_reason))
                    if not dry_run:
                        with kb.write_txn(conn):
                            kb._append_event(conn, row["id"], "respawn_guarded", {"reason": guard_reason})
                    continue
                candidates.append((_sort_key(slug, row), slug, conn, lane, row, assignee))
    return candidates


def _lane_rows_ordered(conn: sqlite3.Connection, status: str) -> list[sqlite3.Row]:
    """Unclaimed rows of one lane in dispatch order, with the ordering columns.

    Same WHERE/ORDER as :func:`_lane_rows` plus ``priority``/``created_at`` so
    the global comparator can re-sort across boards deterministically.
    """
    return conn.execute(
        "SELECT id, assignee, priority, created_at FROM tasks "
        f"WHERE status = '{status}' AND claim_lock IS NULL "
        "ORDER BY priority DESC, created_at ASC, id ASC"
    ).fetchall()


def _sort_key(slug: str, row: sqlite3.Row) -> tuple:
    """Global selection order: priority DESC, created_at ASC, ``(slug, id)`` tie-break.

    A NULL priority sorts last, matching ``ORDER BY priority DESC``. One shared
    comparator keeps a future direction flip (e.g. PR #158235's priority-ASC
    proposal) landing in lockstep here and in ``_lane_rows``.
    """
    priority = row["priority"]
    return (
        1 if priority is None else 0,
        -(priority or 0),
        row["created_at"] or 0,
        slug,
        row["id"],
    )


def _order_candidates(
    candidates: list[tuple[tuple, str, sqlite3.Connection, str, sqlite3.Row, str]],
) -> tuple[list, list]:
    """Split into (ready, review) lists in global selection order."""
    candidates.sort(key=lambda item: item[0])
    ready = [c for c in candidates if c[3] == "ready"]
    review = [c for c in candidates if c[3] == "review"]
    return ready, review


def _record_nonspawnable_event(kb: Any, conn: sqlite3.Connection, task_id: str, assignee: str) -> None:
    """Same once-per-condition diagnostic write as ``_dispatch_lane_task`` (#122422)."""
    with kb.write_txn(conn):
        last = conn.execute(
            "SELECT kind, payload FROM task_events WHERE task_id = ? "
            "ORDER BY created_at DESC, id DESC LIMIT 1", (task_id,)).fetchone()
        if (last is None or last["kind"] != "skipped_nonspawnable"
                or last["payload"] != kb._json_or_null({"assignee": assignee})):
            kb._append_event(conn, task_id, "skipped_nonspawnable", {"assignee": assignee})


def _consume(
    ordered: list,
    budget: Optional[int],
    result: DispatchResult,
    *,
    lane: str,
    spawn_fn,
    ttl_seconds: Optional[int],
    dry_run: bool,
    failure_limit: int,
    per_profile_cap: Optional[int],
    per_profile_running: dict[str, int],
    headroom: dict[str, Optional[int]],
) -> int:
    """Spawn candidates in global order until their budget slice is exhausted.

    Returns the number of slots this lane consumed, so the caller can share
    ONE budget across lanes (legacy ``_dispatch_once_locked`` semantics).

    Each candidate goes through the existing ``_dispatch_lane_task``: atomic
    claim, workspace resolution, ``spawn_fn``, PID persistence, hooks and
    failure recording are all unchanged. A board's ``max_spawn`` headroom is
    decremented only when its card actually consumed a slot.
    """
    kbd = _kbd()
    spawned = 0
    for _key, slug, conn, _lane, row, assignee in ordered:
        if budget is not None and spawned >= budget:
            break
        board_headroom = headroom.get(slug)
        if board_headroom is not None and board_headroom <= 0:
            continue
        if kbd._dispatch_lane_task(
            conn, row, assignee, result,
            lane=lane, dry_run=dry_run, ttl_seconds=ttl_seconds, board=slug,
            failure_limit=failure_limit, spawn_fn=spawn_fn,
            per_profile_cap=per_profile_cap, per_profile_running=per_profile_running,
        ):
            spawned += 1
            if board_headroom is not None:
                headroom[slug] = board_headroom - 1
    return spawned


def _checkpoint_wals(conns: dict[str, sqlite3.Connection], included: list[tuple[str, str]]) -> None:
    """Periodic PASSIVE WAL checkpoint per board, under the dispatch locks."""
    kbc = _kbc()
    for slug, resolved in included:
        with contextlib.suppress(Exception):
            kbc._maybe_checkpoint_wal(conns[slug], Path(resolved))


def _kbd():
    from hermes_cli import kanban_db_dispatch
    return kanban_db_dispatch


def _kbc():
    from hermes_cli import kanban_db_connect
    return kanban_db_connect


def _log():
    return _kb._log


# Late-bound origin namespaces (sibling-module pattern): imported LAST so this
# module stays importable while ``kanban_db`` is mid-import, and so tests can
# monkeypatch ``kanban_db.<name>`` and keep working.
from hermes_cli import kanban_db as _kb  # late-bound alias (sibling pattern)