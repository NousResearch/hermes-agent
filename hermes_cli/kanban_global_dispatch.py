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

Admission and fault policy (hardening):

* **Lock/cap admission.** A board whose dispatch lock is contended collects
  no candidates here (its lock owner works it), but its running workers still
  count against ``max_in_progress`` and the per-profile cap — the budget is
  host-wide, so ignoring a contended board's occupancy would overspend the
  cap. Occupancy is a point-in-time snapshot: a concurrent owner may claim
  between the count and this sweep's spawns, the same bounded race every
  legacy mixed-board tick has (``count_running_tasks_other_boards`` counts
  other boards the same way).
* **Review reservation.** One slot is held back for review only when a
  review candidate can actually consume one this sweep (legacy
  ``_any_spawnable_review`` parity); an unused reserved slot returns to the
  ready lane instead of idling (work conservation).
* **Per-board faults.** A board whose connect/reclaim/read raises is isolated:
  recorded on ``DispatchResult.failed_boards``, logged once, skipped.
  Corrupt-looking DBs are quarantined per fingerprint and retried after
  ``CORRUPT_BOARD_RETRY_AFTER_SECONDS`` or on file change, mirroring the
  legacy gateway quarantine. An unreadable board's occupancy fails open to 0
  (legacy ``count_running_tasks_other_boards`` parity), so the host cap is
  NOT unconditionally guaranteed while a board is unreadable — the documented
  conservative behavior.
* **Scope lifetime.** The whole machine flow — enumeration, locks, connect,
  reclaim, candidate collection, spawn and the aggregate tick hook — runs
  under the launch profile's secret scope and pin-first board resolution,
  mirroring the legacy gateway tick; the hook still fires strictly after the
  locks are released.
"""

from __future__ import annotations

import contextlib
import sqlite3
import time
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
    ``board=None`` strictly after the locks are released. Per-board faults are
    isolated and recorded on ``DispatchResult.failed_boards`` — see the module
    docstring's admission and fault policy.
    """
    result = _kbd().DispatchResult()
    # Dynamic attribute (not a DispatchResult field): the global sweep's
    # per-board fault telemetry. Keeping it here leaves the 2710-line
    # kanban_db_dispatch.py ratchet untouched.
    result.failed_boards = []
    with _secret_scope(), _kb.pin_first_board_resolution():
        boards = _active_boards()
        _sweep_boards(
            boards, result,
            spawn_fn=spawn_fn, ttl_seconds=ttl_seconds, dry_run=dry_run,
            max_spawn=max_spawn, max_in_progress=max_in_progress,
            failure_limit=failure_limit,
            stale_timeout_seconds=stale_timeout_seconds,
            default_assignee=default_assignee,
            max_in_progress_per_profile=max_in_progress_per_profile,
            reconcile_orphans=reconcile_orphans,
        )
        # Hook after the locks are released, still inside the launch-profile
        # scope: a slow subscriber must never stall a sibling's tick, and its
        # off-turn reads must resolve like the legacy tick's (#151126 parity).
        _kb._fire_dispatch_tick_hook(result, board=None, dry_run=dry_run)
    return result


def _sweep_boards(
    boards: list[tuple[str, str]],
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
    """Lock, connect, reclaim, budget, collect, consume — under the scopes
    :func:`dispatch_all_once` installed. Never raises on a per-board fault."""
    kbc = _kbc()
    conns: dict[str, sqlite3.Connection] = {}
    locked: list[tuple[str, str]] = []
    targets: list[tuple[str, str]] = []
    with contextlib.ExitStack() as stack:
        for slug, resolved in boards:
            if not _quarantine_allows(slug, _board_fingerprint(resolved)):
                continue  # legacy parity: a quarantined board is skipped this tick
            targets.append((slug, resolved))
            held = stack.enter_context(kbc._dispatch_tick_lock(Path(resolved)))
            if held:
                locked.append((slug, resolved))
            else:
                # Another dispatcher owns this board's lock: it is making
                # progress there. This sweep collects no candidates from it,
                # but its running workers still count against the host budget.
                result.skipped_locked = True
        try:
            conns, faults = _connect_boards(targets)
            for slug, exc in faults:
                _note_board_fault(result, slug, exc)
            # A board can lock yet fail connect: the sweep works the locked
            # boards that actually have a connection (faults already recorded).
            connected_locked = [pair for pair in locked if pair[0] in conns]
            _run_sweep(
                conns, connected_locked, result,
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


# ---------------------------------------------------------------------------
# Corrupt-board quarantine (mirrors the legacy gateway's per-fingerprint
# quarantine in kanban_watchers_dispatcher._KanbanDispatcher): a board whose
# DB fails integrity checks is skipped until the file changes or the retry
# timer expires, so one corrupt board neither aborts the sweep nor spams the
# log every tick. Module state is process-local, like the legacy dict.
# ---------------------------------------------------------------------------

CORRUPT_BOARD_RETRY_AFTER_SECONDS = 300.0

_QUARANTINED_BOARDS: dict[str, tuple[tuple[str, Optional[int], Optional[int]], float]] = {}

_CORRUPT_DB_MARKERS = ("file is not a database", "database disk image is malformed")


def reset_board_quarantine() -> None:
    """Clear the quarantine registry (test isolation seam)."""
    _QUARANTINED_BOARDS.clear()


def _board_fingerprint(resolved: str) -> tuple:
    """``(resolved_path, mtime_ns, size)`` — the legacy fingerprint shape."""
    path = Path(resolved)
    try:
        stat = path.stat()
    except OSError:
        return (resolved, None, None)
    return (resolved, stat.st_mtime_ns, stat.st_size)


def _quarantine_allows(slug: str, fingerprint: tuple) -> bool:
    """False while *slug* stays quarantined; lift (and log) otherwise."""
    entry = _QUARANTINED_BOARDS.get(slug)
    if entry is None:
        return True
    disabled_fingerprint, disabled_at = entry
    age = time.monotonic() - disabled_at
    if disabled_fingerprint == fingerprint and age < CORRUPT_BOARD_RETRY_AFTER_SECONDS:
        return False
    if disabled_fingerprint == fingerprint:
        _log().info(
            "kanban global dispatch: board %s database fingerprint unchanged "
            "after %.0fs quarantine; retrying dispatch", slug, age,
        )
    else:
        _log().info("kanban global dispatch: board %s database changed; retrying dispatch", slug)
    _QUARANTINED_BOARDS.pop(slug, None)
    return True


def _quarantine_board(slug: str, fingerprint: tuple) -> None:
    _QUARANTINED_BOARDS[slug] = (fingerprint, time.monotonic())


def _is_corrupt_db_error(exc: Exception) -> bool:
    if isinstance(exc, _kbc().KanbanDbCorruptError):
        return True
    return isinstance(exc, sqlite3.DatabaseError) and any(
        marker in str(exc).lower() for marker in _CORRUPT_DB_MARKERS
    )


def _note_board_fault(result: DispatchResult, slug: str, exc: Exception) -> None:
    """Record one isolated per-board fault (``(slug, reason)`` telemetry).

    ``failed_boards`` is a dynamic attribute initialized by
    :func:`dispatch_all_once`; ``getattr`` keeps the read off the dataclass
    type that does not declare it.
    """
    getattr(result, "failed_boards", []).append((slug, f"{type(exc).__name__}: {exc}"))


def _connect_boards(
    targets: list[tuple[str, str]],
) -> tuple[dict[str, sqlite3.Connection], list[tuple[str, Exception]]]:
    """One connection per target board, isolated per board (fault policy).

    A board whose connect raises (corrupt/unavailable DB) is recorded, logged
    once and quarantined when the error looks like corruption; the healthy
    boards keep their connections and the sweep continues. The caller closes
    every connection returned. The secret scope and pin-first resolution are
    installed by :func:`dispatch_all_once` for the whole flow, so connect
    needs no scopes of its own.
    """
    kbc = _kbc()
    conns: dict[str, sqlite3.Connection] = {}
    faults: list[tuple[str, Exception]] = []
    for slug, resolved in targets:
        try:
            conns[slug] = kbc.connect(board=slug)
        except Exception as exc:  # health: allow BLE001 -- per-board fault isolation: one unreadable board must not abort the sweep; the corrupt path logs one actionable error, the rest logs the traceback
            faults.append((slug, exc))
            if _is_corrupt_db_error(exc):
                _quarantine_board(slug, _board_fingerprint(resolved))
                _log().error(
                    "kanban global dispatch: board %s database %s is not a valid "
                    "SQLite database; skipping this board until the file changes "
                    "or the quarantine timer expires",
                    slug, resolved,
                )
            else:
                _log().exception("kanban global dispatch: board %s connect failed", slug)
    return conns, faults


@contextlib.contextmanager
def _secret_scope():
    """Best-effort gateway secret scope; a no-op where the gateway is absent.

    Installed by :func:`dispatch_all_once` around the WHOLE machine flow
    (locks, connect, reclaim, collection, spawn and the aggregate hook), so
    off-turn ``get_secret`` reads resolve like the legacy gateway tick's.
    """
    try:
        from gateway.kanban_watchers_dispatcher import _default_profile_secret_scope
    except Exception:  # health: allow BLE001 -- no gateway importable means no secret scope to install (CLI/daemon context)
        yield
        return
    with _default_profile_secret_scope():
        yield


def _run_sweep(
    conns: dict[str, sqlite3.Connection],
    locked: list[tuple[str, str]],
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
    for slug, _resolved in locked:
        board_res = kbd.DispatchResult()
        try:
            kbd._run_reclaim_phase(
                conns[slug], board_res,
                stale_timeout_seconds=stale_timeout_seconds,
                failure_limit=failure_limit,
                reconcile_orphans=reconcile_orphans,
                board=slug,
            )
        except Exception as exc:  # health: allow BLE001 -- one board's reclaim fault must not abort the sweep
            _log().exception("kanban global dispatch: board %s reclaim failed", slug)
            _note_board_fault(result, slug, exc)
            continue
        _merge_reclaim(result, board_res)

    budget, headroom = _global_budget(conns, locked, max_spawn, max_in_progress, result)
    per_profile_cap, per_profile_running = _aggregate_profile_counts(
        conns, max_in_progress_per_profile,
    )
    candidates = _collect_candidates(
        conns, locked, default_assignee, result, dry_run,
        per_profile_cap, per_profile_running,
    )
    ordered_ready, ordered_review = _order_candidates(candidates)

    # Review reservation (global starvation guard): hold one slot back ONLY
    # when a review candidate can actually consume one this sweep — a row the
    # lane loop would refuse (its board at ``max_spawn`` headroom) must not
    # pin ``ready_budget`` to 0 (legacy ``_any_spawnable_review`` parity).
    # NOT a priority bypass — within the review lane, priority ordering
    # applies. The two lanes share ONE budget like legacy
    # ``_dispatch_once_locked``: ready spends at most ``budget - 1`` here,
    # review at most what ready did not consume.
    ready_budget = budget
    reserved = 0
    if budget is not None and budget > 0 and ordered_review \
            and _review_spendable(ordered_review, headroom):
        ready_budget = max(budget - 1, 0)
        reserved = budget - ready_budget

    ready_used = _consume(
        ordered_ready, ready_budget, result, lane="ready",
        spawn_fn=spawn_fn, ttl_seconds=ttl_seconds, dry_run=dry_run,
        failure_limit=failure_limit, per_profile_cap=per_profile_cap,
        per_profile_running=per_profile_running, headroom=headroom,
    )
    review_used = _consume(
        ordered_review,
        None if budget is None else max(budget - ready_used, 0),
        result, lane="review",
        spawn_fn=spawn_fn, ttl_seconds=ttl_seconds, dry_run=dry_run,
        failure_limit=failure_limit, per_profile_cap=per_profile_cap,
        per_profile_running=per_profile_running, headroom=headroom,
    )
    if reserved and budget is not None and review_used < reserved and ready_used < budget:
        # Work conservation: review could not spend its reserved slot (claim
        # race, spawn failure) — the unused budget returns to the ready lane
        # instead of idling. Already-claimed rows fail atomically and skip.
        _consume(
            ordered_ready[ready_used:], budget - ready_used, result, lane="ready",
            spawn_fn=spawn_fn, ttl_seconds=ttl_seconds, dry_run=dry_run,
            failure_limit=failure_limit, per_profile_cap=per_profile_cap,
            per_profile_running=per_profile_running, headroom=headroom,
        )
    _checkpoint_wals(conns, locked)


def _review_spendable(
    ordered_review: list,
    headroom: dict[str, Optional[int]],
) -> bool:
    """True when any review candidate can actually consume a slot this sweep.

    Mirrors the legacy ``_any_spawnable_review`` gate: a row :func:`_consume`
    would refuse — its board at ``max_spawn`` headroom — cannot spend the
    reservation. Profile, per-profile cap and respawn gates already ran at
    collection time, so headroom is the only remaining refusal here.
    """
    for _key, slug, _conn, _lane, _row, _assignee in ordered_review:
        room = headroom.get(slug)
        if room is None or room > 0:
            return True
    return False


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
    locked: list[tuple[str, str]],
    max_spawn: Optional[int],
    max_in_progress: Optional[int],
    result: DispatchResult,
) -> tuple[Optional[int], dict[str, Optional[int]]]:
    """``(spawn_budget, per-board max_spawn headroom)``; ``None`` = uncapped.

    ``max_in_progress`` bounds the HOST: every CONNECTED board's running
    tasks count against it — including lock-contended boards, whose owners
    are spawning from them right now, so excluding their occupancy would
    overspend the cap. ``max_spawn`` keeps its per-board semantics for the
    locked boards that collect candidates. An unreadable board's occupancy
    fails open to 0 (``count_running_tasks`` parity), so the cap is not
    unconditionally guaranteed while a board is unreadable. The memory-
    pressure guard applies once, globally.
    """
    kbd = _kbd()
    running = {slug: kbd.count_running_tasks(conn) for slug, conn in conns.items()}
    budget: Optional[int] = None
    if max_in_progress is not None:
        budget = max(max_in_progress - sum(running.values()), 0)
    headroom: dict[str, Optional[int]] = {
        slug: None if max_spawn is None else max(max_spawn - running.get(slug, 0), 0)
        for slug, _ in locked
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
    max_in_progress_per_profile: Optional[int],
) -> tuple[Optional[int], dict[str, int]]:
    """Per-profile cap resolved and its running counts AGGREGATED across
    every CONNECTED board.

    The per-board tick counts one board's running rows only; a global sweep
    must sum every board — contended ones included, else the cap multiplies
    by board count and a profile running on a locked board still caps its
    cards everywhere. Fails open per board, like
    :func:`count_running_tasks_other_boards`.
    """
    cap = (
        max_in_progress_per_profile
        if isinstance(max_in_progress_per_profile, int) and max_in_progress_per_profile > 0
        else None
    )
    counts: dict[str, int] = {}
    if cap is None:
        return cap, counts
    for slug, conn in conns.items():
        try:
            for prow in conn.execute(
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
        try:
            lanes = (("ready", _lane_rows_ordered(conn, "ready")),)
            if review_on:
                lanes += (("review", _lane_rows_ordered(conn, "review")),)
        except Exception as exc:  # health: allow BLE001 -- one board's read fault must not abort the sweep
            _log().exception("kanban global dispatch: board %s candidate read failed", slug)
            _note_board_fault(result, slug, exc)
            continue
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