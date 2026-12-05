"""Dispatcher and maintenance verbs for ``hermes kanban``: ``dispatch``,
``daemon`` (deprecated standalone loop), ``tail``/``watch`` event streaming,
``gc`` and ``repair``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_workspace as kbw
from hermes_cli.kanban_output import _err, _fmt_ts, _print_json


def _kanban_config() -> dict:
    """``config.yaml`` ``kanban:`` section, or ``{}`` when config can't be loaded."""
    try:
        from hermes_cli.config import load_config
        cfg = load_config()
        return (cfg.get("kanban", {}) if isinstance(cfg, dict) else {}) or {}
    except Exception:
        return {}


def _poll_loop(interval: float, tick) -> int:
    """Run ``tick()`` every ``interval`` seconds (floor 0.1) until Ctrl-C."""
    try:
        while True:
            tick()
            time.sleep(max(0.1, interval))
    except KeyboardInterrupt:
        print("\n(stopped)")
        return 0


def _cmd_tail(args: argparse.Namespace) -> int:
    last_id = 0
    print(f"Tailing events for {args.task_id}. Ctrl-C to stop.")

    def tick():
        nonlocal last_id
        with kbc.connect_closing() as conn:
            events = kb.list_events(conn, args.task_id)
        for e in events:
            if e.id > last_id:
                pl = f" {e.payload}" if e.payload else ""
                print(f"[{_fmt_ts(e.created_at)}] {e.kind}{pl}", flush=True)
                last_id = e.id

    return _poll_loop(args.interval, tick)


def _spawn_state(spawned: list[tuple]) -> dict[str, tuple]:
    """``{task_id: (current_run_id, worker_pid)}`` for tasks this pass spawned.

    The printed count must be checkable, not trusted: a dispatcher that says
    ``Spawned: 1`` and cannot show the run row and a live PID is exactly how an
    orchestrator ends up double-dispatching (#SHA-5726).
    """
    ids = [tid for (tid, _who, _ws) in spawned]
    if not ids:
        return {}
    marks = ",".join("?" * len(ids))
    try:
        with kbc.connect_closing() as conn:
            rows = conn.execute(
                f"SELECT id, current_run_id, worker_pid FROM tasks WHERE id IN ({marks})",
                ids,
            ).fetchall()
        return {row["id"]: (row["current_run_id"], row["worker_pid"]) for row in rows}
    except Exception:
        # Read-back is evidence, never a reason to fail the dispatch that worked.
        return {}


def _spawn_state_entry(state: dict[str, tuple], task_id: str) -> dict:
    """JSON fragment for one spawned row (empty when the read-back is unavailable)."""
    if task_id not in state:
        return {}
    run_id, pid = state[task_id]
    return {"run_id": run_id, "worker_pid": pid}


_BUCKET_LABELS = {
    "spawn_failed": "raised",
    "spawn_failed_blocked": "blocked",
    "rate_limited": "rate-limited",
    "already_claimed": "claimed",
    "no_capacity": "out of capacity",
    "not_ready": "not ready",
}


def _no_spawn_reason(
    res: kbd.DispatchResult, buckets: dict[str, int], *, board_has_ready_work: bool = False
) -> str:
    """One plain sentence saying WHY this pass started nothing.

    A bare ``Spawned: 0`` reads as "board empty" or as "the dispatcher is
    broken", and both readings cause duplicate work. Every zero names its
    reason: lock held elsewhere, capacity, lost claim, a spawn that raised, a
    quota release, or genuinely nothing to do (#SHA-5726).

    The sentence must never contradict the buckets printed above it, so when
    more than one bucket is non-zero it names all of them instead of claiming
    the first one accounts for every candidate. The "empty board" answer is
    reserved for a pass that really enumerated nothing — if the board still has
    dispatchable rows that is stated, because that is the lie this issue exists
    to stop (AR finding 1, 2).
    """
    if res.skipped_locked:
        return (
            "another dispatcher holds this board's lock and is dispatching the same rows "
            "(no writes from this pass)"
        )
    if res.capacity_reason:
        n = len(res.capacity_deferred)
        return (
            f"{res.capacity_reason}. {n} ready/review row(s) wait for the next dispatcher tick "
            f"(gateway/daemon, kanban.dispatch_interval_seconds)"
        )
    # One label per bucket, and the label comes from the bucket KEY only. The
    # previous build swapped in "blocked" for every entry when any card had been
    # blocked by the circuit breaker, so a pass with spawn_failed=1,
    # already_claimed=1 printed "blocked=1, blocked=1" — two different counts
    # under one name (#SHA-5726 AR 1). no_capacity is named here too, or a pass
    # with a failed spawn plus waiting rows omits capacity entirely (AR 3).
    named = [
        f"{_BUCKET_LABELS[key]}={buckets[key]}"
        for key in (
            "spawn_failed",
            "rate_limited",
            "already_claimed",
            "no_capacity",
            "not_ready",
        )
        if buckets.get(key)
    ]
    if buckets.get("spawn_failed_blocked"):
        # Counted apart from the parent bucket, not substituted for it.
        named.append(f"blocked={buckets['spawn_failed_blocked']}")
    detail = _spawn_failure_detail(res)
    if len(named) > 1:
        # A blocked card is in this branch too (spawn_failed + blocked are two
        # keys), so the next step has to travel with the sentence: the per-card
        # truth, not a generic "wait for the next tick" (#SHA-5726 AR 2).
        next_step = _spawn_failure_next_step(res)
        return (
            f"{', '.join(named)} — nothing started, and the reason is not a single "
            f"cause: read the per-row lines above"
            + (f". {next_step}" if next_step else "")
            + (f". {detail}" if detail else "")
        )
    if buckets.get("spawn_failed"):
        if _spawn_failure_next_step(res):
            return (
                f"{buckets['spawn_failed']} row(s) were claimed and the spawn failed; "
                f"{_spawn_failure_next_step(res)}"
                + (f". {detail}" if detail else "")
            )
        return (
            f"{buckets['spawn_failed']} row(s) were claimed and the spawn raised; the claim "
            f"was released, so the card(s) wait for the next dispatcher tick"
            + (f". {detail}" if detail else "")
        )
    if buckets.get("rate_limited"):
        return (
            f"{buckets['rate_limited']} row(s) were released to ready by a provider rate limit "
            f"(no failure counted); they wait for the next dispatcher tick"
        )
    if buckets.get("already_claimed"):
        only = not any(
            buckets.get(k) for k in ("spawn_failed", "no_capacity", "not_ready")
        ) and not res.rate_limited
        if only:
            return (
                f"every candidate was claimed by another dispatcher first "
                f"({buckets['already_claimed']} row(s)); those workers own the cards"
            )
        return (
            f"{buckets['already_claimed']} candidate(s) were claimed by another dispatcher "
            f"first; other rows were not claimed (see the buckets above)"
        )
    if buckets.get("not_ready"):
        return f"{buckets['not_ready']} row(s) are not dispatchable yet (reasons above)"
    if board_has_ready_work:
        # Every bucket is zero yet the board still holds dispatchable work. This
        # is the exact shape AR measured: a spawn raised, the card was released
        # back to ready, and the failure was not counted anywhere. Say the
        # half-truth out loud rather than assert an empty board.
        return (
            "nothing was spawned, but this board still has ready/review rows — they were "
            "left waiting without a named reason (dispatcher bug: report it, do not re-dispatch)"
        )
    return "no ready or review rows on this board"


def _spawn_failure_next_step(res: kbd.DispatchResult) -> str:
    """What happens to a spawn failure NEXT: the truth per card, not one guess.

    Three shapes, and they need three different instructions:

    * the spawn merely raised and the claim was released — the card is back in
      its lane and the next dispatcher tick picks it up again;
    * the card was blocked by the circuit breaker on the plain failure budget —
      ``recompute_ready`` skips it while ``consecutive_failures`` sits at the
      limit, so it needs an operator to raise ``max_retries``/the failure limit
      or reassign it, and it does not come back on its own;
    * the block is sticky (explicit block, protocol violation, terminal provider)
      — same operator action, and ``recompute_ready`` will never lift it.

    Telling a blocked card it "waits for the next dispatcher tick" is the AR-2
    defect: the next tick skips it (#SHA-5726 AR 2).
    """
    blocked = len(res.spawn_failed_blocked)
    stuck = [tid for tid in res.spawn_failed_stuck if tid in res.spawn_failed_blocked]
    if not blocked:
        return ""
    waits = [tid for tid in res.spawn_failed if tid not in res.spawn_failed_blocked]
    parts = []
    if blocked == len(res.spawn_failed):
        parts.append(
            f"{blocked} row(s) hit the failure limit and are blocked: the dispatcher will not "
            f"respawn them; an operator must raise the retry budget or reassign the card"
        )
    else:
        if waits:
            parts.append(
                f"{len(waits)} row(s) wait for the next dispatcher tick"
            )
        parts.append(
            f"{blocked} hit the failure limit and are blocked for an operator "
            f"(no automatic respawn)"
        )
    if stuck and len(stuck) == blocked:
        parts.append("the block is sticky, so it will not lift on its own")
    elif stuck:
        parts.append(f"{len(stuck)} of the blocked cards are sticky")
    return "; ".join(parts)


def _spawn_failure_detail(res: kbd.DispatchResult) -> str:
    """Name the spawn failures by kind when the buckets cannot tell them apart."""
    parts = []
    if res.spawn_failed_blocked:
        parts.append(
            f"blocked by the circuit breaker (operator action): {', '.join(res.spawn_failed_blocked)}"
        )
    if res.spawn_failed_infrastructure:
        parts.append(
            f"the host refused the worker, no retry spent: {', '.join(res.spawn_failed_infrastructure)}"
        )
    return "; ".join(parts)


def _board_has_ready_work() -> bool:
    """True when the active board still holds a row a dispatcher could act on.

    Read-only, best effort, and deliberately narrow: it only decides whether a
    pass that started nothing may say "no ready or review rows". A read error
    answers False so an unreadable board never manufactures a bug report.
    """
    try:
        with kbc.connect_closing() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM tasks WHERE status IN ('ready', 'review')"
            ).fetchone()
        return bool(row and int(row["n"]) > 0)
    except Exception:
        return False


def _cmd_dispatch(args: argparse.Namespace) -> int:
    # Honour kanban.default_assignee, kanban.max_in_progress,
    # kanban.max_in_progress_per_profile and kanban.max_spawn with the same
    # semantics as the gateway dispatch path.
    try:
        from hermes_cli.config import load_config
        _cfg = load_config()
        _kanban_cfg = _cfg.get("kanban", {}) if isinstance(_cfg, dict) else {}
        default_assignee = (_kanban_cfg.get("default_assignee") or "").strip() or None
        max_in_progress_per_profile = kbd._positive_int(
            _kanban_cfg.get("max_in_progress_per_profile"), None
        )
        # Memory-derived default when unset — same fallback the gateway applies.
        max_in_progress = kbd.resolve_max_in_progress(
            kbd._positive_int(_kanban_cfg.get("max_in_progress"), None)
        )
        # CLI --max is the more explicit signal, so it wins over kanban.max_spawn.
        cli_max = getattr(args, "max", None)
        max_spawn = (
            cli_max if cli_max is not None else kbd._positive_int(_kanban_cfg.get("max_spawn"), None)
        )
    except Exception:
        default_assignee = max_in_progress_per_profile = max_in_progress = None
        max_spawn = getattr(args, "max", None)
    with kbc.connect_closing() as conn:
        res = kbd.dispatch_once(
            conn,
            dry_run=args.dry_run,
            max_spawn=max_spawn,
            max_in_progress=max_in_progress,
            failure_limit=getattr(args, "failure_limit", kbd.DEFAULT_FAILURE_LIMIT),
            default_assignee=default_assignee,
            max_in_progress_per_profile=max_in_progress_per_profile,
        )
    dry = bool(getattr(args, "dry_run", False))
    buckets = res.bucket_counts()
    # Read back the run + pid this pass created, so the printed count can be
    # checked instead of trusted (#SHA-5726). Empty on dry runs: nothing ran.
    spawn_state = _spawn_state(res.spawned) if (res.spawned and not dry) else {}
    if getattr(args, "json", False):
        _print_json({
            **{k: getattr(res, k)
               for k in ("reclaimed", "crashed", "timed_out", "stale", "auto_blocked", "promoted",
                         "reaped_terminal_workers")},
            "dry_run": dry,
            "buckets": buckets,
            "spawned": [
                {
                    "task_id": tid,
                    "assignee": who,
                    "workspace": ws,
                    **_spawn_state_entry(spawn_state, tid),
                }
                for (tid, who, ws) in res.spawned
            ],
            "claim_lost": res.claim_lost,
            "spawn_failed": res.spawn_failed,
            "spawn_failed_blocked": res.spawn_failed_blocked,
            "spawn_failed_infrastructure": res.spawn_failed_infrastructure,
            "capacity_deferred": res.capacity_deferred,
            "capacity_reason": res.capacity_reason,
            "spawn_budget": res.spawn_budget,
            "skipped_unassigned": res.skipped_unassigned,
            "skipped_nonspawnable": res.skipped_nonspawnable,
            "skipped_per_profile_capped": [
                {"task_id": tid, "assignee": who, "current": current}
                for (tid, who, current) in res.skipped_per_profile_capped
            ],
            "auto_assigned_default": res.auto_assigned_default,
            "respawn_guarded": [
                {"task_id": tid, "reason": reason}
                for (tid, reason) in res.respawn_guarded
            ],
            "rate_limited": res.rate_limited,
            "skipped_locked": res.skipped_locked,
            "memory_pressure": res.memory_pressure,
        }, ascii=True)
        return 0
    print(f"Reclaimed:    {res.reclaimed}")
    if res.reaped_terminal_workers:
        print(f"Reaped workers of finished tasks: {', '.join(res.reaped_terminal_workers)}")
    for label, items in (
        ("Crashed:     ", res.crashed),
        ("Timed out:   ", res.timed_out),
        ("Stale:       ", res.stale),
        ("Auto-blocked:", res.auto_blocked),
    ):
        print(f"{label} {len(items)}")
        if items:
            print(f"  {', '.join(items)}")
    print(f"Promoted:     {res.promoted}")
    # One labeled count per bucket. A single opaque total made "0" mean any of
    # four different things, and orchestrators re-dispatched on it.
    if dry:
        print(f"Would spawn:  {buckets['spawned']}  (dry run — nothing was started)")
    else:
        print(f"Spawned:      {buckets['spawned']}")
    print(f"Already claimed: {buckets['already_claimed']}")
    print(f"No capacity:  {buckets['no_capacity']}")
    print(f"Not ready:    {buckets['not_ready']}")
    # A claim that was released after a failed spawn, and a quota release, are
    # neither "spawned" nor "not ready": before these lines they printed nothing
    # and the pass read as an empty board (#SHA-5726 AR finding 1).
    if buckets["spawn_failed"]:
        print(f"Spawn failed: {buckets['spawn_failed']}")
    tag = " (dry)" if dry else ""
    for tid, who, ws in res.spawned:
        run_note = ""
        if tid in spawn_state:
            run_id, pid = spawn_state[tid]
            run_note = f"  run={run_id if run_id is not None else '-'} pid={pid if pid is not None else '-'}"
        print(f"  - {tid}  ->  {who}  @ {ws or '-'}{run_note}{tag}")
    if res.auto_assigned_default:
        print(
            f"Auto-assigned to kanban.default_assignee={default_assignee!r}: "
            f"{', '.join(res.auto_assigned_default)}"
        )
    if res.skipped_unassigned:
        print(f"Skipped (unassigned): {', '.join(res.skipped_unassigned)}")
    for tid, who, current in res.skipped_per_profile_capped:
        print(f"Deferred ({who} at per-profile cap, {current} running): {tid}")
    if res.skipped_nonspawnable:
        print(
            f"Skipped (non-spawnable assignee — terminal lane, OK): "
            f"{', '.join(res.skipped_nonspawnable)}"
        )
    for tid, reason in res.respawn_guarded:
        print(f"Guarded ({reason}): {tid}")
    if res.rate_limited:
        print(f"Rate-limited (released to ready, no failure counted): {', '.join(res.rate_limited)}")
    if res.claim_lost:
        print(f"Claimed by another dispatcher first: {', '.join(res.claim_lost)}")
    if res.spawn_failed:
        waits = [tid for tid in res.spawn_failed if tid not in res.spawn_failed_blocked]
        if waits:
            print(f"Spawn failed (claim released, card waits): {', '.join(waits)}")
        if res.spawn_failed_blocked:
            print(f"Spawn failed (blocked by the failure limit): {', '.join(res.spawn_failed_blocked)}")
            if res.spawn_failed_stuck:
                print(
                    "  will not respawn on the next tick (operator action): "
                    f"{', '.join(res.spawn_failed_stuck)}"
                )
        if res.spawn_failed_infrastructure:
            print(f"  host refused the worker (no retry spent): {', '.join(res.spawn_failed_infrastructure)}")
    if res.skipped_locked:
        print("Skipped: another dispatcher holds this board's lock (no writes this tick)")
    if res.memory_pressure:
        print(f"Memory pressure {res.memory_pressure}: new workers restricted this tick")
    if res.capacity_reason:
        print(f"Capacity: {res.capacity_reason}")
    if res.capacity_deferred:
        shown = ", ".join(res.capacity_deferred[:10])
        rest = len(res.capacity_deferred) - 10
        more = f" (+{rest} more)" if rest > 0 else ""
        print(f"Deferred to the next dispatcher tick: {shown}{more}")
    if not dry and not res.spawned:
        print(
            f"Nothing started this pass: "
            f"{_no_spawn_reason(res, buckets, board_has_ready_work=_board_has_ready_work())}"
        )
    return 0


_DAEMON_DEPRECATED = (
    "hermes kanban daemon: DEPRECATED — the dispatcher now runs\ninside the gateway. To use "
    "kanban:\n\n    hermes gateway start       # starts the gateway + embedded dispatcher\n\nReady "
    "tasks will be picked up on the next dispatcher tick\n(default: every 60 seconds). Configure "
    "via config.yaml:\n\n    kanban:\n      dispatch_in_gateway: true      # default\n      "
    "dispatch_interval_seconds: 60\n      failure_limit: 2              # consecutive non-success "
    "attempts before auto-block\n\nRunning both the gateway AND this standalone daemon will\nrace "
    "for claims. If you truly need the old standalone\ndaemon (no gateway available), rerun with "
    "--force."
)


def _cmd_daemon(args: argparse.Namespace) -> int:
    """Deprecated — the dispatcher now runs inside the gateway. Kept so old
    scripts/systemd units get a clear migration message; ``--force`` (hidden
    from --help) keeps the standalone loop for hosts that truly cannot run the
    gateway. The default path exits 2 so nobody accidentally runs two
    dispatchers against the same kanban.db."""
    if not getattr(args, "force", False):
        return _err(_DAEMON_DEPRECATED, 2)

    # Init before printing "started" so the DB path is right and init errors
    # surface immediately.
    kb.init_db()

    pidfile = getattr(args, "pidfile", None)
    if pidfile:
        try:
            Path(pidfile).parent.mkdir(parents=True, exist_ok=True)
            Path(pidfile).write_text(str(os.getpid()), encoding="utf-8")
        except OSError as exc:
            print(f"warning: could not write pidfile {pidfile}: {exc}", file=sys.stderr)

    verbose = bool(getattr(args, "verbose", False))
    print(
        f"Kanban dispatcher running STANDALONE via --force (interval={args.interval}s, "
        f"pid={os.getpid()}). Ctrl-C to stop. NOTE: if a gateway is also running with "
        f"dispatch_in_gateway=true (default), you have two dispatchers racing for claims.",
        file=sys.stderr,
    )

    # Health telemetry: warn when every tick finds ready work but spawns
    # nothing (broken profile, PATH drift, missing venv, credential loss) —
    # the per-task breaker auto-blocks quietly, so the operator needs a signal.
    HEALTH_WINDOW = 6  # ticks (default 30s at interval=5)
    health_state = {"bad_ticks": 0, "last_warn_at": 0}

    def _ready_queue_nonempty() -> bool:
        """Is there a ready+assigned+unclaimed task the dispatcher would spawn for?
        Control-plane lanes pulled via ``claim_task`` are correctly idle, not stuck."""
        try:
            with kbc.connect_closing() as conn:
                return kbd.has_spawnable_ready(conn)
        except Exception:
            return False

    def _on_tick(res):
        ready_pending = bool(res.skipped_unassigned) or _ready_queue_nonempty()
        if ready_pending and not res.spawned:
            health_state["bad_ticks"] += 1
        else:
            health_state["bad_ticks"] = 0
        # Warn once per HEALTH_WINDOW bad ticks, at most every 5 minutes.
        if health_state["bad_ticks"] >= HEALTH_WINDOW:
            now = int(time.time())
            if now - health_state["last_warn_at"] >= 300:
                held = kbd.describe_suppression([res])
                held = f" Last tick held back: {held}." if held else ""
                print(
                    f"[{_fmt_ts(now)}] WARN dispatcher stuck: ready queue non-empty for "
                    f"{health_state['bad_ticks']} consecutive ticks but 0 workers spawned "
                    f"successfully.{held} Check profile health (venv, PATH, credentials) and `hermes "
                    f"kanban list --status ready` / `hermes kanban list --status blocked` for "
                    f"recent spawn_failed tasks.",
                    file=sys.stderr, flush=True,
                )
                health_state["last_warn_at"] = now
        if not verbose:
            return
        did_work = (
            res.reclaimed or res.crashed or res.timed_out or res.promoted
            or res.spawned or res.auto_blocked or res.stale
        )
        if did_work:
            print(
                f"[{_fmt_ts(int(time.time()))}] reclaimed={res.reclaimed} "
                f"crashed={len(res.crashed)} timed_out={len(res.timed_out)} stale={len(res.stale)} "
                f"promoted={res.promoted} spawned={len(res.spawned)} "
                f"auto_blocked={len(res.auto_blocked)}",
                flush=True,
            )

    try:
        kbd.run_daemon(
            interval=args.interval,
            max_spawn=args.max,
            failure_limit=getattr(args, "failure_limit", kbd.DEFAULT_FAILURE_LIMIT),
            on_tick=_on_tick,
        )
    finally:
        if pidfile:
            try:
                Path(pidfile).unlink()
            except OSError:
                pass
    print("(dispatcher stopped)")
    return 0


def _cmd_watch(args: argparse.Namespace) -> int:
    """Live-stream task_events to the terminal."""
    kinds = {k.strip() for k in args.kinds.split(",") if k.strip()} if args.kinds else None
    print(f"Watching kanban events (initial board '{kb.get_current_board()}'). Ctrl-C to stop.", flush=True)
    # Seed cursor at the latest id so we don't replay history.
    with kbc.connect_closing() as conn:
        cursor = int(conn.execute("SELECT COALESCE(MAX(id), 0) AS m FROM task_events").fetchone()["m"])

    def tick():
        nonlocal cursor
        with kbc.connect_closing() as conn:
            rows = conn.execute(
                "SELECT e.id, e.task_id, e.kind, e.payload, e.created_at,        t.assignee, "
                "t.tenant FROM task_events e LEFT JOIN tasks t ON t.id = e.task_id WHERE e.id > ? "
                "ORDER BY e.id ASC LIMIT 200",
                (cursor,),
            ).fetchall()
        for r in rows:
            cursor = max(cursor, int(r["id"]))
            if (kinds and r["kind"] not in kinds) or (args.assignee and r["assignee"] != args.assignee) \
                    or (args.tenant and r["tenant"] != args.tenant):
                continue
            try:
                payload = json.loads(r["payload"]) if r["payload"] else None
            except Exception:
                payload = None
            pl = f" {payload}" if payload else ""
            print(
                f"[{_fmt_ts(kb._to_epoch(r['created_at']))}] {r['task_id']:10s} "
                f"{r['kind']:18s} (@{r['assignee'] or '-'}){pl}",
                flush=True,
            )

    return _poll_loop(args.interval, tick)


def _cmd_gc(args: argparse.Namespace) -> int:
    """Remove archived tasks' scratch workspaces, old events, and old worker logs."""
    import shutil
    event_days = getattr(args, "event_retention_days", 30)
    log_days = getattr(args, "log_retention_days", 30)
    if event_days < 0 or log_days < 0:
        return _err("kanban gc: retention days must be >= 0 (0 disables that sweep)", 2)
    scratch_root = kb.workspaces_root()
    removed_ws = 0
    with kbc.connect_closing() as conn:
        rows = conn.execute(
            "SELECT id, workspace_kind, workspace_path, branch_name FROM tasks "
            "WHERE status = 'archived'"
        ).fetchall()
        for row in rows:
            if row["workspace_kind"] == "worktree":
                # Backstop for worktrees that escaped the completion/archive hook.
                # Same safety predicate: only clean, fully-pushed worktrees go.
                wt_path = row["workspace_path"]
                if wt_path and Path(wt_path).is_dir():
                    if kbw._defer_shared_worktree_cleanup(conn, row["id"], wt_path):
                        continue
                    kbw._cleanup_worktree_workspace(row["id"], wt_path, row["branch_name"])
                    if not Path(wt_path).is_dir():
                        removed_ws += 1
                continue
            if row["workspace_kind"] != "scratch":
                continue
            path = Path(row["workspace_path"] or (scratch_root / row["id"]))
            # Same containment predicate as completion cleanup (#28818): strictly below a
            # managed root, never the root itself (which holds every task's scratch dir).
            # Cheap existence/symlink check first: most rows were already cleaned at
            # completion, and rmtree refuses a symlink (so it must not be counted).
            if not path.is_dir() or path.is_symlink() or not kbw._is_managed_scratch_path(path):
                continue
            if kbw._defer_shared_workspace_cleanup(conn, row["id"], path):
                continue
            shutil.rmtree(path, ignore_errors=True)
            if not path.exists():
                removed_ws += 1

    removed_events = 0
    if event_days:
        with kbc.connect_closing() as conn:
            removed_events = kb.gc_events(conn, older_than_seconds=event_days * 24 * 3600)
    removed_logs = kb.gc_worker_logs(older_than_seconds=log_days * 24 * 3600) if log_days else 0
    print(f"GC complete: {removed_ws} workspace(s), "
          f"{removed_events} event row(s), {removed_logs} log file(s) removed")
    return 0


def _cmd_repair(args: argparse.Namespace) -> int:
    """Integrity check + narrow index-REINDEX auto-repair. Dispatched BEFORE
    the auto ``kb.init_db()`` (init refuses corrupt DBs). Exit 0 = healthy /
    repaired / no DB file, 1 = still corrupt."""
    try:
        report = kbc.repair_db()
    except Exception as exc:  # locked/busy probe, unexpected I/O
        return _err(f"kanban repair: {exc}")

    if getattr(args, "json", False):
        _print_json({
            "status": report.status,
            "db_path": str(report.db_path),
            "messages": report.messages,
            "post_repair_messages": report.post_repair_messages,
            "backup_path": str(report.backup_path) if report.backup_path else None,
            "reindexed": report.reindexed,
        }, ascii=True)
        return 0 if report.status in {"ok", "repaired", "missing"} else 1

    if report.status == "missing":
        print(f"No kanban DB at {report.db_path} — nothing to repair.")
        return 0
    if report.status == "ok":
        print(f"{report.db_path}: integrity_check ok — no repair needed.")
        return 0
    if report.status == "repaired":
        print(f"{report.db_path}: repaired.")
        print(f"  reindexed: {', '.join(report.reindexed)}")
        if report.backup_path:
            print(f"  pre-repair backup: {report.backup_path}")
        print("  integrity_check now ok.")
        return 0
    # still corrupt
    def err(line: str) -> None:
        print(line, file=sys.stderr)

    err(f"{report.db_path}: CORRUPT.")
    for line in (report.messages or [])[:10]:
        err(f"  {line}")
    if report.reindexed:
        err(f"  REINDEX ({', '.join(report.reindexed)}) attempted but integrity_check is still failing:")
        for line in (report.post_repair_messages or [])[:10]:
            err(f"    {line}")
    else:
        err("  Not an index-only failure — automatic REINDEX repair does not apply (fail-closed).")
    if report.backup_path:
        err(f"  corrupt copy quarantined at: {report.backup_path}")
    err(
        "  Recover manually (copy kanban.db aside FIRST, then run "
        "`sqlite3 <copy> \".recover\"` into a fresh file — never against "
        "the live path, a WAL-reset-vulnerable sqlite3 CLI can corrupt it "
        "further) or move the file aside to start a new board."
    )
    return 1
