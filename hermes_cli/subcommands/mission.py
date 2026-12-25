"""``hermes mission`` — persistent missions: executor/evaluator pair until put to sleep.

A mission is a directory under ``~/plans`` (``YYYY-MM/YYYY-MM-DD_HHMM_<slug>``)
with a file protocol (goal/plan/status/log/directives/INBOX/run). The
supervisor drives executor cycles and evaluator runs and reacts only to
process exits, file changes and stalls — no scheduler.

Quick start::

    hermes mission init my-goal --title "Ship the thing"
    $EDITOR ~/plans/<month>/<...>_my-goal/goal.md     # fill the charter
    hermes mission start <mission_dir>                # systemd spine
    hermes mission inbox <mission_dir> "steering note"
    hermes mission status <mission_dir>
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path

from hermes_cli.mission import spines
from hermes_cli.mission.store import MissionStore, default_plans_root
from hermes_cli.mission.supervisor import Supervisor

SPINES = ("systemd", "daemon", "tmux")


def _store(args: argparse.Namespace) -> MissionStore:
    root = Path(args.mission_dir).expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(
            f"mission directory not found: {root} — create one with "
            "`hermes mission init <slug>` or pass an existing mission dir"
        )
    return MissionStore(root)


def _apply_overrides(store: MissionStore, args: argparse.Namespace) -> None:
    """Persist CLI tunables to run/state.json before the supervisor loads them.

    CLI flags are just another external tunable edit: the supervisor merges
    tunables from disk before every save, so these survive later writes.
    Flag ``dest`` values match the tunable keys exactly — a mismatched dest
    silently drops the flag.
    """
    overrides = {}
    for key in (
        "stall_minutes",
        "max_turns",
        "run_budget_seconds",
        "eval_run_budget_seconds",
    ):
        value = getattr(args, key, None)
        if value is not None:
            overrides[key] = value
    if getattr(args, "evaluator_profile", None):
        overrides["evaluator_profile"] = args.evaluator_profile
    if getattr(args, "yolo", None) is not None:
        overrides["yolo"] = args.yolo
    if not overrides:
        return
    store.set_tunables(overrides)


def _active_profile(args: argparse.Namespace) -> str:
    """The profile this CLI invocation runs under.

    ``main`` consumes the top-level ``--profile`` before subcommand parsing,
    so the env var alone misses it — ask the profile resolver.
    """
    if getattr(args, "profile", None):
        return args.profile
    try:
        from hermes_cli.profiles import get_active_profile_name

        return get_active_profile_name()
    except Exception:  # health: allow BLE001 -- profile resolution is best-effort here: any failure falls back to the explicit env/default, never blocks mission start
        return os.environ.get("HERMES_PROFILE", "default")


# --- verbs ---------------------------------------------------------------------
def cmd_init(args: argparse.Namespace) -> int:
    store = MissionStore.init(
        args.slug, args.title, Path(args.root).expanduser() if args.root else None
    )
    print(f"mission: {store.root}")
    print(
        f"next: fill {store.goal} (Goal / Constraints / Acceptance criteria / Done means),"
    )
    print("      then `hermes mission start <mission_dir>`")
    return 0


def cmd_start(args: argparse.Namespace) -> int:
    store = _store(args)
    if store.goal_is_unfilled():
        raise SystemExit(
            f"{store.goal} still carries the init placeholders — fill in the "
            "charter (Goal / Constraints / Acceptance criteria / Done means) "
            "before starting; the evaluator verifies these criteria itself"
        )
    # YOLO is frozen into the executor session's creation policy at the
    # gateway: an existing session cannot be re-tuned. Check BEFORE any
    # override is applied so a refused start mutates nothing, and treat a
    # legacy session with no recorded creation policy as unknown.
    state = store.load_state()
    if state.get("executor_session") and getattr(args, "yolo", None) is not None:
        recorded = state.get("session_yolo")
        if recorded is None or bool(recorded) != bool(args.yolo):
            raise SystemExit(
                "--yolo/--no-yolo cannot change a live executor session "
                f"(session {state['executor_session']} "
                + (
                    "has no recorded creation policy"
                    if recorded is None
                    else f"was created with yolo={bool(recorded)}"
                )
                + "); the setting applies when a new session is bootstrapped"
            )
    _apply_overrides(store, args)
    # The executor profile is pinned at start (children pass --profile
    # explicitly) so later launches cannot silently switch profiles.
    # Written via the locked read-modify-write path: an incumbent
    # supervisor's progress between our read and write is never lost.
    store.set_session_config({"profile": _active_profile(args), "spine": args.spine})
    store.clear_flag("SLEEP")
    extra = ["--poll-interval", str(args.poll_interval)]
    if args.spine == "systemd":
        unit = spines.start_systemd(store, extra)
        print(f"unit: {unit} (active, enabled at boot)")
    elif args.spine == "daemon":
        pid = spines.start_daemon(store, extra)
        print(f"daemon pid {pid} (detached)")
    else:
        name = spines.start_tmux(store, extra)
        print(f"tmux session: {name} (attach: tmux attach -t {name})")
    print(f"watch: tail -f {store.run / 'supervisor.log'}")
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    store = _store(args)
    record = spines.spine_record(store)
    spine = record.get("spine") if record else "unknown"
    if not spines.stop(store):
        # a refused/unconfirmed stop keeps the spine record and reports
        # failure — never claim success over an unverified stop
        raise SystemExit(
            f"stop not confirmed ({spine} spine) — inspect "
            f"{store.run / 'pid'} and the process before retrying"
        )
    print(f"stopped ({spine} spine)")
    return 0


def cmd_sleep(args: argparse.Namespace) -> int:
    store = _store(args)
    store.set_flag("SLEEP")
    print(
        f"sleep flag set — the current cycle drains, then the supervisor exits: {store.run / 'SLEEP'}"
    )
    return 0


def cmd_wake(args: argparse.Namespace) -> int:
    store = _store(args)
    store.clear_flag("SLEEP")
    record = spines.spine_record(store)
    if record and record.get("spine") == "systemd":
        # Restart exactly the recorded configuration — never a leftover unit
        # from a different spine or with different launch arguments.
        spines.start_systemd(store, record.get("extra", []))
        print(f"awake: {record.get('handle', spines.unit_name(store))} restarted")
        return 0
    if record and record.get("spine") == "daemon":
        pid = spines.start_daemon(store, record.get("extra", []))
        print(f"awake: daemon pid {pid}")
        return 0
    if record and record.get("spine") == "tmux":
        name = spines.start_tmux(store, record.get("extra", []))
        print(f"awake: tmux session {name}")
        return 0
    print(
        "sleep flag removed — no recorded spine to restart; start the "
        f"supervisor: `hermes mission start {store.root}`"
    )
    return 0


def cmd_pause(args: argparse.Namespace) -> int:
    store = _store(args)
    import uuid

    # operator-created pauses carry the same locked identity semantics as
    # escalation pauses: a resume may only release the pause it observed
    store.set_flag_locked("PAUSE", uuid.uuid4().hex)
    print(
        "paused — no new cycles; answer in INBOX.md, then `hermes mission resume <dir>`"
    )
    return 0


def cmd_resume(args: argparse.Namespace) -> int:
    store = _store(args)
    # ONE locked durable transition (with a pending-generation bump), THEN
    # release PAUSE: the resume acknowledges an interrupted stop and requests
    # the INBOX evaluation. The generation bump means a supervisor resolving
    # an OLDER pending request can never overwrite this one. in_flight is
    # deliberately NOT touched: a live incumbent still owns that marker and
    # resolves it at cycle completion; a resume alone does not abandon a
    # running execution (recovery treats pending INBOX as the explicit
    # acknowledgement when the supervisor is down).
    # Bind the acknowledgement to the SPECIFIC unresolved execution on
    # disk (its unique token): a later interruption carries a new token and
    # is never acknowledged by this resume.
    observed_pause = store.flag_token("PAUSE")
    updates: dict = {"last_stop": "acknowledged", "pending_eval": "INBOX"}
    try:
        state = store.load_state()
    except ValueError as exc:
        raise SystemExit(f"cannot resume: {exc}") from exc
    in_flight = state.get("in_flight")
    if isinstance(in_flight, dict) and in_flight.get("token"):
        updates["ack_in_flight"] = in_flight["token"]
    try:
        store.set_operator_transition(updates)
    except ValueError as exc:
        raise SystemExit(f"cannot resume: {exc}") from exc
    # Release only the pause we OBSERVED: if a newer escalation replaced it
    # (a fresh token) while this command ran, that pause stands — the
    # operator must answer the new escalation and resume again.
    if not store.clear_flag_if("PAUSE", observed_pause):
        print(
            "note: a newer escalation arrived while resuming — its pause "
            "stands; answer it in INBOX and resume again"
        )
    print("resumed — the supervisor processes INBOX on its next loop")
    return 0


def cmd_inbox(args: argparse.Namespace) -> int:
    store = _store(args)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    with store.inbox.open("a", encoding="utf-8") as fh:
        fh.write(f"- [{stamp}] human: {' '.join(args.text)}\n")
    print(f"queued (read at the next cycle boundary): {store.inbox}")
    return 0


def _spine_liveness(store: MissionStore) -> str:
    record = spines.spine_record(store)
    spine = record.get("spine") if record else None
    if spine == "systemd":
        try:
            return spines.systemd_status(store)
        except OSError:
            return "unknown (systemctl unavailable)"
    if spine == "daemon":
        return "running" if spines.daemon_pid(store) is not None else "not running"
    if spine == "tmux":
        from hermes_platform.resolver import locate_command

        tmux = locate_command("tmux").command
        if not tmux:
            return "unknown (tmux unavailable)"
        import subprocess

        probe = subprocess.run(
            [*tmux, "has-session", "-t", spines.tmux_session_name(store)],
            capture_output=True,
            timeout=30,
            check=False,
        )
        return "running" if probe.returncode == 0 else "not running"
    return "not running (no spine record)"


def cmd_status(args: argparse.Namespace) -> int:
    store = _store(args)
    state = store.load_state()
    record = spines.spine_record(store)
    spine = record.get("spine") if record else state.get("spine") or "none"
    liveness = _spine_liveness(store)
    flags = [f for f in ("SLEEP", "PAUSE") if store.has_flag(f)]
    print(f"mission:  {store.root}")
    print(f"spine:    {spine} ({liveness})")
    print(f"cycle:    {state['cycle']}  session: {state.get('executor_session')}")
    print(f"verdict:  last directive {state.get('last_directive')}")
    print(f"flags:    {', '.join(flags) if flags else 'none'}")
    if store.has_flag("PAUSE") and (store.run / "ESCALATION.md").exists():
        print(
            f"ESCALATION waiting — read {store.run / 'ESCALATION.md'}, answer in INBOX.md"
        )
    log = store.run / "supervisor.log"
    if log.exists():
        lines = log.read_text(encoding="utf-8-sig").strip().splitlines()
        print("recent:")
        for line in lines[-3:]:
            print(f"  {line}")
    return 0


def cmd_supervise(args: argparse.Namespace) -> int:
    store = _store(args)
    supervisor = Supervisor(store, poll_interval=args.poll_interval)
    return supervisor.run()


def cmd_list(args: argparse.Namespace) -> int:
    root = Path(args.root).expanduser() if args.root else default_plans_root()
    if not root.is_dir():
        print(
            f"no missions under {root} — create one with `hermes mission init <slug>`"
        )
        return 0
    found = 0
    for month_dir in sorted(
        p for p in root.iterdir() if p.is_dir() and p.name[:2].isdigit()
    ):
        for mission_dir in sorted(month_dir.iterdir()):
            if not (mission_dir / "goal.md").exists():
                continue
            store = MissionStore(mission_dir)
            state = store.load_state()
            flags = "".join(
                [
                    "S" if store.has_flag("SLEEP") else "-",
                    "P" if store.has_flag("PAUSE") else "-",
                ]
            )
            print(f"{flags}  cycle {state['cycle']:<4} {mission_dir}")
            found += 1
    if not found:
        print(f"no missions under {root}")
    return 0


# --- parser ----------------------------------------------------------------------
def build_mission_parser(subparsers) -> None:
    """Attach the ``mission`` subcommand tree."""
    parser = subparsers.add_parser(
        "mission",
        help="Persistent missions: executor/evaluator sessions until put to sleep",
        description="Run a mission continuously until put to sleep. An executor "
        "session does the work (headless resume-cycles, can swarm subagents); "
        "an evaluator session on a separate profile owns the goal: decomposes "
        "it into checkpoints, refines instructions, redirects drift, "
        "re-verifies evidence and detects done. A supervisor state machine "
        "keeps both alive — no scheduler, it reacts to process exits, file "
        "changes and stalls. See `hermes mission <verb> --help`.",
    )
    verbs = parser.add_subparsers(dest="mission_action", required=True)

    init_p = verbs.add_parser("init", help="Create a mission directory")
    init_p.add_argument("slug", help="kebab-case mission slug")
    init_p.add_argument("--title", default=None, help="human title (default: slug)")
    init_p.add_argument(
        "--root", default=None, help=f"plans root (default: {default_plans_root()})"
    )
    init_p.set_defaults(func=cmd_init)

    start_p = verbs.add_parser(
        "start", help="Start (or restart) a mission's supervisor"
    )
    _add_mission_dir(start_p)
    start_p.add_argument(
        "--spine",
        choices=SPINES,
        default="systemd",
        help="persistence spine (default: systemd — reboot-proof)",
    )
    start_p.add_argument(
        "--profile",
        default=None,
        help="profile for executor sessions (default: the profile this "
        "command runs under; pinned into the mission)",
    )
    start_p.add_argument(
        "--stall-minutes",
        dest="stall_minutes",
        type=float,
        default=None,
        help="kill a cycle when status.md is silent this long (default 20)",
    )
    start_p.add_argument(
        "--max-turns",
        dest="max_turns",
        type=int,
        default=None,
        help="tool-call cap per executor cycle (default 40; frozen at first "
        "cycle — later edits apply to new missions only)",
    )
    start_p.add_argument(
        "--run-budget",
        dest="run_budget_seconds",
        type=int,
        default=None,
        help="executor cycle budget in seconds (default 3600; frozen at first cycle)",
    )
    start_p.add_argument(
        "--eval-budget",
        dest="eval_run_budget_seconds",
        type=int,
        default=None,
        help="evaluator run budget in seconds (default 1200)",
    )
    start_p.add_argument(
        "--evaluator-profile",
        default=None,
        help="profile for evaluator sessions (default mission-evaluator; "
        "create with `hermes profile create <name> --clone`)",
    )
    start_p.add_argument(
        "--poll-interval",
        type=float,
        default=5.0,
        help="supervisor poll interval in seconds (default 5)",
    )
    start_p.add_argument(
        "--yolo",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="bypass dangerous-command approval for executor cycles "
        "(default off; cycles always run with --checkpoints; --no-yolo "
        "turns a previously enabled mission back to approval mode)",
    )
    start_p.set_defaults(func=cmd_start)

    stop_p = verbs.add_parser("stop", help="Stop the supervisor (spine-aware)")
    _add_mission_dir(stop_p)
    stop_p.set_defaults(func=cmd_stop)

    status_p = verbs.add_parser(
        "status", help="Mission summary: spine, cycle, flags, recent log"
    )
    _add_mission_dir(status_p)
    status_p.set_defaults(func=cmd_status)

    sleep_p = verbs.add_parser(
        "sleep", help="Set the SLEEP flag; clean drain at the cycle boundary"
    )
    _add_mission_dir(sleep_p)
    sleep_p.set_defaults(func=cmd_sleep)

    wake_p = verbs.add_parser("wake", help="Clear SLEEP and restart the supervisor")
    _add_mission_dir(wake_p)
    wake_p.set_defaults(func=cmd_wake)

    pause_p = verbs.add_parser("pause", help="Hold: no new cycles until `resume`")
    _add_mission_dir(pause_p)
    pause_p.set_defaults(func=cmd_pause)

    resume_p = verbs.add_parser(
        "resume", help="Lift a pause; INBOX is processed next loop"
    )
    _add_mission_dir(resume_p)
    resume_p.set_defaults(func=cmd_resume)

    inbox_p = verbs.add_parser(
        "inbox", help="Append a steering note for the next cycle"
    )
    _add_mission_dir(inbox_p)
    inbox_p.add_argument("text", nargs="+", help="note text")
    inbox_p.set_defaults(func=cmd_inbox)

    supervise_p = verbs.add_parser(
        "supervise", help="Run the supervisor in the foreground (spines wrap this)"
    )
    _add_mission_dir(supervise_p)
    supervise_p.add_argument("--poll-interval", type=float, default=5.0)
    supervise_p.set_defaults(func=cmd_supervise)

    list_p = verbs.add_parser("list", help="List missions under the plans root")
    list_p.add_argument(
        "--root", default=None, help=f"plans root (default: {default_plans_root()})"
    )
    list_p.set_defaults(func=cmd_list)


def _add_mission_dir(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "mission_dir", help="mission directory (see `hermes mission list`)"
    )
