"""``hermes mission`` — persistent missions: executor/evaluator pair until put to sleep.

A mission is a directory under ``~/plans`` (``YYYY-MM/YYYY-MM-DD_HHMM_<slug>``)
with a file protocol (goal/plan/status/log/directives/INBOX/run). The
supervisor drives executor cycles and evaluator runs and reacts only to
process exits, file changes and stalls — no scheduler.

Quick start::

    hermes mission init my-goal "Ship the thing"
    $EDITOR ~/plans/<month>/<...>_my-goal/goal.md     # fill the charter
    hermes mission start <mission_dir>                # systemd spine
    hermes mission inbox <mission_dir> "steering note"
    hermes mission status <mission_dir>
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

from hermes_cli.mission import spines
from hermes_cli.mission.store import MissionStore, default_plans_root
from hermes_cli.mission.supervisor import Supervisor

SPINES = ("systemd", "daemon", "tmux")


def _store(args: argparse.Namespace) -> MissionStore:
    root = Path(args.mission_dir).expanduser()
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
    """
    overrides = {}
    for flag, key in (
        ("--stall-minutes", "stall_minutes"),
        ("--max-turns", "max_turns"),
        ("--run-budget", "run_budget_seconds"),
        ("--eval-budget", "eval_run_budget_seconds"),
    ):
        value = getattr(args, key, None)
        if value is not None:
            overrides[key] = value
    if getattr(args, "evaluator_profile", None):
        overrides["evaluator_profile"] = args.evaluator_profile
    if getattr(args, "yolo", False):
        overrides["yolo"] = True
    if not overrides:
        return
    store.set_tunables(overrides)


def _spine_of(args_or_state) -> str:
    spine = getattr(args_or_state, "spine", None)
    if spine is None and isinstance(args_or_state, dict):
        spine = args_or_state.get("spine")
    return spine or "systemd"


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
    _apply_overrides(store, args)
    state = store.load_state()
    state["spine"] = args.spine
    store.save_state(state)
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
    spine = _spine_of(store.load_state())
    if spine == "systemd":
        spines.stop_systemd(store)
    elif spine == "daemon":
        spines.stop_daemon(store)
    else:
        spines.stop_tmux(store)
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
    unit = store.user_units_dir() / spines.unit_name(store)
    if unit.exists():
        spines.start_systemd(store, ["--poll-interval", "5"])
        print(f"awake: {spines.unit_name(store)} restarted")
    else:
        state = store.load_state()
        spine = state.get("spine") or "systemd"
        print(
            f"sleep flag removed — start the supervisor: "
            f"`hermes mission start {store.root} --spine {spine}`"
        )
    return 0


def cmd_pause(args: argparse.Namespace) -> int:
    store = _store(args)
    store.set_flag("PAUSE")
    print(
        "paused — no new cycles; answer in INBOX.md, then `hermes mission resume <dir>`"
    )
    return 0


def cmd_resume(args: argparse.Namespace) -> int:
    store = _store(args)
    store.clear_flag("PAUSE")
    print("resumed — the supervisor processes INBOX on its next loop")
    return 0


def cmd_inbox(args: argparse.Namespace) -> int:
    store = _store(args)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    with store.inbox.open("a", encoding="utf-8") as fh:
        fh.write(f"- [{stamp}] human: {' '.join(args.text)}\n")
    print(f"queued (read at the next cycle boundary): {store.inbox}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    store = _store(args)
    state = store.load_state()
    spine = _spine_of(state)
    if spine == "systemd":
        liveness = spines.systemd_status(store)
    elif spine == "daemon":
        liveness = "running" if (store.run / "pid").exists() else "not running"
    else:
        probe = subprocess.run(
            ["tmux", "has-session", "-t", spines.tmux_session_name(store)],
            capture_output=True,
            timeout=30,
            check=False,
        )
        liveness = "running" if probe.returncode == 0 else "not running"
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
        "--stall-minutes",
        type=float,
        default=None,
        help="kill a cycle when status.md is silent this long (default 20)",
    )
    start_p.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="tool-call cap per executor cycle (default 40)",
    )
    start_p.add_argument(
        "--run-budget",
        type=int,
        default=None,
        help="executor cycle budget in seconds (default 3600)",
    )
    start_p.add_argument(
        "--eval-budget",
        type=int,
        default=None,
        help="evaluator run budget in seconds (default 1200)",
    )
    start_p.add_argument(
        "--evaluator-profile",
        default=None,
        help="profile for evaluator sessions (default pmm-evaluator; "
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
        action="store_true",
        help="bypass dangerous-command approval for executor cycles "
        "(default off; cycles always run with --checkpoints)",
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
