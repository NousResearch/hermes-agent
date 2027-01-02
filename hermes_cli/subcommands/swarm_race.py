"""``hermes swarm race``: fresh agents try to make one number better; Hermes scores them and keeps the best."""

from __future__ import annotations

import argparse
import os
import signal
import sys

_DIRECTIONS = {
    "higher": "The score command prints a number on its last line; higher is better",
    "lower": "The same, but lower is better",
    "pass": "The score command passes (exit code 0) or fails; the race ends at the first verified pass",
}


def _count(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def add_race_parser(subparsers) -> None:
    """Attach ``race`` to the ``hermes swarm`` group."""
    parser = subparsers.add_parser(
        "race", help="Fresh agents try to beat one score; Hermes runs the score and keeps the best result",
        description="Agents work on one measurable goal, each in its own git worktree. Hermes runs the score command "
                    "itself on a clean copy of every attempt. Each round starts a fresh agent from the best verified "
                    "result. The best is left on a branch; nothing is merged.")
    parser.add_argument("goal", nargs="?", help="What to improve, in plain words")
    parser.add_argument("--score", metavar="COMMAND", help="Command that measures an attempt")
    direction = parser.add_mutually_exclusive_group()
    for name, text in _DIRECTIONS.items():
        direction.add_argument(f"--{name}", dest="direction", action="store_const", const=name, help=text)
    parser.add_argument("--lanes", type=_count, default=1, metavar="N", help="Agents at the same time (default: 1)")
    parser.add_argument("--rounds", type=_count, default=5, metavar="N", help="Attempts per lane (default: 5)")
    parser.add_argument("--patience", type=_count, default=3, metavar="N",
                        help="Stop after this many rounds without a better result (default: 3)")
    parser.add_argument("--target", type=float, metavar="NUMBER", help="Stop when a verified score reaches this")
    parser.add_argument("--protect", action="append", default=[], metavar="PATH",
                        help="File or folder no attempt may change (repeatable). Files named in the score command are "
                             "protected already")
    parser.add_argument("--editable", action="append", default=[], metavar="PATH",
                        help="File named in the score command that attempts may change (repeatable)")
    parser.add_argument("--score-timeout", type=_count, default=1800, metavar="SECONDS",
                        help="Longest time one score may take (default: 1800)")
    parser.add_argument("--board", nargs="?", const="", metavar="RACE",
                        help="Print the scoreboard of a race, running or finished (default: the newest), and exit")
    parser.set_defaults(func=cmd_race, race_parser=parser)


def cmd_race(args) -> int:
    if args.board is not None:
        return _print_board(args.board)
    if not (args.goal and args.score and args.direction):
        args.race_parser.error("a goal, --score and one of --higher, --lower, --pass are required")
    if args.direction == "pass" and args.target is not None:
        args.race_parser.error("--target needs a number to compare: use it with --higher or --lower")
    return _run(args)


def _print_board(race_id: str) -> int:
    from agent.swarm.race_board import Board

    try:
        print(Board.load(race_id).render())
    except FileNotFoundError:
        print(f"No race {race_id} found." if race_id else "No race has been run yet.", file=sys.stderr)
        return 1
    return 0


def _run(args) -> int:
    from agent.swarm.host import process_env
    from agent.swarm.race import Race, RaceSpec
    from agent.swarm.race_tree import RaceError
    from agent.swarm.runtime import close_hosts, max_agents, run_agent, stop_agents

    env = process_env(os.environ)
    os.environ.clear()
    os.environ.update(env)
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # a plain kill ends the race like Ctrl-C
    try:
        spec = RaceSpec(goal=args.goal, command=args.score, direction=args.direction, lanes=args.lanes,
                        rounds=args.rounds, patience=args.patience, target=args.target, protect=args.protect,
                        editable=args.editable, score_timeout=args.score_timeout)
        race = Race(spec, os.getcwd(), run_agent=run_agent, stop_agents=stop_agents, report=_say)
        _introduce(race, max_agents())
        board = race.run()
    except RaceError as exc:
        print(f"Cannot race: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Stopped before the first attempt.", file=sys.stderr)
        return 130
    finally:
        close_hosts()
    print(f"\n{board.render()}")
    if board.best:
        print(f"\nNothing was merged. Look: git diff {board.start_commit[:10]} {board.best_branch}\n"
              f"Take it: git merge {board.best_branch}")
    return 0 if board.best or race.judge.reaches_target(board.start_readings) else 1


def _introduce(race, at_once: int) -> None:
    board = race.board
    _say(f"Race {board.id}: {board.lanes} lane(s), up to {board.rounds} rounds each. "
         f"Scoreboard: hermes swarm race --board {board.id}")
    _say("Attempts may not change: " + (", ".join(board.protected) or
                                        "nothing. Name the files that do the scoring with --protect"))
    if race.repo.dirty:
        _say("Your uncommitted changes are not part of the race: it starts from your last commit.")
    if board.lanes > at_once:
        _say(f"Only {at_once} agents run at once (delegation.max_concurrent_children); the other lanes wait their turn.")


def _say(line: str) -> None:
    print(line, flush=True)
