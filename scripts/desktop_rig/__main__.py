"""Command line for ``just desktop-rig``; each subcommand prints one JSON document."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from scripts.desktop_rig import rig


def _up(args) -> dict:
    legs = [rig.Named.parse(text) for text in args.leg]
    machines = [rig.Named.parse(text) for text in args.machine]
    return rig.summary(rig.up(legs, machines, args.machine_python))


def _shoot(args) -> dict:
    from scripts.desktop_rig.shoot import shoot

    result = shoot(rig.Run.load(args.run), Path(args.scenario).resolve(), args.only, args.expect)
    if result["failed"]:
        print(json.dumps(result, indent=1))
        raise SystemExit(f"{len(result['failed'])} expectation(s) failed (listed above)")
    return result


def _down(args) -> dict:
    result = rig.down(rig.Run.load(args.run))
    if result["leftover_pids"] or result["busy_ports"]:
        print(json.dumps(result, indent=1))
        raise SystemExit("down left processes or ports behind (listed above)")
    return result


def _publish(args) -> dict:
    from scripts.desktop_rig.publish import publish

    return publish(rig.Run.load(args.run), args.gist, args.legs.split(","), args.pr)


def _restart(args) -> dict:
    return rig.restart(rig.Run.load(args.run), args.only)


def _status(args) -> dict:
    return {"runs": [rig.summary(run) for run in rig.all_runs()
                     if args.all or any(rig.procs.is_alive(r) for r in run.records())]}


def _gc(args) -> dict:
    return rig.gc(args.days)


COMMANDS = {"up": _up, "shoot": _shoot, "restart": _restart, "down": _down, "publish": _publish, "status": _status,
            "gc": _gc}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="just desktop-rig", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    up = sub.add_parser("up", help="build (warm-cached) and start app legs, fake machines and the fake model")
    up.add_argument("--leg", action="append", required=True, metavar="NAME=REF|PATH",
                    help="an app leg: git ref (origin/main, <sha>, <sha>^, v1.0.2, pr:<N>) or a checkout path")
    up.add_argument("--machine", action="append", default=[], metavar="LABEL=REF|PATH|HEAD",
                    help="a fake remote machine saved in every leg; HEAD = the last leg's tree")
    up.add_argument("--machine-python", help="interpreter for machine backends (default: this tree's env venv)")
    shoot = sub.add_parser("shoot", help="run a scenario file against each leg")
    shoot.add_argument("scenario")
    shoot.add_argument("--only", action="append", default=[], metavar="LEG")
    shoot.add_argument("--expect", action="append", default=[], metavar="LEG.KEY=VALUE",
                       help="fail unless the scenario recorded VALUE under KEY on LEG")
    publish = sub.add_parser("publish", help="upload shots to a gist and print (or apply) a leg table")
    publish.add_argument("--gist", help="existing gist id to add to (default: create a public one)")
    publish.add_argument("--legs", default="main,head", help="table columns, in order")
    publish.add_argument("--pr", help="also put the table into this PR's body")
    restart = sub.add_parser("restart", help="quit and relaunch each leg's Electron on the same userData and home")
    restart.add_argument("--only", action="append", default=[], metavar="LEG")
    sub.add_parser("down", help="stop exactly what this run started")
    status = sub.add_parser("status", help="list live runs")
    status.add_argument("--all", action="store_true", help="include stopped runs")
    gc = sub.add_parser("gc", help="drop cached trees and run dirs unused for --days")
    gc.add_argument("--days", type=float, default=7)
    for name in ("shoot", "restart", "publish", "down"):
        sub.choices[name].add_argument("--run", help="run id (default: the newest)")
    return p


def main(argv: list[str]) -> None:
    args = parser().parse_args(argv)
    print(json.dumps(COMMANDS[args.command](args), indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
