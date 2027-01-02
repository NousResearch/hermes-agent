"""``hermes swarm run``: start a script as a new run."""

from __future__ import annotations

import os
from pathlib import Path

from agent.i18n import t
from hermes_cli.swarm_verbs._shared import announce, fail, launch, refusal, started


def register(subparsers) -> None:
    parser = subparsers.add_parser("run", help="Start a script in the background")
    parser.add_argument("--wait", action="store_true", help="Stay until the run ends, then print its short report")
    parser.add_argument("file", help="Python file that uses agent(), parallel() and map_items() from agent.swarm")
    parser.add_argument("args", nargs="*", help="Arguments for the script (its sys.argv); put `--` before ones that start with a dash")
    parser.set_defaults(func=run)


def run(args) -> int:
    from agent.swarm.runs import create
    if why := refusal():
        return fail(why)
    script = Path(args.file).expanduser().resolve()
    if not script.is_file():
        return fail(t("swarm.no_script", path=script))
    try:
        compile(script.read_bytes(), str(script), "exec")
    except (SyntaxError, ValueError) as exc:
        return fail(f"{script}: {exc}")
    new = create(script, args.args, os.getcwd())
    if args.wait:
        announce(new)
    if not launch(new):
        return fail(t("swarm.start_failed", log=new.folder / "worker.log"))
    return started(new, wait=args.wait)
