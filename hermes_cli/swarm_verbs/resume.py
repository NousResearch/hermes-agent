"""``hermes swarm resume``: go on with a run that crashed, was stopped, paused, or had failures."""

from __future__ import annotations

import os
from pathlib import Path

from agent.i18n import t
from hermes_cli.swarm_verbs._shared import announce, fail, launch, refusal, started, with_run


def register(subparsers) -> None:
    parser = subparsers.add_parser(
        "resume", help="Go on with a run: finished steps are not run again",
        description="Run the script again from the top. Finished steps answer from the record; unfinished and failed "
            "ones run. If you edited the script or its input, everything after the first changed step runs again.")
    parser.add_argument("id")
    parser.add_argument("--wait", action="store_true", help="Stay until the run ends, then print its short report")
    parser.add_argument("--skip-pilot", action="store_true", help="Do not pause when a pilot fails again")
    parser.set_defaults(func=resume)


@with_run
def resume(args, run) -> int:
    from pm.filesystem import lock_path
    if why := refusal():
        return fail(why)
    # Two resumes at once would both find the run idle, and the slower one would report the other's as crashed.
    lock = lock_path(run.folder / "resume.lock", timeout=0)
    if lock is None:
        return fail(t("swarm.already_running", id=run.id))
    try:
        if refused := _start(args, run):
            return refused
    finally:
        os.close(lock)
    return started(run, wait=args.wait)


def _start(args, run) -> int:
    """Start the run's process again: 0, or the exit code of a refusal."""
    from agent.swarm.runs import LIVE
    if run.state()["state"] in LIVE:
        return fail(t("swarm.already_running", id=run.id))
    if not Path(run.request["script"]).is_file():
        return fail(t("swarm.no_script", path=run.request["script"]))
    if not Path(run.request["cwd"]).is_dir():
        return fail(t("swarm.no_folder", path=run.request["cwd"]))
    run.stop_file.unlink(missing_ok=True)  # of the stop that ended the last attempt
    if args.wait:
        announce(run)
    if not launch(run, skip_pilot=args.skip_pilot):
        return fail(t("swarm.start_failed", log=run.folder / "worker.log"))
    return 0
