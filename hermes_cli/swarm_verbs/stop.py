"""``hermes swarm stop``: end a run and every agent in it."""

from __future__ import annotations

import time

from agent.i18n import t
from hermes_cli.swarm_verbs._shared import fail, with_run

_GRACE_S = 20.0


def register(subparsers) -> None:
    parser = subparsers.add_parser("stop", help="Stop a run and every agent in it; finished steps are kept")
    parser.add_argument("id")
    parser.set_defaults(func=stop)


@with_run
def stop(args, run) -> int:
    from agent.swarm.runs import LIVE, command
    if run.state()["state"] not in LIVE:
        return fail(t("swarm.not_running", id=run.id))
    run.stop_file.touch()
    deadline = time.monotonic() + _GRACE_S
    while (state := run.state())["state"] in LIVE and time.monotonic() < deadline:
        time.sleep(0.2)
    if state["state"] == "starting":  # its process is not up yet; it finds the stop file first thing
        return fail(t("swarm.stop_pending", id=run.id, command=command("status", run.id)))
    if state["state"] in LIVE:  # it holds the run's lock, so the recorded pid is this run's and not a reused one
        from agent.deadline import kill_process_tree
        kill_process_tree(state["pid"])
        run.set_state("stopped", **{k: v for k, v in state.items() if k not in ("state", "at")})
    print(t("swarm.stopped", id=run.id, command=command("resume", run.id)))
    return 0
