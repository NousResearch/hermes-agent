"""What several ``hermes swarm`` verbs share: finding a run, starting its process, waiting for it."""

from __future__ import annotations

import functools
import os
import subprocess
import sys
import time
from typing import Any, Callable, Optional

from agent.i18n import t


def with_run(verb: Callable[[Any, Any], int]) -> Callable[[Any], int]:
    """A handler that gets the run named by ``args.id``, or says there is none."""
    @functools.wraps(verb)
    def handler(args: Any) -> int:
        from agent.swarm.runs import RunNotFound, command, find
        try:
            return verb(args, find(args.id))
        except RunNotFound:
            return fail(t("swarm.not_found", id=args.id, swarm=command()))
    return handler


def fail(message: str) -> int:
    print(message, file=sys.stderr)
    return 1


def refusal() -> Optional[str]:
    """Why this process may not start a swarm, or None."""
    from agent.delegation_context import is_delegated_child_process_context
    from agent.estop import is_engaged
    from hermes_constants import profile_cli_selector
    if is_delegated_child_process_context():  # else a swarm's agents could start swarms past max_spawn_depth
        return t("swarm.refused_subagent")
    return t("swarm.refused_paused", resume=f"hermes {profile_cli_selector()}resume") if is_engaged() else None


def launch(run: Any, *, skip_pilot: bool = False) -> bool:
    """Start the run's own process, which outlives this one; True once it took the run."""
    from agent.swarm.host import PLATFORM_ENV, process_env, with_saved_limits
    from hermes_cli._launchers import runtime_command
    from hermes_cli._subprocess_compat import popen_detached
    from agent.swarm.runs import START_TIMEOUT_S
    from hermes_constants import get_hermes_home, profile_layout_name
    from pm.paths import install_root
    run.set_state("starting", **{k: v for k, v in run.state().items() if k == "script_sha"})
    # Without the flag a run of the default profile would open in the profile of `hermes profile use`.
    argv = runtime_command(install_root(), [
        "--profile", profile_layout_name(get_hermes_home()) or "default", "swarm", "_work", run.id,
        *(["--skip-pilot"] if skip_pilot else [])])
    # A resume keeps the tools and the approval limits of the place that started the run, wherever it is resumed from.
    request = run.request
    env = process_env({**with_saved_limits(os.environ, request["approval_limits"]), PLATFORM_ENV: request["platform"]})
    with open(run.folder / "worker.log", "ab") as log:
        # detached-spawn: ok -- a run must survive the chat or shell that started it; `hermes swarm stop` ends it
        process = popen_detached(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=log, cwd=request["cwd"],
                                 env=env, close_fds=True)
    deadline = time.monotonic() + START_TIMEOUT_S
    while time.monotonic() < deadline:
        if run.state()["state"] != "starting":
            return True
        if process.poll() is not None:
            break
        time.sleep(0.1)
    if run.state()["state"] != "starting":
        return True
    run.set_state("crashed")
    return False


def announce(run: Any) -> None:
    """Before a ``--wait``: the id and how to go on, out at once, in case nothing after this line is ever read."""
    from agent.swarm.runs import command
    print(t("swarm.started", id=run.id, folder=run.folder))
    print(t("swarm.if_cut_off", command=command("resume", run.id)), flush=True)


def started(run: Any, *, wait: bool) -> int:
    """After :func:`launch`: wait for the end, or say where to look."""
    if wait:
        return wait_for(run)
    from agent.swarm.runs import command
    print(t("swarm.started", id=run.id, folder=run.folder))
    print(t("swarm.follow_hint", id=run.id, swarm=command()))
    return 0


def wait_for(run: Any) -> int:
    """Block until the run ends, then print its short report. 0 only when it is done."""
    from agent.swarm.runs import LIVE, command
    try:
        while (state := run.state())["state"] in LIVE:
            time.sleep(0.5)
    except KeyboardInterrupt:  # ends the waiting, not the run
        print(t("swarm.follow_hint", id=run.id, swarm=command()))
        return 130
    report = run.folder / "summary.md"
    if state["state"] == "crashed":
        print(t("swarm.crashed", id=run.id, swarm=command()))
    elif report.is_file():
        print(report.read_text(encoding="utf-8-sig"), end="")
    else:  # it did not end in time and was killed
        print(t("swarm.stopped", id=run.id, command=command("resume", run.id)))
    return 0 if state["state"] == "done" else 1
