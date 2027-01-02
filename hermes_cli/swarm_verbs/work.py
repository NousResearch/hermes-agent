"""``hermes swarm _work``: the run's own background process (started by ``run`` and ``resume``)."""

from __future__ import annotations

from hermes_cli.swarm_verbs._shared import fail, refusal, with_run


def register(subparsers) -> None:
    parser = subparsers.add_parser("_work")
    parser.add_argument("id")
    parser.add_argument("--skip-pilot", action="store_true")
    parser.set_defaults(func=work)


@with_run
def work(args, run) -> int:
    from agent.swarm.worker import work as execute
    if why := refusal():
        return fail(why)
    return execute(run, skip_pilot=args.skip_pilot)
