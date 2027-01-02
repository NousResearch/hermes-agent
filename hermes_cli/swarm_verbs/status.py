"""``hermes swarm status``: how one run stands, or the newest runs."""

from __future__ import annotations

import json

from agent.i18n import t
from hermes_cli.swarm_verbs._shared import with_run

_RUNNING_SHOWN = 10


def register(subparsers) -> None:
    parser = subparsers.add_parser("status", help="Show a run, or list the newest ones")
    parser.add_argument("id", nargs="?")
    parser.add_argument("--json", action="store_true", help="Machine-readable output")
    parser.set_defaults(func=lambda args: _one(args) if args.id else _list(args))


def _facts(run) -> dict:
    from agent.swarm.journal import Journal
    journal = Journal(run.folder / "journal.jsonl")
    state = run.state()
    live = state["state"] == "running"
    counts = journal.counts()
    if not live:  # cut off by a stop or a crash: they start again on resume
        counts["waiting"] += counts["running"]
        counts["running"] = 0
    return {"id": run.id, "state": state["state"], "reason": state.get("reason", ""), **counts,
            "running_steps": [r["label"] for r in journal.steps(lambda r: r["e"] == "start")] if live else [],
            "results": str(run.results), "script": run.request["script"]}


def _line(facts: dict) -> str:
    return f"{facts['id']}  {t('swarm.state.' + facts['state'])}  " + t("swarm.progress", **facts)


@with_run
def _one(args, run) -> int:
    facts = _facts(run)
    if args.json:
        print(json.dumps(facts, ensure_ascii=False))
        return 0
    print(_line(facts))
    if facts["reason"]:
        print(f"  {facts['reason']}")
    for label in facts["running_steps"][:_RUNNING_SHOWN]:
        print(f"  ▸ {label}")
    print(t("swarm.results_in", folder=facts["results"]))
    return 0


def _list(args) -> int:
    from agent.swarm.runs import command, newest
    rows = [_facts(run) for run in newest()]
    if args.json:
        print(json.dumps(rows, ensure_ascii=False))
    elif not rows:
        print(t("swarm.none", swarm=command()))
    for facts in rows if not args.json else ():
        print(_line(facts))
    return 0
