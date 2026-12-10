"""Run the awareness-triage cases through Hermes's real triage (``awareness.triage.triage_batch``) on
the auxiliary model the profile configures (``auxiliary.awareness``, else the main auxiliary
route), in production-sized batches, and print the scores.

  HERMES_HOME=<scratch home> NOUS_API_KEY=... python3 -m evals.awareness_triage.run \\
      --cases evals/awareness_triage/cases/core.json --out <dir>/run1.json

Each item becomes the queue row a watcher would have written (app, kind, summary) and goes to the
model exactly as the pipeline sends it: untrusted JSON, no tools, one call per batch. The cost is the
usage the calls recorded against a scratch awareness session in that home's state.db. The file's
``profile`` (people who matter, today's calendar) is seeded into the home first, so triage gets the
same "about you" block a real profile's accounts would give it.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from evals.awareness_triage.score import load_cases, render, score


def _row(case: dict[str, Any]) -> Any:
    from awareness.queue import ChangeSource, ChangeState, QueuedChange

    return QueuedChange(account=case["app"], app=case["app"], item_id=case["id"], kind=case["kind"],
                        summary={k: str(v) for k, v in case["summary"].items()},
                        received_at=case.get("received_at") or case["now"],
                        source=ChangeSource.pull, state=ChangeState.drained)


def _batches(cases: list[dict[str, Any]], batch: int) -> list[tuple[datetime, list[Any]]]:
    """Production-sized batches of cases that share a pinned ``now`` (each batch has one clock)."""
    by_now: dict[str, list[Any]] = {}
    for case in cases:
        by_now.setdefault(case["now"], []).append(_row(case))
    from hermes_time import get_timezone

    zone = get_timezone()  # the profile's zone (set the home's ``timezone`` to the file's)
    return [(datetime.fromisoformat(now).astimezone(zone), rows[start:start + batch])
            for now, rows in by_now.items() for start in range(0, len(rows), batch)]


def _model() -> str:
    """The pinned ``auxiliary.awareness`` model, else ``auto`` (the profile's auxiliary route)."""
    from hermes_cli.config import load_config_readonly

    aux = (load_config_readonly() or {}).get("auxiliary")
    task = aux.get("awareness") if isinstance(aux, dict) else None
    return str(task.get("model") or "auto") if isinstance(task, dict) else "auto"


def seed_profile(profile: dict[str, Any], now: datetime) -> None:
    """Give the scratch home what the user's accounts would have taught Hermes (the case file's
    ``profile``): the people who matter and today's and tomorrow's calendar, as triage reads them."""
    from awareness import queue
    from awareness.people import Signals, replace_signals

    found = {}
    for person in profile.get("people") or []:
        raw = dict(person.get("signals") or {})
        days = raw.pop("last_sent_days_ago", None)
        if days is not None:
            raw["last_sent"] = now.timestamp() - float(days) * 86400
        found[person["id"]] = (person.get("name") or "", Signals(**raw))
    replace_signals(found, now)
    queue.write_state(queue.STATE_AGENDA, json.dumps(profile.get("agenda") or []))
    if profile.get("asked"):
        # What the user asked Hermes to tell them about, as their memory holds it (awareness.watching_for).
        from tools import memory_tool
        from tools.memory_tool_store import ENTRY_DELIMITER

        folder = memory_tool.get_memory_dir()
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "USER.md").write_text(ENTRY_DELIMITER.join(profile["asked"]), encoding="utf-8")


def run(cases: list[dict[str, Any]], batch: int) -> dict[str, Any]:
    from awareness.pipeline import _measured
    from awareness.session import ensure_session, open_store
    from awareness.triage import triage_batch

    verdicts: dict[str, dict[str, str]] = {}
    store = open_store()
    calls = failed = 0
    try:
        session_id = ensure_session(store)
        with _measured(store, session_id) as cost:
            for now, chunk in _batches(cases, batch):
                result = triage_batch(chunk, now=now)
                calls += 1
                failed += 0 if result.ok else 1
                for index, row in enumerate(chunk):
                    verdict, reason = result.verdict(index)
                    verdicts[row.item_id] = {"verdict": verdict.value, "reason": reason}
    finally:
        store.close()
    return {"model": _model(), "calls": calls, "failed_calls": failed, "cost_usd": round(cost.usd, 6),
            "verdicts": verdicts}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=50, help="items per triage call (production: 50)")
    args = parser.parse_args(argv)
    cases = load_cases(args.cases)
    profile = json.loads(args.cases.read_text(encoding="utf-8")).get("profile")
    if profile:
        seed_profile(profile, datetime.fromisoformat(cases[0]["now"]))
    result = run(cases, max(1, args.batch))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(render(score(cases, result)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
