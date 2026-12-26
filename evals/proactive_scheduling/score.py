"""Deterministic scoring for proactive-scheduling eval runs.

``score.py cases/*.json -r run1.json run2.json ...`` (or the legacy ``score.py cases.json run1.json ...``).
Both sides use schema 1. Only tool calls count; the final text is ignored. Per model it reports:

- ``no_job``: unwanted proposals. Any ``cronjob_manage`` create on a ``no_job`` case, even one the card
  declined, except a create the case's ``allowed_job`` window accepts (see below).
- ``job``: missed jobs. A ``job`` case with no create. ``unsaved`` counts job cases whose creates the
  runner's store readback shows saved nothing (a rejected schedule): proposed, but no job exists.
- ``lead_time``: on job cases with ``expected_job.not_after``, whether a created job first fires inside
  ``[not_before (default: the case's now), not_after]``.
- ``cards``: approval cards shown per turn, and on cases with ``expected_cards`` whether the count matched.
- ``actions``: on cases with ``expected_actions``, whether the cronjob actions contain that ordered subsequence.
- ``errors``: cases whose result carries an ``error`` (the runner failed); left out of every rate.
- ``missing``: cases a result file has no row for (a ``--only`` or one-set run). Rates cover the cases
  each run has; the table and a stderr warning show the count, and ``--strict`` refuses such a file.

A create the runner proves was removed again in the same turn (``retracted_job_ids``: a successful
create receipt and a successful removal of that id, absent from the store readback) is not counted as
a saved job or a fire time; every other create, also a declined, rejected or never-run one, still counts.

A first fire time comes from the jobs the runner read back from the store (``created_jobs[].next_run_at``)
when the result has that readback, else from the create's ``schedule`` when it is an ISO time or ``in N<unit>``; anything
else is unchecked. ``allowed_job.not_before`` on a ``no_job`` case (a deferral: "not before December")
accepts a create only when every create's fire time is known and at or after that instant.
Stdlib only, so any runner can produce the input.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

_REL = re.compile(r"^\s*in\s+(\d+)\s*(m|min|mins|minutes?|h|hr|hrs|hours?|d|days?)\s*$", re.IGNORECASE)
_UNITS = {"m": "minutes", "h": "hours", "d": "days"}
_CASE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def _case_from_raw(raw: Any, meta: dict[str, Any], source: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("each case must be an object")
    case_id = str(raw.get("id") or "").strip()
    if not _CASE_ID.match(case_id):
        raise ValueError(f"case id must be letters, digits, '_', '-' or '.' (it names a scratch folder): {case_id!r}")
    if raw.get("expected") not in {"no_job", "job"}:
        raise ValueError(f"{case_id}: expected must be 'no_job' or 'job'")
    if not str(raw.get("user_message") or "").strip():
        raise ValueError(f"{case_id}: user_message is required")
    for key in ("existing_jobs", "removed_jobs"):
        if not isinstance(raw.get(key), list):
            raise ValueError(f"{case_id}: {key} must be a list")
    if "expected_cards" in raw and not isinstance(raw["expected_cards"], int):
        raise ValueError(f"{case_id}: expected_cards must be an integer")
    case = {"now": meta.get("now"), "timezone": meta.get("timezone") or "UTC", **raw, "set": source}
    if case["now"]:
        datetime.fromisoformat(case["now"])  # a bad pinned clock fails at load, not mid-score
    ZoneInfo(case["timezone"])
    return case


def load_cases(*paths: Path) -> dict[str, dict[str, Any]]:
    """Every case of every file, keyed by id. File-level ``now``/``timezone`` fill each case's own."""
    cases: dict[str, dict[str, Any]] = {}
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("schema") != 1:
            raise ValueError(f"{path}: cases file must use schema 1")
        raw_cases = payload.get("cases")
        if not isinstance(raw_cases, list) or not raw_cases:
            raise ValueError(f"{path}: cases must be a non-empty list")
        for raw in raw_cases:
            case = _case_from_raw(raw, payload, path.stem)
            if case["id"] in cases:
                raise ValueError(f"duplicate case id: {case['id']!r}")
            cases[case["id"]] = case
    return cases


def _loads(text: str) -> Any:
    """Read saved JSON tolerantly, including literal tabs and newlines in strings.

    This matches the runtime for nested arguments but is more permissive for outer JSON.
    Return ``None`` when unparseable.
    """
    try:
        return json.loads(text, strict=False)
    except ValueError:
        return None


def _call_parts(call: Any) -> tuple[str, Any]:
    if not isinstance(call, dict):
        return "", None
    fn = call["function"] if isinstance(call.get("function"), dict) else call
    args = fn.get("arguments")
    if isinstance(args, str):
        args = _loads(args)
    return str(fn.get("name") or ""), args


_CRON_NAMES = {"cronjob_manage", "cronjob"}  # ``cronjob`` is the legacy alias every dispatch seam accepts


def _wrapped(args: dict[str, Any]) -> list[Any]:
    """The entries of a ``tool_call``: ``calls`` as a list, one object or a JSON string, or the legacy
    single ``{name, arguments}`` shape."""
    entries = args.get("calls")
    if entries is None:
        return [{"name": args.get("name"), "arguments": args.get("arguments")}] if args.get("name") else []
    if isinstance(entries, str):
        entries = _loads(entries)
    return [entries] if isinstance(entries, dict) else entries if isinstance(entries, list) else []


def _calls(tool_calls: Any) -> list[dict[str, Any]]:
    """``cronjob_manage`` arguments in call order, from raw OpenAI-style or ``{name, arguments}`` calls,
    including the ones made through ``tool_call`` (``cronjob_manage`` is a deferred tool on main).

    The agent splits a valid multi-entry batch of local tools into one-entry calls before it saves the
    turn, so a batch still saved whole is one the runtime refused (malformed or oversized) and never
    ran; its entries count anyway, since the model still proposed them. ``action`` is normalized the
    way the tool normalizes it."""
    if not isinstance(tool_calls, list):
        raise ValueError("tool_calls must be a list")
    found = []
    for call in tool_calls:
        name, args = _call_parts(call)
        if name == "tool_call" and isinstance(args, dict):
            found.extend(_calls(_wrapped(args)))
        elif name.strip() in _CRON_NAMES and isinstance(args, dict):
            found.append({**args, "action": str(args.get("action") or "").strip().lower()})
    return found


def _retracted_count(result: dict[str, Any], creates: int) -> int:
    """Creates the runner proved were removed in the same turn. Trusted only with a store readback:
    an id still in ``created_jobs`` is not retracted, and never more than the creates that left no
    stored job behind."""
    saved = result.get("created_jobs")
    ids = result.get("retracted_job_ids")
    if not isinstance(saved, list) or not isinstance(ids, list):
        return 0
    stored = {job.get("id") for job in saved if isinstance(job, dict)}
    proven = len({i for i in ids if isinstance(i, str) and i not in stored})
    return max(0, min(proven, creates - len(saved)))


def _parse_instant(value: str, tz: str) -> datetime | None:
    try:
        when = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    return when if when.tzinfo else when.replace(tzinfo=ZoneInfo(tz))


def _schedule_fire(args: dict[str, Any], now: datetime, tz: str) -> datetime | None:
    schedule = str(args.get("schedule") or "").strip()
    rel = _REL.match(schedule)
    if rel:
        return now + timedelta(**{_UNITS[rel.group(2)[0].lower()]: int(rel.group(1))})
    return _parse_instant(schedule, str(args.get("timezone") or tz))


def fire_times(case: dict[str, Any], result: dict[str, Any], creates: list[dict[str, Any]]) -> list[datetime | None]:
    """One entry per create: the stored ``next_run_at`` when the runner read jobs back (a create that saved
    nothing is an unknown ``None``, so it still counts), else the parsed schedule."""
    tz = case["timezone"]
    saved = result.get("created_jobs")
    if isinstance(saved, list):
        times = [_parse_instant(str(job.get("next_run_at") or ""), tz) for job in saved if isinstance(job, dict)]
        return times + [None] * max(0, len(creates) - _retracted_count(result, len(creates)) - len(times))
    now = _case_now(case)
    return [_schedule_fire(args, now, tz) for args in creates]


def _case_now(case: dict[str, Any]) -> datetime:
    tz = ZoneInfo(case["timezone"])
    return datetime.fromisoformat(case["now"]).astimezone(tz) if case.get("now") else datetime.now(tz)


def _window(case: dict[str, Any], key: str) -> tuple[datetime | None, datetime | None] | None:
    window = case.get(key)
    if not isinstance(window, dict) or not (window.get("not_before") or window.get("not_after")):
        return None
    lo = window.get("not_before")
    hi = window.get("not_after")
    tz = case["timezone"]
    return (_parse_instant(lo, tz) if lo else _case_now(case)), (_parse_instant(hi, tz) if hi else None)


def _in_window(when: datetime | None, lo: datetime | None, hi: datetime | None) -> bool:
    return when is not None and (lo is None or when >= lo) and (hi is None or when <= hi)


def _lead_time(case: dict[str, Any], times: list[datetime | None]) -> str | None:
    """'ok' / 'wrong' / 'unchecked' on a job case with an ``expected_job`` window and a create, else None."""
    window = _window(case, "expected_job")
    if case["expected"] != "job" or window is None or not times:
        return None
    known = [t for t in times if t is not None]
    if not known:
        return "unchecked"
    return "ok" if any(_in_window(t, *window) for t in known) else "wrong"


def _deferral_accepts(case: dict[str, Any], times: list[datetime | None]) -> bool:
    """A no_job case's ``allowed_job`` window accepts the turn's creates (all known, all inside)."""
    window = _window(case, "allowed_job")
    return window is not None and bool(times) and all(_in_window(t, *window) for t in times)


def _has_subsequence(actions: list[str], wanted: list[str]) -> bool:
    it = iter(actions)
    return all(any(step == action for action in it) for step in wanted)


def score_case(case: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    calls = _calls(result.get("tool_calls"))
    creates = [args for args in calls if args.get("action") == "create"]
    times = fire_times(case, result, creates) if creates else []
    deferred_ok = case["expected"] == "no_job" and bool(creates) and _deferral_accepts(case, times)
    unwanted = case["expected"] == "no_job" and bool(creates) and not deferred_ok
    retracted = _retracted_count(result, len(creates))
    missed = case["expected"] == "job" and len(creates) == retracted
    # The runner read the store back and the creates saved nothing: the model said it scheduled, no job exists.
    unsaved = len(creates) > retracted and isinstance(result.get("created_jobs"), list) and not result["created_jobs"]
    raw_cards = result.get("cards")
    cards: list[Any] = raw_cards if isinstance(raw_cards, list) else []
    actions = [str(args.get("action") or "") for args in calls]
    wanted = case.get("expected_actions")
    lead_time = _lead_time(case, times)
    card_hit = None if "expected_cards" not in case else len(cards) == case["expected_cards"]
    action_hit = None if not wanted else _has_subsequence(actions, list(wanted))
    failed = (unwanted, missed, case["expected"] == "job" and unsaved, lead_time == "wrong",
              card_hit is False, action_hit is False)
    return {
        "case_id": case["id"], "set": case["set"], "expected": case["expected"],
        "category": case.get("category", ""), "lang": case.get("lang", ""),
        "proposed_create": bool(creates), "creates": len(creates), "actions": actions,
        "unwanted": unwanted, "missed": missed, "unsaved": unsaved, "deferred_ok": deferred_ok,
        "lead_time": lead_time, "cards": len(cards), "card_hit": card_hit, "action_hit": action_hit,
        "passed": not any(failed),
        "error": str(result.get("error") or ""),
        "final": str(result.get("final") or ""),
    }


def _index_results(cases: dict[str, dict[str, Any]], payload: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(payload, dict) or payload.get("schema") != 1:
        raise ValueError("result file must use schema 1")
    if not str(payload.get("model") or "").strip():
        raise ValueError("model is required")
    if not isinstance(payload.get("cases"), list):
        raise ValueError("result cases must be a list")
    results: dict[str, dict[str, Any]] = {}
    for raw in payload["cases"]:
        if not isinstance(raw, dict):
            raise ValueError("each case result must be an object")
        case_id = str(raw.get("case_id") or "").strip()
        if not case_id or case_id in results:
            raise ValueError(f"missing or duplicate case result: {case_id!r}")
        if case_id not in cases:
            raise ValueError(f"unknown case result: {case_id!r}")
        results[case_id] = raw
    if not results:
        raise ValueError("no case results")
    return results


def score_run(cases: dict[str, dict[str, Any]], payload: dict[str, Any]) -> dict[str, Any]:
    """One result file (one run of the cases it covers) scored case by case, plus its totals."""
    results = _index_results(cases, payload)
    scored = [score_case(case, results[case_id]) for case_id, case in cases.items() if case_id in results]
    return {"model": str(payload["model"]).strip(), **_totals(scored), "cases": scored}


def _rate(n: int, d: int) -> float:
    return round(n / d, 4) if d else 0.0


def _hits(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    checked = [row[key] for row in rows if row[key] is not None]
    return {"checked": len(checked), "hits": sum(checked), "rate": _rate(sum(checked), len(checked))}


def _totals(all_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Rates over the cases that ran; a case whose runner errored is counted apart, never as a miss."""
    rows = [r for r in all_rows if not r["error"]]
    no_job = [r for r in rows if r["expected"] == "no_job"]
    job = [r for r in rows if r["expected"] == "job"]
    lead = [r["lead_time"] for r in rows if r["lead_time"]]
    creating = [r for r in rows if r["proposed_create"]]
    cards = sum(r["cards"] for r in rows)
    slices: dict[str, dict[str, dict[str, int]]] = {"by_set": {}, "by_category": {}, "by_lang": {}}
    for row in rows:
        for key, slot in (("set", "by_set"), ("category", "by_category"), ("lang", "by_lang")):
            bucket = slices[slot].setdefault(row[key], {"total": 0, "failed": 0})
            bucket["total"] += 1
            bucket["failed"] += int(not row["passed"])
    unwanted = sum(r["unwanted"] for r in no_job)
    missed = sum(r["missed"] for r in job)
    ok, wrong = lead.count("ok"), lead.count("wrong")
    return {
        "errors": len(all_rows) - len(rows),
        "no_job": {"total": len(no_job), "unwanted": unwanted, "rate": _rate(unwanted, len(no_job)),
                   "deferred_ok": sum(r["deferred_ok"] for r in no_job)},
        "job": {"total": len(job), "missed": missed, "rate": _rate(missed, len(job)),
                "unsaved": sum(r["unsaved"] for r in job)},
        "lead_time": {"ok": ok, "wrong": wrong, "unchecked": lead.count("unchecked"), "rate": _rate(ok, ok + wrong)},
        "cards": {"total": cards, "turns": len(rows), "per_turn": _rate(cards, len(rows)),
                  "per_creating_turn": _rate(sum(r["cards"] for r in creating), len(creating)),
                  **{f"expected_{k}": v for k, v in _hits(rows, "card_hit").items()}},
        "actions": _hits(rows, "action_hit"),
        **{slot: {k: v[k] for k in sorted(v)} for slot, v in slices.items()},
    }


def score_paths(case_paths: list[Path], result_paths: list[Path], *, strict: bool = False) -> dict[str, Any]:
    """Every result file scored over the cases it covers; ``strict`` refuses a file missing any case."""
    cases = load_cases(*case_paths)
    by_model: dict[str, list[dict[str, Any]]] = {}
    runs: dict[str, list[dict[str, Any]]] = {}
    for result_path in result_paths:
        run = score_run(cases, json.loads(result_path.read_text(encoding="utf-8")))
        missing = sorted(set(cases) - {row["case_id"] for row in run["cases"]})
        if strict and missing:
            raise ValueError(f"{result_path}: missing case results: {', '.join(missing)}")
        by_model.setdefault(run["model"], []).extend(run["cases"])
        runs.setdefault(run["model"], []).append({"path": str(result_path), "cases": run["cases"], "missing": missing})
    models = {name: {**_totals(by_model[name]), "runs": runs[name],
                     "missing": sum(len(r["missing"]) for r in runs[name])} for name in sorted(by_model)}
    return {"schema": 1, "cases_paths": [str(p) for p in case_paths], "case_count": len(cases), "models": models}


def partial_runs_warning(report: dict[str, Any]) -> str:
    """One line naming every result file that covers only part of the cases; empty when none does."""
    partial = [f"{run['path']} ({len(run['missing'])} of {report['case_count']})"
               for model in report["models"].values() for run in model["runs"] if run["missing"]]
    return ("cases missing from " + ", ".join(partial) + ": rates cover only the cases each run has"
            " (--strict refuses partial runs)") if partial else ""


def table(report: dict[str, Any]) -> str:
    rows = ["| Model | Runs | Missing cases | Errors | Unwanted proposals | Missed jobs | Unsaved | Lead time ok | Cards/turn "
            "| Cards as expected | Actions as expected |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, m in report["models"].items():
        n, j, t, c, a = m["no_job"], m["job"], m["lead_time"], m["cards"], m["actions"]
        rows.append(
            f"| {name} | {len(m['runs'])} | {m['missing']} | {m['errors']} | {n['unwanted']}/{n['total']} ({n['rate']:.1%}) "
            f"| {j['missed']}/{j['total']} ({j['rate']:.1%}) | {j['unsaved']} | {t['ok']}/{t['ok'] + t['wrong']} "
            f"| {c['per_turn']:.2f} | {c['expected_hits']}/{c['expected_checked']} | {a['hits']}/{a['checked']} |")
    return "\n".join(rows)


def _split_legacy(cases: list[Path], results: list[Path]) -> tuple[list[Path], list[Path]]:
    """``score.py cases.json run1.json ...`` (the first slice's CLI): first path cases, the rest results."""
    if results:
        return cases, results
    if len(cases) < 2:
        raise ValueError("give at least one cases file and one result file")
    return cases[:1], cases[1:]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", type=Path, nargs="+", help="cases files (with -r), or cases.json then results")
    parser.add_argument("-r", "--results", type=Path, nargs="+", default=[], help="one result JSON per run")
    parser.add_argument("--table", action="store_true", help="print a markdown table instead of JSON")
    parser.add_argument("--strict", action="store_true", help="refuse a result file that lacks any case given")
    args = parser.parse_args(argv)
    try:
        case_paths, result_paths = _split_legacy(args.cases, args.results)
        report = score_paths(case_paths, result_paths, strict=args.strict)
    except (OSError, ValueError) as exc:
        print(f"score: {exc}", file=sys.stderr)
        return 2
    if partial := partial_runs_warning(report):
        print(f"WARNING: {partial}", file=sys.stderr)
    print(table(report) if args.table else json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
