"""Failure summaries for B2's variation agent. TRAIN SPLIT ONLY.

    python -m bench.summarize <run_dir> [--out <file>]

Reads <run_dir>/summary.json and <run_dir>/reports/*.json (+ trajectories for a short final-response
excerpt of failed repeats) and writes failure_summary.json. Refuses held-out runs (exit 2) and runs
without summary.json (missing summary.json = no evidence). Format is a proposal agreed with B2, not a
frozen interface.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from bench.scorer.report import validate_score_report

FAILURE_SUMMARY_VERSION = 1
EXCERPT_CHARS = 300
_REPEAT = re.compile(r"^(.*)__r(\d+)$")


class SummaryError(ValueError):
    pass


def _stem_to_task_repeat(stem: str) -> Tuple[str, int]:
    m = _REPEAT.match(stem)
    return (m.group(1), int(m.group(2))) if m else (stem, 1)


def _final_response_excerpt(run_dir: Path, stem: str) -> Optional[str]:
    p = run_dir / "trajectories" / f"{stem}.jsonl"
    if not p.is_file():
        return None
    last = None
    with open(p, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("type") == "agent_result":
                last = (rec.get("data") or {}).get("final_response")
    return last[:EXCERPT_CHARS] if isinstance(last, str) else None


def _mean(vals: List[float]) -> float:
    return statistics.fmean(vals) if vals else 0.0


def summarize_run(run_dir: Path | str) -> Dict[str, Any]:
    run = Path(run_dir)
    sp = run / "summary.json"
    if not sp.is_file():
        raise SummaryError("summary.json missing: no evidence")
    summary = json.loads(sp.read_text(encoding="utf-8"))
    if summary.get("split") != "train":
        raise PermissionError("failure summaries are train-only; refusing a non-train run")

    per_task: Dict[str, List[Tuple[int, str, Dict[str, Any]]]] = {}
    for rp in sorted((run / "reports").glob("*.json")):
        r = json.loads(rp.read_text(encoding="utf-8"))
        validate_score_report(r)
        if r["split"] != "train":
            raise PermissionError("failure summaries are train-only; found a non-train report")
        task_id, repeat = _stem_to_task_repeat(rp.stem)
        if task_id != r["task_id"]:
            raise SummaryError(f"report file {rp.name} does not match its task_id {r['task_id']!r}")
        per_task.setdefault(task_id, []).append((repeat, rp.stem, r))
    if not per_task:
        raise SummaryError("no reports found: no evidence")

    tasks: Dict[str, Any] = {}
    by_repeat: Dict[int, List[bool]] = {}
    for task_id in sorted(per_task):
        rows = sorted(per_task[task_id], key=lambda x: x[0])
        reports = [r for _, _, r in rows]
        outcomes: Dict[str, int] = {}
        reasons: Dict[str, int] = {}
        failed: List[Dict[str, Any]] = []
        for repeat, stem, r in rows:
            outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
            by_repeat.setdefault(repeat, []).append(r["passed"])
            if not r["passed"]:
                reasons[r["failure_reason"]] = reasons.get(r["failure_reason"], 0) + 1
                failed.append({"repeat": repeat, "outcome": r["outcome"], "failure_reason": r["failure_reason"],
                               "final_response_excerpt": _final_response_excerpt(run, stem)})
        n_pass = sum(1 for r in reports if r["passed"])
        tasks[task_id] = {
            "n": len(reports),
            "pass_rate": n_pass / len(reports),
            "flaky": 0 < n_pass < len(reports),
            "outcomes": outcomes,
            "failure_reasons": [{"reason": k, "count": v} for k, v in sorted(reasons.items(), key=lambda kv: (-kv[1], kv[0]))],
            "tokens_mean": _mean([r["tokens"] for r in reports]),
            "steps_mean": _mean([r["steps"] for r in reports]),
            "time_seconds_mean": _mean([r["time_seconds"] for r in reports]),
            "failed_repeats": failed,
        }
    ranked = sorted((t for t, v in tasks.items() if v["pass_rate"] < 1.0), key=lambda t: (tasks[t]["pass_rate"], t))
    return {
        "failure_summary_version": FAILURE_SUMMARY_VERSION,
        "run_id": summary.get("run_id"),
        "candidate_id": summary.get("candidate_id"),
        "candidate_hash": summary.get("candidate_hash"),
        "split": "train",
        "repeat": summary.get("repeat"),
        "partial": bool(summary.get("partial")),
        "error_or_timeout": summary.get("error_or_timeout"),
        "suite_pass_rate_per_repeat": [sum(v) / len(v) for _, v in sorted(by_repeat.items())],
        "tasks": tasks,
        "ranked_failing_tasks": ranked,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.summarize")
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None, help="output file (default <run_dir>/failure_summary.json)")
    a = ap.parse_args(argv)
    try:
        result = summarize_run(a.run_dir)
    except PermissionError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except (SummaryError, json.JSONDecodeError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    out = Path(a.out) if a.out else Path(a.run_dir) / "failure_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(f"failing_tasks={len(result['ranked_failing_tasks'])} partial={result['partial']}")
    print(f"out={out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
