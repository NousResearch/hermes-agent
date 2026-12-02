"""Compare two completed runs (baseline vs candidate) from their summary.json files.

    python -m bench.compare <baseline_run_dir> <candidate_run_dir> [--out FILE]
                            [--allow-partial] [--allow-config-mismatch]

Refuses (exit 2) when: a summary.json is missing; splits differ; either run is partial (unless
--allow-partial); settings that must match for a fair comparison differ (unless
--allow-config-mismatch, then they are listed under "warnings"); the split is heldout and
HERMES_BENCH_ALLOW_HELDOUT != "1". Reports numbers and a conservative range check; it is NOT a
significance test (few repeats).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List

HELDOUT_ENV = "HERMES_BENCH_ALLOW_HELDOUT"
MUST_MATCH = ("split", "mock", "model", "provider", "temperature_requested", "timeout_seconds",
              "max_steps", "pinned_commit", "task_ids")
MAJORITY = 0.5  # "previously passing" = passed in MORE than half of the repeats


class CompareError(ValueError):
    pass


def _load(run_dir: Path | str) -> Dict[str, Any]:
    p = Path(run_dir) / "summary.json"
    if not p.is_file():
        raise CompareError(f"{p}: summary.json missing: no evidence")
    s = json.loads(p.read_text(encoding="utf-8"))
    for k in ("aggregate", "split", "task_ids"):
        if k not in s:
            raise CompareError(f"{p}: missing key {k!r}")
    return s


def _suite(s: Dict[str, Any]) -> Dict[str, Any]:
    rates = s["aggregate"]["suite"]["pass_rate_per_repeat"]
    return {
        "repeats": len(rates),
        "pass_rate_mean": statistics.fmean(rates) if rates else 0.0,
        "pass_rate_std": statistics.stdev(rates) if len(rates) > 1 else 0.0,
        "pass_rate_min": min(rates) if rates else 0.0,
        "pass_rate_max": max(rates) if rates else 0.0,
        "pass_rate_per_repeat": rates,
        "tokens_total_mean": s["aggregate"]["suite"]["tokens_total"]["mean"],
        "steps_total_mean": s["aggregate"]["suite"]["steps_total"]["mean"],
        "time_seconds_total_mean": s["aggregate"]["suite"]["time_seconds_total"]["mean"],
        "error_or_timeout": s.get("error_or_timeout"),
        "candidate_id": s.get("candidate_id"),
        "candidate_hash": s.get("candidate_hash"),
        "run_id": s.get("run_id"),
    }


def compare_runs(base_dir, cand_dir, *, allow_partial: bool = False,
                 allow_config_mismatch: bool = False) -> Dict[str, Any]:
    b, c = _load(base_dir), _load(cand_dir)
    if b["split"] != c["split"]:
        raise CompareError(f"splits differ: {b['split']!r} vs {c['split']!r}")
    if b["split"] == "heldout" and os.environ.get(HELDOUT_ENV) != "1":
        raise PermissionError(f"held-out comparison is sealed; set {HELDOUT_ENV}=1 (final evaluation only)")
    if (b.get("partial") or c.get("partial")) and not allow_partial:
        raise CompareError("a run is partial (--task-id subset): not valid for decisions; use --allow-partial for sanity only")
    warnings: List[str] = []
    for k in MUST_MATCH:
        if b.get(k) != c.get(k):
            msg = f"{k} differs: {b.get(k)!r} vs {c.get(k)!r}"
            if not allow_config_mismatch:
                raise CompareError("not a fair comparison: " + msg)
            warnings.append(msg)
    if b["repeat"] != c["repeat"]:
        warnings.append(f"repeat differs: {b['repeat']} vs {c['repeat']}")
    if b.get("candidate_hash") and b.get("candidate_hash") == c.get("candidate_hash"):
        warnings.append("same candidate_hash on both sides: this compares a candidate with itself (noise estimate)")

    bt, ct = b["aggregate"]["per_task"], c["aggregate"]["per_task"]
    tasks: Dict[str, Any] = {}
    for tid in sorted(set(bt) & set(ct)):
        bp, cp = bt[tid]["pass_rate"], ct[tid]["pass_rate"]
        tasks[tid] = {
            "baseline_pass_rate": bp, "candidate_pass_rate": cp, "delta": cp - bp,
            "baseline_flaky": bool(bt[tid].get("flaky")), "candidate_flaky": bool(ct[tid].get("flaky")),
            "previously_passing": bp > MAJORITY,
            "regressed": bp > MAJORITY and cp <= MAJORITY,
        }
    sb, sc = _suite(b), _suite(c)
    delta = sc["pass_rate_mean"] - sb["pass_rate_mean"]
    return {
        "comparison_version": 1,
        "split": b["split"],
        "baseline": sb,
        "candidate": sc,
        "delta_pass_rate_mean": delta,
        "ranges_do_not_overlap": (sc["pass_rate_min"] > sb["pass_rate_max"]) if delta > 0
                                 else (sc["pass_rate_max"] < sb["pass_rate_min"]) if delta < 0 else False,
        "tokens_total_delta": sc["tokens_total_mean"] - sb["tokens_total_mean"],
        "tasks": tasks,
        "improved": [t for t, v in tasks.items() if v["delta"] > 0],
        "worsened": [t for t, v in tasks.items() if v["delta"] < 0],
        "regressed_previously_passing": [t for t, v in tasks.items() if v["regressed"]],
        "flaky_tasks": sorted(t for t, v in tasks.items() if v["baseline_flaky"] or v["candidate_flaky"]),
        "warnings": warnings,
        "note": "Mean/std over few repeats; ranges_do_not_overlap is a conservative range check, not a significance test.",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.compare")
    ap.add_argument("baseline_run_dir")
    ap.add_argument("candidate_run_dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--allow-config-mismatch", action="store_true")
    a = ap.parse_args(argv)
    try:
        r = compare_runs(a.baseline_run_dir, a.candidate_run_dir, allow_partial=a.allow_partial,
                         allow_config_mismatch=a.allow_config_mismatch)
    except (PermissionError, CompareError, json.JSONDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    out = Path(a.out) if a.out else Path(a.candidate_run_dir) / "comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(r, f, indent=2)
        f.write("\n")
    b, c = r["baseline"], r["candidate"]
    print(f"split={r['split']} baseline={b['pass_rate_mean']:.3f}+-{b['pass_rate_std']:.3f} "
          f"candidate={c['pass_rate_mean']:.3f}+-{c['pass_rate_std']:.3f} delta={r['delta_pass_rate_mean']:+.3f}")
    print(f"ranges_do_not_overlap={r['ranges_do_not_overlap']} regressed={r['regressed_previously_passing']}")
    for w in r["warnings"]:
        print(f"warning: {w}")
    print(f"out={out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
