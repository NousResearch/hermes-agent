"""Paired AB/BA benchmark of the token estimator, base vs candidate checkout.

usage: python run_bench.py <base_repo> <cand_repo> <out.json> [cases_per_shape]

Each case runs both arms in fresh processes (order alternating per case, pinned to one core with
``taskset`` when available) on the public fixture (``fixture.py``; no user data) and records the
median per-call duration. Parity compares every value both arms' timed calls returned; any mismatch
aborts the run. Shapes: an ordinary 50-message chat, one warm plain message, and the long synthetic
session warm (per-iteration preflight) and cold (first walk / after eviction) as stress cases.
"""
import json
import os
import shutil
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SHAPES = [("ordinary-50", 150), ("single", 500), ("warm-200", 30), ("cold-200", 15)]


def run(repo: str, shape: str, reps: int) -> dict:
    cmd = [sys.executable, "-W", "ignore", os.path.join(HERE, "bench_case.py"), repo, shape, str(reps)]
    if shutil.which("taskset"):
        cmd = ["taskset", "-c", os.environ.get("EVO_TOK_CORE", "5"), *cmd]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=180).stdout
    return json.loads(out.strip().splitlines()[-1])


def main() -> None:
    base, cand, dest = sys.argv[1:4]
    per = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    rows: list[dict] = []
    for shape, reps in SHAPES:
        for case in range(per):
            order = ["base", "cand"] if case % 2 == 0 else ["cand", "base"]
            res = {arm: run(base if arm == "base" else cand, shape, reps) for arm in order}
            if res["base"]["results"] != res["cand"]["results"]:
                sys.exit(f"parity mismatch: {shape} case {case}")
            rows.append({"shape": shape, "case": case, "order": "".join(a[0].upper() for a in order),
                         "base_s": res["base"]["median_s"], "cand_s": res["cand"]["median_s"]})
    summary = {}
    for shape in dict.fromkeys(r["shape"] for r in rows):
        rs = [r for r in rows if r["shape"] == shape]
        ratios = [r["base_s"] / r["cand_s"] for r in rs]
        summary[shape] = {"n": len(rs), "base_median_s": statistics.median(r["base_s"] for r in rs),
                          "cand_median_s": statistics.median(r["cand_s"] for r in rs),
                          "speedup_median": statistics.median(ratios), "wins": sum(x > 1 for x in ratios)}
    json.dump({"rows": rows, "summary": summary, "cases": len(rows)}, open(dest, "w", encoding="utf-8"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
