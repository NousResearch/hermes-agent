"""Paired randomized AB/BA benchmark of the token estimator, base vs candidate checkout.

usage: python run_bench.py <base_repo> <cand_repo> <out.json> [cases_per_shape]

Each case runs both arms in fresh processes (order randomized per case, pinned to one core with
``taskset`` when available) on the public fixture (``fixture.py``; no user data) and records the
median per-call duration plus output parity (request total, per-message estimates).
Shapes: long warm walk (the per-iteration preflight), long cold walk (first walk / after eviction),
mid warm, and a small 4-message case (no small-case regression).
"""
import json
import os
import random
import shutil
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SHAPES = [("warm", 200, 30), ("cold", 200, 15), ("warm", 40, 50), ("small", 40, 200)]


def run(repo: str, n: int, mode: str, reps: int) -> dict:
    cmd = [sys.executable, "-W", "ignore", os.path.join(HERE, "bench_case.py"), repo, str(n), mode, str(reps)]
    if shutil.which("taskset"):
        cmd = ["taskset", "-c", os.environ.get("EVO_TOK_CORE", "5"), *cmd]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=180).stdout
    return json.loads(out.strip().splitlines()[-1])


def main() -> None:
    base, cand, dest = sys.argv[1:4]
    per = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    rng = random.Random(20261213)
    rows: list[dict] = []
    for mode, n, reps in SHAPES:
        for case in range(per):
            order = ["base", "cand"] if rng.random() < 0.5 else ["cand", "base"]
            res = {arm: run(base if arm == "base" else cand, n, mode, reps) for arm in order}
            rows.append({"shape": f"{mode}-{n}", "case": case, "order": "".join(a[0].upper() for a in order),
                         "base_s": res["base"]["median_s"], "cand_s": res["cand"]["median_s"],
                         "parity": all(res["base"][k] == res["cand"][k] for k in ("total", "per_msg_sum", "per_msg_hash"))})
    summary = {}
    for shape in dict.fromkeys(r["shape"] for r in rows):
        rs = [r for r in rows if r["shape"] == shape]
        ratios = [r["base_s"] / r["cand_s"] for r in rs]
        summary[shape] = {"n": len(rs), "base_median_s": statistics.median(r["base_s"] for r in rs),
                          "cand_median_s": statistics.median(r["cand_s"] for r in rs),
                          "speedup_median": statistics.median(ratios), "speedup_min": min(ratios),
                          "parity_all": all(r["parity"] for r in rs)}
    json.dump({"rows": rows, "summary": summary, "cases": len(rows)}, open(dest, "w", encoding="utf-8"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
