"""Paired randomized A/B of the composite listing/count workload (worker.py) between two code roots on fixture DBs.

usage: python run_ab.py --base ROOT_A --cand ROOT_B --db NAME=PATH [--db ...] --cases 30 --requests 5
       [--python PY] [--site SITEPKGS] [--cpu 5] --out bench.json
Each case runs A and B as fresh processes in random order (AB or BA) on one pinned core; the case
statistic is the median request duration. Output parity: every case's digest must match across A/B.
"""
import argparse
import json
import os
import random
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(py, site, root, db, n, cpu, home, route):
    env = dict(os.environ, PYTHONPATH=f"{root}:{site}" if site else str(root), HOME=home, HERMES_HOME=home)
    if route:
        env["HERMES_HOME"] = str(Path(db).resolve().parent)
    cmd = (["taskset", "-c", str(cpu)] if cpu is not None else []) + [
        py, str(HERE / "worker.py"), db, str(n), route]
    out = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", check=True,
                         stdin=subprocess.DEVNULL, timeout=180)
    return json.loads(out.stdout.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--db", action="append", required=True)
    ap.add_argument("--cases", type=int, default=30)
    ap.add_argument("--requests", type=int, default=5)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--site", default="")
    ap.add_argument("--cpu", type=int, default=None)
    ap.add_argument("--home", required=True)
    ap.add_argument("--route", choices=("recent", "created"), default="", help="Use FastAPI with a fixture state.db")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    result = {"workload": a.route or "composite", "cases": [], "summary": {}}
    for spec in a.db:
        name, path = spec.split("=", 1)
        pairs = []
        for i in range(a.cases):
            order = rng.choice(["AB", "BA"])
            got = {}
            for arm in order:
                got[arm] = run(a.python, a.site, a.base if arm == "A" else a.cand, path, a.requests, a.cpu, a.home, a.route)
            a_ms = statistics.median(got["A"]["durations_ms"])
            b_ms = statistics.median(got["B"]["durations_ms"])
            parity = got["A"]["digest"] == got["B"]["digest"]
            result["cases"].append({"fixture": name, "case": i, "order": order, "base_ms": a_ms, "cand_ms": b_ms,
                                    "base_raw": got["A"]["durations_ms"], "cand_raw": got["B"]["durations_ms"],
                                    "parity": parity, "digest": got["A"]["digest"]})
            pairs.append((a_ms, b_ms, parity))
        ratios = [x / y for x, y, _ in pairs]
        result["summary"][name] = {
            "n": len(pairs), "base_median_ms": statistics.median(p[0] for p in pairs),
            "cand_median_ms": statistics.median(p[1] for p in pairs),
            "speedup_median": statistics.median(ratios), "speedup_min": min(ratios),
            "cand_faster_cases": sum(r > 1 for r in ratios), "parity_all": all(p[2] for p in pairs)}
        print(name, json.dumps(result["summary"][name]), flush=True)
    Path(a.out).write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
