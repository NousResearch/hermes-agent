"""Paired AB/BA benchmark: ContextCompressor.compress on public synthetic tool-rich transcripts.

Arm ``base`` swaps the HEAD (pre-change) ``tools/results.py`` source into the live module (its helpers are
imported lazily at call time); arm ``cand`` runs the working tree. Each run is its own subprocess with a fresh
HERMES_HOME at an identical path and a frozen archive timestamp, so outputs are byte-comparable.
No network: the summary LLM call is stubbed.

  python evals/evo_context/ab_bench.py --base-src /path/to/base_results.py --cases 32 --out bench.json
"""
from __future__ import annotations
import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

CHILD = r'''
import copy, hashlib, json, os, sys, time
sys.path.insert(0, os.getcwd()); sys.path.insert(0, "evals/evo_context")
arm, rounds, seed, base_src = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
_fixed = time.gmtime(1_800_000_000)
import tools.results as R
if arm == "base":
    exec(compile(open(base_src).read(), R.__file__, "exec"), R.__dict__)
R.time = type("T", (), {"time": staticmethod(time.time), "strftime": staticmethod(time.strftime),
                        "gmtime": staticmethod(lambda *a: _fixed)})
from gen import transcript
from agent.context_compressor import ContextCompressor
msgs = transcript(rounds, seed)
c = ContextCompressor(model="test/model", quiet_mode=True, config_context_length=200_000)
c._call_summary_llm = lambda *a, **k: "## Goal\nsynthetic summary"
t = time.perf_counter()
out = c.compress(copy.deepcopy(msgs), force=True)
dt = time.perf_counter() - t
blob = json.dumps(out, sort_keys=True, default=str).encode()
from pathlib import Path
folder = Path(os.environ["HERMES_HOME"]) / "cache" / "pruned"
files = sorted(p.name + hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir())
print(json.dumps({"s": dt, "rows_in": len(msgs), "rows_out": len(out), "sha": hashlib.sha256(blob).hexdigest(),
                  "files": hashlib.sha256("\n".join(files).encode()).hexdigest(), "n_files": len(files)}))
'''

def run(arm, rounds, seed, base_src, home, cpu):
    shutil.rmtree(home, ignore_errors=True); os.makedirs(home)
    env = dict(os.environ, HERMES_HOME=home)
    cmd = (["taskset", "-c", str(cpu)] if cpu is not None and shutil.which("taskset") else []) \
        + [sys.executable, "-c", CHILD, arm, str(rounds), str(seed), base_src]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600, check=False)
    line = [l for l in p.stdout.splitlines() if l.startswith("{")]
    if p.returncode or not line:
        raise SystemExit(f"{arm} failed: {p.stderr[-2000:]}")
    return json.loads(line[-1])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-src", required=True); ap.add_argument("--cases", type=int, default=32)
    ap.add_argument("--sizes", default="20,60,200,800,2000"); ap.add_argument("--cpu", type=int, default=None)
    ap.add_argument("--seed", type=int, default=2026); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = random.Random(a.seed); sizes = [int(x) for x in a.sizes.split(",")]
    with tempfile.TemporaryDirectory(prefix="evo-context-") as root:
        benchmark(a, rng, sizes, str(Path(root) / "profile"))


def benchmark(a, rng, sizes, home):
    rows = []
    for i in range(a.cases):
        rounds, seed = sizes[i % len(sizes)], rng.randint(0, 10**6)
        order = ["base", "cand"] if rng.random() < 0.5 else ["cand", "base"]
        res = {arm: run(arm, rounds, seed, a.base_src, home, a.cpu) for arm in order}
        row = {"case": i, "rounds": rounds, "seed": seed, "order": "".join(x[0].upper() for x in order),
               "base_s": res["base"]["s"], "cand_s": res["cand"]["s"], "rows_in": res["base"]["rows_in"],
               "parity_out": res["base"]["sha"] == res["cand"]["sha"],
               "parity_files": res["base"]["files"] == res["cand"]["files"], "n_files": res["base"]["n_files"]}
        rows.append(row); print(json.dumps(row), flush=True)
    Path(a.out).write_text(json.dumps({"cases": rows}, indent=1), encoding="utf-8")
    if not all(row["parity_files"] and row["parity_out"] for row in rows):
        raise SystemExit("archive or transcript mismatch")

if __name__ == "__main__":
    main()