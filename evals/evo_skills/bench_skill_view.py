#!/usr/bin/env python3
"""Paired A/B benchmark for skill lookup (skill_view) and catalog rescans (skills_list).

Public fixtures only: the repo's bundled ``skills/`` and ``optional-skills/`` trees plus a
synthetic stress tree. No user data, no network.

  build  OUT --repo REPO [--stress N]   fixture HOME: bundled skills as the profile dir,
                                        optional-skills + a synthetic stress tree + an
                                        OVERLAPPING root (a subdir of the profile dir) as
                                        skills.external_dirs.
  worker --home H --op view|list --name N --reps R   (run with cwd/PYTHONPATH = tree)
  ab     --base TREE --cand TREE --home H [--home H2] --out JSON [--core 7] [--reps 7]

Each case runs both arms in fresh subprocesses in randomized order (AB or BA), pinned to
one core with taskset when available, and records every raw duration plus a sha256 of
every tool output for parity.
"""
import argparse
import hashlib
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path


def build(out: Path, repo: Path, stress: int) -> None:
    out, repo = out.resolve(), repo.resolve()  # Hermes resolves relative external_dirs under HERMES_HOME
    hermes = out / ".hermes"
    out.mkdir(parents=True, exist_ok=False)
    shutil.copytree(repo / "skills", hermes / "skills", ignore=shutil.ignore_patterns("index-cache"))
    ext = out / "ext"
    shutil.copytree(repo / "optional-skills", ext / "optional")
    ext_dirs = [str(ext / "optional"), str(hermes / "skills" / "research")]  # overlap on purpose
    if stress:
        root = ext / "stress"
        for i in range(stress):
            d = root / f"cat{i % 25}" / f"sub{i % 7}" / f"stress-skill-{i}"
            (d / "references").mkdir(parents=True)
            (d / "assets").mkdir()
            (d / "SKILL.md").write_text(
                "---\n"
                f"name: stress-{i}-declared\n"
                f"description: Synthetic stress skill number {i} for lookup benchmarks.\n"
                "version: 1.0.0\n"
                "metadata:\n  hermes:\n    tags: [stress, benchmark, synthetic]\n"
                "    related_skills: [arxiv]\n"
                "---\n\n# Stress\n\n" + ("Body line for stress testing.\n" * 40),
                encoding="utf-8")
            for j in range(3):
                (d / "references" / f"ref{j}.md").write_text(f"ref {j}\n")
            for j in range(10):
                (d / "assets" / f"a{j}.bin").write_bytes(b"x" * 64)
        ext_dirs.append(str(root))
    hermes.joinpath("config.yaml").write_text(
        "skills:\n  external_dirs:\n" + "".join(f"    - {p}\n" for p in ext_dirs), encoding="utf-8")


def worker(home: str, op: str, name: str, reps: int) -> None:
    os.environ["HOME"] = home
    os.environ["HERMES_HOME"] = str(Path(home) / ".hermes")
    sys.path.insert(0, os.getcwd())  # the tree under test (cwd), never an installed copy
    from tools import skills_tool as st
    from tools.registry import registry

    def call(i):
        if op == "view":
            return registry.dispatch("skill_view", {"name": name}, task_id=f"bench-{i}")
        st._SKILLS_CACHE.clear()  # TTL-like rescan, not an explicit full cache purge
        return registry.dispatch("skills_list", {}, task_id=f"bench-{i}")

    first = call(-1)  # warm imports / caches like a live session's second call
    times, digests = [], set()
    for i in range(reps):
        t = time.perf_counter_ns()
        out = call(i)
        times.append(time.perf_counter_ns() - t)
        digests.add(hashlib.sha256(str(out).encode()).hexdigest())
    digests.add(hashlib.sha256(str(first).encode()).hexdigest())
    ok = json.loads(first).get("success")
    print(json.dumps({"times_ns": times, "digests": sorted(digests), "success": ok,
                      "module": st.__file__}))


def run_arm(tree: str, home: str, op: str, name: str, reps: int, core) -> dict:
    tree, home = str(Path(tree).resolve()), str(Path(home).resolve())  # worker runs with cwd=tree
    cmd = [sys.executable, str(Path(__file__).resolve()), "worker", "--home", home,
           "--op", op, "--name", name, "--reps", str(reps)]
    if core is not None and shutil.which("taskset"):
        cmd = ["taskset", "-c", str(core)] + cmd
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([tree] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    r = subprocess.run(cmd, cwd=tree, env=env, capture_output=True, text=True, timeout=600, check=False)
    if r.returncode != 0:
        raise SystemExit(f"worker failed ({tree}, {op}, {name}):\n{r.stderr[-2000:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def ab(args) -> None:
    rng = random.Random(args.seed)
    cases = []
    for home in args.home:
        for name in args.names.split(","):
            cases.append((home, "view", name))
        cases.append((home, "list", "-"))
    cases = cases * args.repeat
    rng.shuffle(cases)
    records = []
    for idx, (home, op, name) in enumerate(cases):
        order = rng.choice(["AB", "BA"])
        res = {}
        for arm in order:
            res[arm] = run_arm(args.base if arm == "A" else args.cand, home, op, name, args.reps, args.core)
        a, b = res["A"], res["B"]
        m = re.fullmatch(r"stress-(\d+)-declared|stress-skill-(\d+)", name)  # both generated name forms
        expect = name != "no-such-skill" and (not m or any(
            Path(home, "ext", "stress").glob(f"*/*/stress-skill-{m[1] or m[2]}")))
        assert a["success"] is b["success"] is expect, f"{home} {op} {name}: fixture miss {a['success']}/{b['success']}"
        assert a["module"].startswith(str(Path(args.base).resolve())), a["module"]
        assert b["module"].startswith(str(Path(args.cand).resolve())), b["module"]
        ma, mb = statistics.median(a["times_ns"]), statistics.median(b["times_ns"])
        rec = {"case": idx, "home": Path(home).name, "op": op, "name": name, "order": order,
               "base_ns": a["times_ns"], "cand_ns": b["times_ns"], "base_median_ns": ma,
               "cand_median_ns": mb, "speedup": ma / mb, "success": a["success"],
               "parity": a["digests"] == b["digests"], "digests": a["digests"]}
        records.append(rec)
        print(f"{idx:3d} {order} {rec['home']:>14} {op:4} {name:28} base {ma/1e6:8.2f}ms "
              f"cand {mb/1e6:8.2f}ms x{ma/mb:5.2f} parity={rec['parity']}", flush=True)
    summary = {}
    groups: dict[tuple[str, str], list[float]] = {}
    for row in records:
        key = (str(row["home"]), str(row["op"]))
        groups.setdefault(key, []).append(float(row["speedup"]))
    for key, sp in sorted(groups.items()):
        summary["/".join(key)] = {"n": len(sp), "geomean_speedup": statistics.geometric_mean(sp),
                                  "min": min(sp), "max": max(sp)}
    allsp = [speed for group in groups.values() for speed in group]
    out = {"base": args.base, "cand": args.cand, "core": args.core, "reps": args.reps,
           "seed": args.seed, "n_cases": len(records),
           "all_parity": all(r["parity"] for r in records),
           "geomean_speedup": statistics.geometric_mean(allsp), "summary": summary,
           "records": records}
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "records"}, indent=1))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("out", type=Path)
    b.add_argument("--repo", type=Path, required=True)
    b.add_argument("--stress", type=int, default=0)
    w = sub.add_parser("worker")
    w.add_argument("--home", required=True)
    w.add_argument("--op", choices=["view", "list"], required=True)
    w.add_argument("--name", required=True)
    w.add_argument("--reps", type=int, default=7)
    a = sub.add_parser("ab")
    a.add_argument("--base", required=True)
    a.add_argument("--cand", required=True)
    a.add_argument("--home", action="append", required=True)
    a.add_argument("--names", default="arxiv,github,dogfood,stress-17-declared,no-such-skill")
    a.add_argument("--out", required=True)
    a.add_argument("--core", type=int, default=7)
    a.add_argument("--reps", type=int, default=7)
    a.add_argument("--repeat", type=int, default=3)
    a.add_argument("--seed", type=int, default=20261213)
    args = p.parse_args()
    if args.cmd == "build":
        build(args.out, args.repo, args.stress)
    elif args.cmd == "worker":
        worker(args.home, args.op, args.name, args.reps)
    else:
        ab(args)


if __name__ == "__main__":
    main()
