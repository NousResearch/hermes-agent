"""Summarize a two-checkout replay and optionally flag repeatable slowdowns."""

import argparse
import json
from pathlib import Path
from statistics import median


def read_pairs(path, count, *, clients=None):
    pairs = [[] for _ in range(count)]
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if clients is not None and row["cold"]["peers"] != clients:
            continue
        pairs[row["pair"]].append(row)
    for i, pair in enumerate(pairs):
        if i % 2:
            pair.reverse()
        if len(pair) != 2:
            raise ValueError(f"{path} requires two arms for pair {i}")
    return pairs


def workloads(folder):
    sidebar = json.loads((folder / "sidebar.json").read_text())
    roots = sidebar["roots"]
    pairs = sidebar["pairs"]
    if len(roots) != 2 or not pairs:
        raise ValueError("Expected two checkouts and at least one pair")
    for name in pairs[0][0]["cases"]:
        yield "sidebar " + name, [[r["cases"][name]["ms"]["pipeline"] for r in pair] for pair in pairs]

    search = read_pairs(folder / "search.jsonl", len(pairs))
    startup = read_pairs(folder / "startup.jsonl", len(pairs))
    labels = [Path(root).name for root in roots]
    for queries, commands in zip(search, startup, strict=True):
        if [r["root"] for r in queries] != labels or [r["repo"] for r in commands] != labels:
            raise ValueError("Expected the same checkout order for every probe")
    for case in search[0][0]["results"]:
        yield "sessions " + case, [[r["results"][case]["median"] for r in pair] for pair in search]
    for phase in ("new", "repeat"):
        yield "CLI " + phase, [[r[phase]["ms"] for r in pair] for pair in startup]
    for peers in (1, 3):
        attach = read_pairs(folder / "attach.jsonl", len(pairs), clients=peers)
        if any([r["repo"] for r in pair] != roots for pair in attach):
            raise ValueError("WebSocket checkout order differs")
        for key in ("max_gap", "ready", "ping"):
            yield f"WS x{peers} {key}", [[r["cold"][key] for r in pair] for pair in attach]
        for key in ("warm_ready", "launch_ready"):
            yield f"WS x{peers} {key}", [[r[key] for r in pair] for pair in attach]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--fail-above", type=float, help="Percent increase in median with all pairs slower (min 5)")
    args = p.parse_args()
    failed = []
    print(f"{'Workload':24} {'base ms':>10} {'head ms':>10} {'change':>9}  head faster")
    for label, pairs in workloads(args.folder):
        base, head = map(median, zip(*pairs, strict=True))
        delta = (head / base - 1) * 100
        wins = sum(b < a for a, b in pairs)
        print(f"{label:24} {base:10.4f} {head:10.4f} {delta:+8.1f}%  {wins}/{len(pairs)}")
        if args.fail_above is not None and delta > args.fail_above and all(b > a for a, b in pairs):
            if len(pairs) >= 5:
                failed.append(label)
    if failed:
        raise SystemExit("Investigate repeatable slowdowns in " + ", ".join(failed))


if __name__ == "__main__":
    main()
