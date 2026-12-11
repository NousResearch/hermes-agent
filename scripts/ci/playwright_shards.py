"""Duration-balanced Playwright shards for the Desktop core suite (apps/desktop/e2e/core).

``playwright --shard=I/N`` splits by test count, so one shard drew
no-idle-reap.spec.ts (3.2 min) plus its share of the rest and ran ~11 min while
another ran 6. This splits whole spec files by their committed walls
(``apps/desktop/e2e/core/shard-weights.json``) with LPT, the same way
``scripts/run_tests_parallel.py --slice`` splits Python files, so every shard of
a run computes the same partition from the checkout alone.

    playwright_shards.py --shard 3/12             spec paths of shard 3, one per line
    playwright_shards.py --write-weights LOG...   regenerate the weights from job logs

A spec missing from the weights (new) weighs the median, so new specs spread
across shards instead of piling into one; stale weights only unbalance shards,
every spec still runs exactly once. Regenerate from the logs of every shard of
one or more green runs (``gh run view <run> --job <job> --log``).

Stdlib only: it runs before any toolchain is set up.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DESKTOP = REPO / "apps" / "desktop"
SUITE = DESKTOP / "e2e" / "core"
WEIGHTS = SUITE / "shard-weights.json"

# One list-reporter result line: "✓  12 e2e/core/x.spec.ts:18:1 › title (12.6s)".
_RESULT = re.compile(r"[✓✘]\s+\d+\s+(e2e/core/[^\s:]+\.spec\.ts):\d+:\d+ .*\((\d+(?:\.\d+)?)(ms|s|m)\)\s*$")
_UNIT = {"ms": 0.001, "s": 1.0, "m": 60.0}


def specs() -> list[str]:
    """Every spec of the suite, as playwright is given them (relative to apps/desktop)."""
    return sorted(p.relative_to(DESKTOP).as_posix() for p in SUITE.glob("*.spec.ts"))


def weights_from_logs(logs: list[str]) -> dict[str, float]:
    """The median, across *logs*, of each spec file's summed test walls in one log."""
    walls: dict[str, list[float]] = {}
    for text in logs:
        per_log: dict[str, float] = {}
        for match in map(_RESULT.search, text.splitlines()):
            if match:
                per_log[match[1]] = per_log.get(match[1], 0.0) + float(match[2]) * _UNIT[match[3]]
        for spec, wall in per_log.items():
            walls.setdefault(spec, []).append(wall)
    return {spec: round(statistics.median(w), 1) for spec, w in sorted(walls.items())}


def partition(files: list[str], weights: dict[str, float], count: int) -> list[list[str]]:
    """LPT: heaviest first onto the lightest shard; ties keep sorted order, so it is deterministic."""
    default = statistics.median(weights.values()) if weights else 1.0
    buckets: list[list[str]] = [[] for _ in range(count)]
    totals = [0.0] * count
    for spec in sorted(sorted(files), key=lambda s: -weights.get(s, default)):
        i = min(range(count), key=totals.__getitem__)
        buckets[i].append(spec)
        totals[i] += weights.get(spec, default)
    return buckets


def _parse_shard(raw: str) -> tuple[int, int]:
    index, _, count = raw.partition("/")
    i, n = int(index), int(count)
    if not 1 <= i <= n:
        raise argparse.ArgumentTypeError(f"--shard must be I/N with 1 <= I <= N, got {raw}")
    return i, n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--shard", type=_parse_shard, metavar="I/N", help="print shard I of N's spec paths")
    group.add_argument("--write-weights", nargs="+", metavar="LOG", help=f"regenerate {WEIGHTS.name} from job logs")
    args = parser.parse_args(argv)
    if args.write_weights:
        logs = [Path(p).read_text(encoding="utf-8-sig", errors="replace") for p in args.write_weights]
        weights = weights_from_logs(logs)
        if not weights:
            print("error: no Playwright result lines in the given logs", file=sys.stderr)
            return 1
        WEIGHTS.write_text(json.dumps(weights, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {len(weights)} spec weights to {WEIGHTS.relative_to(REPO)}")
        return 0
    index, count = args.shard
    weights = json.loads(WEIGHTS.read_text(encoding="utf-8-sig")) if WEIGHTS.is_file() else {}
    shard = partition(specs(), weights, count)[index - 1]
    if not shard:
        print(f"error: shard {index}/{count} has no specs (more shards than specs)", file=sys.stderr)
        return 1
    print("\n".join(shard))
    return 0


if __name__ == "__main__":
    sys.exit(main())
