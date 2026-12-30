"""The job matrix of the Windows install + update E2E: one job per journey (one install).

A journey file is one job, except a file whose module fixtures are independent journeys
(``scripts/run_tests/split.py`` ``fixture_groups``): it gets one job per fixture group,
each selecting its tests with ``-k``. Every update and gateway lifetime takes the
harness's machine-wide gateway-phase lock, so two journeys on one runner queue for it;
on separate runners they overlap. The last group of a file is the complement of the
others, so no test of a split file can fall outside every job.

    windows_journeys.py [SUITE_DIR]   the matrix as JSON on stdout

Each entry: ``file`` (relative to the suite), ``keyword`` (``-k``, empty for the whole
file), ``fixtures`` (space-separated module fixtures the job sets up), ``name`` (job
label) and ``id`` (artifact-safe, unique). Stdlib only: the plan job runs it on a sparse checkout.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.run_tests.split import fixture_groups

SUITE = Path("tests/e2e/core/windows_update")


def plan(suite: Path) -> list[dict[str, str]]:
    shards = []
    for path in sorted(suite.rglob("test_*.py")):
        rel = path.relative_to(suite).as_posix()
        groups = fixture_groups(path.read_text(encoding="utf-8-sig"))
        if not groups:
            shards.append({"file": rel, "keyword": "", "fixtures": "", "name": rel, "id": rel})
            continue
        for i, group in enumerate(groups, 1):
            fixtures = " ".join(group.fixtures)
            shards.append({"file": rel, "keyword": group.keyword, "fixtures": fixtures,
                           "name": f"{rel} {i}/{len(groups)} {fixtures}", "id": f"{rel}-{i}"})
    return shards


def main(argv: list[str]) -> int:
    shards = plan(Path(argv[0]) if argv else SUITE)
    if not shards:  # a plan that selects nothing is a wiring bug, not a pass
        print("no journey files under the suite", file=sys.stderr)
        return 1
    print(json.dumps(shards, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
