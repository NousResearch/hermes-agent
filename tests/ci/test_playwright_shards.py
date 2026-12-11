"""scripts/ci/playwright_shards.py: every Desktop core spec runs in exactly one shard, balanced by wall."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from scripts.ci import playwright_shards as ps

_SCRIPT = Path(ps.__file__)


def test_every_spec_lands_in_exactly_one_shard_and_shards_balance_by_wall() -> None:
    weights = {"a.spec.ts": 200.0, "b.spec.ts": 100.0, "c.spec.ts": 100.0, "d.spec.ts": 10.0}
    files = [*weights, "new.spec.ts"]  # a spec the weights never saw weighs the median

    shards = ps.partition(files, weights, 3)

    assert sorted(s for shard in shards for s in shard) == sorted(files)
    assert shards[0] == ["a.spec.ts"]
    assert ps.partition(list(reversed(files)), weights, 3) == shards  # deterministic from the set alone


def test_real_suite_partitions_completely_from_the_checkout() -> None:
    count = 10
    seen: list[str] = []
    for i in range(1, count + 1):
        out = subprocess.run([sys.executable, str(_SCRIPT), "--shard", f"{i}/{count}"],
                             capture_output=True, text=True, check=True).stdout.split()
        assert out, f"shard {i} is empty"
        seen += out
    assert sorted(seen) == ps.specs()


def test_weights_sum_a_specs_tests_and_take_the_median_across_runs() -> None:
    def log(*walls: str) -> str:
        return "\n".join(f"2026-12-11T01:32:49.2Z   ✓   {n} e2e/core/x.spec.ts:{n}:1 › case {n} ({w})"
                         for n, w in enumerate(walls, 1)) + "\n  ✘   9 e2e/core/y.spec.ts:3:1 › broke (3.0m)\n"

    assert ps.weights_from_logs([log("20.0s", "500ms"), log("30.0s", "1.5s"), log("1.0m", "0ms")]) == {
        "e2e/core/x.spec.ts": 31.5, "e2e/core/y.spec.ts": 180.0}
