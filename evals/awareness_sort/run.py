"""How well watched-account items are sorted: now, summary or ignore.

Each case goes through the real feed filters and ``awareness.sort.sort_items``, on whatever model the home routes the
``awareness`` auxiliary task to, one call per item at the time it arrived (as an app event brings it):

  HERMES_HOME=<scratch home> NOUS_API_KEY=... python -m evals.awareness_sort.run --reps 3 [--together] [--out FILE]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from awareness import feeds, sort

CASES = Path(__file__).with_name("cases.json")
_LABELS = {"now": "now", "digest": "summary", "done": "ignore"}


class _OneMessage(feeds.Reader):
    """Slack's search, finding just *match*."""

    def __init__(self, match: dict[str, Any]) -> None:
        super().__init__("slack", None, lambda: False)
        self.match = match

    def __call__(self, tool: str, **arguments: Any) -> dict[str, Any]:
        return {"messages": {"matches": [self.match], "paging": {"pages": 1}}}


def feed_item(case: dict[str, Any]) -> feeds.Item:
    """The case as the account's feed hands it on, or skips it."""
    raw, arrived = case["item"], datetime.fromisoformat(case["arrived"])
    if case["app"] == "gmail":
        item = feeds._mail(feeds.Reader("gmail", None, lambda: True), raw["id"], raw)
    elif case["app"] == "googlecalendar":
        item = feeds._event(raw, arrived)
    else:
        item = feeds.slack(_OneMessage(raw), "0 0", 0.0).items[0]
    assert item is not None, case["id"]
    return item


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--together", action="store_true", help="one call for all items, as after a quiet hour")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    spent: dict[str, Any] = {"cost": 0.0, "unpriced": 0, "calls": 0, "models": set()}
    call = sort.call_llm

    def counted(*a: Any, **kw: Any) -> Any:
        spent["calls"] += 1
        response = call(*a, **kw)
        cost = getattr(response.usage, "cost", None)
        spent["cost"] += cost or 0.0
        spent["unpriced"] += cost is None
        spent["models"].add(response.model)
        return response

    sort.call_llm = counted
    cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    got: dict[str, list[tuple[str, str]]] = {case["id"]: [] for case in cases}
    rows: list[dict[str, Any]] = []
    for case in cases:
        item = feed_item(case)
        if item.skip:
            got[case["id"]] = [("ignore", f"dropped by code: {item.skip}")] * args.reps
        else:
            rows.append({"app": case["app"], "item_id": case["id"], "summary": item.summary, "data_use": case["data_use"],
                         "happened_at": datetime.fromisoformat(case["arrived"]).timestamp()})
    for _ in range(args.reps):
        for batch in [rows] if args.together else [[row] for row in rows]:
            now = datetime.fromtimestamp(max(row["happened_at"] for row in batch)).astimezone() + timedelta(seconds=10)
            for row, state, why in sort.sort_items(batch, now):
                got[row["item_id"]].append((_LABELS[state], why))

    right = broken = failed = 0
    for case in cases:
        answers = got[case["id"]]
        unsorted = sum(why == sort._NOT_SORTED for _, why in answers)  # a failed call, not a verdict
        hits = sum(label == case["expected"] and why != sort._NOT_SORTED for label, why in answers)
        by_code = all(why.startswith("dropped by code") for _, why in answers)
        bad = [label for label, _ in answers if label == case.get("never")]
        broken += bool(bad) or by_code != case.get("dropped_by_code", False)
        right += hits
        failed += unsorted
        print(f"{case['id']:26} want {case['expected']:8} {hits}/{args.reps}  {dict(Counter(label for label, _ in answers))}"
              f"{'  CODE' if by_code else ''}{'  NEVER BROKEN' if bad else ''}{f'  NOT SORTED {unsorted}' if unsorted else ''}"
              f"  ({answers[-1][1]})")
    total = len(cases) * args.reps
    print(f"accuracy {right}/{total} = {right / total:.3f}; hard rules broken {broken}; not sorted {failed}; {spent['calls']} calls on "
          f"{sorted(spent['models'])}; ${spent['cost']:.5f} ({spent['unpriced']} without a price)")
    if args.out:
        args.out.write_text(json.dumps({"got": got, **spent, "models": sorted(spent["models"])}, indent=2), encoding="utf-8")
    return 1 if broken or failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
