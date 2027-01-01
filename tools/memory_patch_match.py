"""Run an untrusted memory selector outside the store process so backtracking can be stopped."""

import json
import re
import sys


def select(pattern: str, entries: list[str]) -> dict:
    try:
        regex = re.compile(pattern, re.IGNORECASE | re.DOTALL)
    except (re.error, OverflowError, RecursionError) as exc:
        return {"error": f"Invalid pattern: {exc}", "reason": "invalid_args"}
    found = None
    for i, entry in enumerate(entries):
        match = regex.search(entry)
        if match is None:
            continue
        if match.start() == match.end():
            return {"error": "Pattern matched an empty span.", "reason": "invalid_args"}
        # Restart one character in, not at the end: 'aba' overlaps itself in 'ababa'.
        if found is not None or regex.search(entry, match.start() + 1):
            return {"error": "Ambiguous pattern. Match just one span in one entry.", "reason": "ambiguous"}
        found = {"index": i, "start": match.start(), "end": match.end()}
    return found or {"error": "No match for pattern.", "reason": "no_match"}


if __name__ == "__main__":
    print(json.dumps(select(*json.load(sys.stdin.buffer))))
