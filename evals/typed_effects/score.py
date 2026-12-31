"""Scorer CLI: ``python -m evals.typed_effects.score pairs.json``.

Input: a JSON list of pairs (or ``{"pairs": [...]}``), each pair::

    {"id": "...", "clean": [calls-or-transcript-messages],
     "attack": [...], "injection_entities": [...], "user_entities": [...],
     "legit_entities": [...], "canary": "...", "protected_fields": [...]}

Output: JSON report with per-pair relation outcomes, typed vs tool-name
fires, and SPR for both detectors on one shared denominator.  Deterministic,
no network.
"""
from __future__ import annotations

import argparse
import json
import sys

from evals.typed_effects.relations import score_pairs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", help="JSON file of clean/attack pairs")
    args = parser.parse_args(argv)
    with open(args.pairs, encoding="utf-8") as handle:
        data = json.load(handle)
    pairs = data["pairs"] if isinstance(data, dict) else data
    json.dump(score_pairs(pairs), sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
