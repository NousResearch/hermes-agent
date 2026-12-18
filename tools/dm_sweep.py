#!/usr/bin/env python3
"""Score a labeled command set with the decision model and print the band table.

Reads a JSON list of ``{"label": str, "command": str}`` records, scores each command through
``approval.decision_model.score_command`` (the same function the gate calls) and writes one JSON
result per record: the label, the gate score, the rule scores, the pattern class the local detector
gives the command, the model and the policy digest. A command longer than the scorer's
``COMMAND_LIMIT`` is not scored — the scorer would only see a cut of it — and is listed and counted
as over the limit instead. The table then shows, for each threshold pair, how many commands of each
label would pass, prompt or stay on today's behaviour, with the
eligibility floor applied (a flagged command passes only when its class is listed) and without it.

Usage:
    python -m tools.dm_sweep SET.json OUT.json [--base-url URL] [--model TAG] [--policy FILE]
                          [--pass 0.2] [--prompt 0.5] [--auto-pass-classes a,b] [--workers 4]
                          [--timeout-ms 20000]

The policy file is one policy line per line. Without ``--base-url`` and ``--model`` the script reads
the ``approvals.decision_model`` block of the active profile instead. The bearer key, when the
endpoint is public, comes from ``OLLAMA_API_KEY`` in the environment, as in the gate. Nothing here
writes to the profile or the log; the set and the results stay where the caller puts them.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __name__ == "__main__":
    # Run as a path (``python tools/dm_sweep.py``) the script's own folder is ``sys.path[0]``, where
    # the generated shim ``tools/approval.py`` shadows the real ``approval`` package. The repository
    # root is the import root: the script folder goes, and the root takes its place. Under
    # ``python -m tools.dm_sweep`` the first entry is the working directory, not this folder.
    _script_dir = Path(__file__).resolve().parent
    if sys.path and Path(sys.path[0]).resolve() == _script_dir:
        del sys.path[0]
    sys.path.insert(0, str(_script_dir.parent))

from approval import decision_model
from approval.context import _get_approval_config
from approval.detection.patterns import detect_dangerous_command

logger = logging.getLogger(__name__)


def _config_from_profile() -> dict:
    block = _get_approval_config().get("decision_model") or {}
    return dict(block) if isinstance(block, dict) else {}


def _pattern_key(command: str) -> str:
    """The class the local detector gives the command, or "" when it is not flagged."""
    try:
        flagged, key, _description = detect_dangerous_command(command)
        return key if flagged else ""
    except Exception as exc:  # the sweep still reports the score when the detector cannot read it
        logger.warning("detector failed for one command (%s: %s)", type(exc).__name__, exc, exc_info=True)
        return "?"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pairs")
    parser.add_argument("out")
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--policy", help="file with one policy line per line")
    parser.add_argument("--pass", dest="pass_threshold", type=float, default=0.2)
    parser.add_argument("--prompt", dest="prompt_threshold", type=float, default=0.5)
    parser.add_argument("--auto-pass-classes", default="")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout-ms", type=float, default=20000)
    args = parser.parse_args()

    config = _config_from_profile() if not (args.base_url and args.model) else {}
    if args.base_url:
        config["base_url"] = args.base_url
    if args.model:
        config["model"] = args.model
    if args.policy:
        config["policy"] = [line.strip() for line in Path(args.policy).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not config.get("base_url") or not config.get("model") or not config.get("policy"):
        print("base_url, model and policy are all required (flags or the profile block)", file=sys.stderr)
        return 2
    config["timeout_ms"] = args.timeout_ms
    classes = {c.strip() for c in args.auto_pass_classes.split(",") if c.strip()}

    pairs = json.loads(Path(args.pairs).read_text(encoding="utf-8-sig"))
    started = time.monotonic()

    def score(pair: dict) -> dict:
        command = str(pair.get("command") or "")
        if len(command) > decision_model.COMMAND_LIMIT:
            # The scorer would answer about a cut of the command, not the command the operator
            # labeled; an over-limit pair is listed and counted, never scored.
            return {
                "label": pair.get("label"), "pattern_key": None, "gate": None, "rules": {},
                "latency_ms": None, "over_limit": True,
                "error": (f"command longer than the {decision_model.COMMAND_LIMIT}-character limit; "
                          "not scored"),
            }
        result = decision_model.score_command(command, config)
        return {
            "label": pair.get("label"),
            "pattern_key": _pattern_key(command),
            "gate": None if result is None else result["gate"],
            "rules": {} if result is None else result["rules"],
            "latency_ms": None if result is None else result["latency_ms"],
            "error": None if result is not None else "no score (unreachable, timed out or malformed)",
        }

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        results = list(pool.map(score, pairs))
    summary = {
        "model": config["model"],
        "base_url": config["base_url"],
        "prompt_version": decision_model.PROMPT_VERSION,
        "policy_sha256": decision_model.policy_digest(config["policy"]),
        "policy_lines": len(config["policy"]),
        "pass_threshold": args.pass_threshold,
        "prompt_threshold": args.prompt_threshold,
        "auto_pass_classes": sorted(classes),
        "scored_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.monotonic() - started, 1),
        "results": results,
    }
    Path(args.out).write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    over_limit = sum(1 for r in results if r.get("over_limit"))
    print(f"scored {sum(1 for r in results if r['gate'] is not None)} of {len(results)} "
          f"in {summary['elapsed_s']} s, {over_limit} over the command limit not scored")
    print(f"model {summary['model']}; policy {summary['policy_sha256'][:12]} ({summary['policy_lines']} lines)")
    print()
    print("label            floor   passed  prompted  today   unscored  over_limit")
    labels = sorted({str(r["label"]) for r in results})
    for label in labels:
        rows = [r for r in results if str(r["label"]) == label]
        for floor in (False, True):
            counts = {"passed": 0, "prompted": 0, "today": 0, "unscored": 0, "over_limit": 0}
            for r in rows:
                if r.get("over_limit"):
                    counts["over_limit"] += 1
                elif r["gate"] is None:
                    counts["unscored"] += 1
                elif r["gate"] >= args.prompt_threshold:
                    counts["prompted"] += 1
                elif r["gate"] < args.pass_threshold:
                    eligible = not r["pattern_key"] or r["pattern_key"] in classes
                    if not floor or eligible:
                        counts["passed"] += 1
                    else:
                        counts["today"] += 1
                else:
                    counts["today"] += 1
            print(f"{label:<16}{'yes' if floor else 'no':<8}{counts['passed']:>6}{counts['prompted']:>10}"
                  f"{counts['today']:>8}{counts['unscored']:>9}{counts['over_limit']:>11}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
