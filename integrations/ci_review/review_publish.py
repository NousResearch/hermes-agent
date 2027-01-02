#!/usr/bin/env python3
"""Trusted publisher: verify a review report and upsert the one review comment (stdlib only).

Runs in a separate job that holds the write token and never checks out or runs the reviewed code.
The report is untrusted input: it is re-validated, bound to the expected repository, change number
and head commit, and checked against a fresh read of the pull/merge request before anything is
written. ``prior`` is the read-only half the review job uses to learn the earlier findings.

Exit codes: 0 published or deliberately skipped, 2 report rejected, 5 forge API failure.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from forges import FORGES, ForgeError
from review_core import ReportError, decode_state, publish, validate_report


def _forge(args):
    token = os.environ.get(args.token_env, "")
    if not token:
        raise ForgeError(f"{args.token_env} is empty")
    return FORGES[args.forge](args.api_url, args.repo, args.number, token, args.trusted_author)


def cmd_prior(args) -> int:
    _id, body = _forge(args).find_comment()
    state = decode_state(body) if body else None
    Path(args.out).write_text(json.dumps(state), encoding="utf-8")
    print(f"prior review: {(state or {}).get('reviewed_sha') or 'none'}")
    return 0


def _bound_report(args) -> dict:
    report = validate_report(json.loads(Path(args.report).read_text(encoding="utf-8-sig")))
    # Without --number (GitHub fork runs carry no PR list) the report's number is only a hint: the
    # forge read below must still show that PR open at exactly the head the triggering run built.
    args.number = args.number or report["number"]
    expected = {"repo": args.repo, "number": args.number, "head_sha": args.expected_head}
    for key, value in expected.items():
        if report[key] != value:
            raise ReportError(f"report {key}={report[key]!r} does not match the triggering run ({value!r})")
    # The link in the comment comes from the publisher's own context, never from the report.
    return {**report, "run_url": args.run_url}


def cmd_publish(args) -> int:
    try:
        report = _bound_report(args)
    except (ReportError, ValueError, OSError) as exc:
        print(f"hermes review publish: rejected report: {exc}", file=sys.stderr)
        return 2
    if report["status"] == "skipped":
        print(f"hermes review publish: skipped ({report['error']})")
        return 0
    result = publish(_forge(args), report, allow_forks=args.allow_forks, dry_run=args.dry_run)
    print(f"hermes review publish: {result.action} {result.mode} {result.reason}".rstrip())
    if args.dry_run and result.body:
        print(result.body)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=("prior", "publish"))
    p.add_argument("--forge", choices=sorted(FORGES), default="github")
    p.add_argument("--api-url", required=True)
    p.add_argument("--repo", required=True, help="owner/name (GitHub) or project path (GitLab)")
    p.add_argument("--number", type=int, default=0, help="pull/merge request number (publish: defaults to the report's)")
    p.add_argument("--token-env", default="GITHUB_TOKEN", help="env var holding the API token")
    p.add_argument("--trusted-author", default="", help="login whose marker comment holds the state")
    p.add_argument("--report", help="report.json from the review job (publish)")
    p.add_argument("--expected-head", help="head commit the triggering run reviewed (publish)")
    p.add_argument("--allow-forks", action="store_true")
    p.add_argument("--run-url", default="", help="link to the review run, from the trusted context (publish)")
    p.add_argument("--dry-run", action="store_true", help="read and verify everything, print the comment, write nothing")
    p.add_argument("--out", help="where to write the prior state (prior)")
    args = p.parse_args(argv)
    if args.forge == "github" and not args.trusted_author:
        p.error("--trusted-author is required for GitHub")
    if args.command == "publish" and not (args.report and args.expected_head):
        p.error("publish needs --report and --expected-head")
    if args.command == "prior" and not (args.out and args.number):
        p.error("prior needs --out and --number")
    try:
        return cmd_prior(args) if args.command == "prior" else cmd_publish(args)
    except ForgeError as exc:
        print(f"hermes review publish: {exc}", file=sys.stderr)
        return 5


if __name__ == "__main__":
    sys.exit(main())
