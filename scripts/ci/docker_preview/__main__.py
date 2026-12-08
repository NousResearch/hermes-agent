"""``python -m scripts.ci.docker_preview plan --head <sha> --pr <n>``: the preview tag,
install-stamp version and base release of a PR head, as ``key=value`` lines for
``$GITHUB_OUTPUT``.

``python -m scripts.ci.docker_preview cleanup-report --summary <file>``: the preview tags whose
pull request closed 14 or more days ago, printed and appended to ``<file>`` as markdown; exit 1
while any are due.
"""
from __future__ import annotations

import argparse
import os
import time
from datetime import UTC, datetime
from pathlib import Path

from scripts.ci.docker_preview.base import base_release, dev_version_at
from scripts.ci.docker_preview.cleanup import http_get, rate_limited, report
from scripts.ci.docker_preview.tags import render


def _plan(args: argparse.Namespace) -> int:
    base = base_release(args.repo, args.head, args.main_ref)
    tag = render(base, args.pr, args.head)
    version = dev_version_at(args.repo, args.head)
    print(f"tag={tag}")
    print(f"version={version}")
    print(f"base={base}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.ci.docker_preview")
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="print the preview tag, stamp version and base release")
    plan.add_argument("--head", required=True, help="PR head commit SHA (40 or 7 hex)")
    plan.add_argument("--pr", required=True, type=int, help="pull request number")
    plan.add_argument("--repo", type=Path, default=Path("."), help="git checkout holding the head and tags")
    plan.add_argument("--main-ref", default="origin/main", help="ref the merge-base is taken with")
    plan.set_defaults(run=_plan)
    _add_cleanup_report(commands)
    args = parser.parse_args(argv)
    return args.run(args)


# cleanup-report: the preview tags whose pull request closed 14 or more days ago.


def _cleanup_report(args: argparse.Namespace) -> int:
    # Docker Hub is read anonymously; the GitHub token only reads pull requests.
    github = http_get({"Authorization": f"Bearer {os.environ['GH_TOKEN']}", "Accept": "application/vnd.github+json"})
    hub = http_get({})
    summary, exit_code = report(rate_limited(hub, time.sleep, time.time), rate_limited(github, time.sleep, time.time),
                                datetime.now(UTC))
    print(summary)
    with args.summary.open("a", encoding="utf-8") as out:
        out.write(summary)
    return exit_code


def _add_cleanup_report(commands: argparse._SubParsersAction) -> None:
    cleanup_report = commands.add_parser(
        "cleanup-report", help="list the preview tags due for deletion; exit 1 while any are due "
        "(env GH_TOKEN reads the pull requests)")
    cleanup_report.add_argument("--summary", type=Path, required=True,
                                help="file the markdown report is appended to ($GITHUB_STEP_SUMMARY)")
    cleanup_report.set_defaults(run=_cleanup_report)


if __name__ == "__main__":
    raise SystemExit(main())
