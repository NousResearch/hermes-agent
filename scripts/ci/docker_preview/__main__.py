"""``python -m scripts.ci.docker_preview plan --head <sha> --pr <n>``: the preview tag,
install-stamp version and base release of a PR head, as ``key=value`` lines for
``$GITHUB_OUTPUT``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from scripts.ci.docker_preview.base import base_release, dev_version_at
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
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
