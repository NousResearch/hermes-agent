"""``python -m scripts.ci.docker_preview plan --head <sha> --pr <n>``: the preview tag,
install-stamp version and base release of a PR head, as ``key=value`` lines for
``$GITHUB_OUTPUT``.

``python -m scripts.ci.docker_preview cleanup-report --summary <file>``: the preview tags whose
pull request closed 14 or more days ago, printed and appended to ``<file>`` as markdown; exit 1
while any are due.

``python -m scripts.ci.docker_preview approval --run-id <id> --github-output <file>``: fails unless
the approval environment has required reviewers and publish run ``<id>`` was approved in it;
outputs ``approvers``. The other publish steps are ``decide``, ``verify-archive``, ``push``,
``manifest`` and ``comment``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from scripts.ci.docker_preview import publish
from scripts.ci.docker_preview.approval import APPROVAL_ENVIRONMENT, require_approval
from scripts.ci.docker_preview.base import base_release, dev_version_at
from scripts.ci.docker_preview.cleanup import http_get, rate_limited, report
from scripts.ci.docker_preview.github import Fetch, http_fetch
from scripts.ci.docker_preview.tags import render


def _plan(args: argparse.Namespace) -> int:
    base = base_release(args.repo, args.head, args.main_ref)
    tag = render(base, args.pr, args.head)
    version = dev_version_at(args.repo, args.head)
    print(f"tag={tag}")
    print(f"version={version}")
    print(f"base={base}")
    return 0


def _decide(args: argparse.Namespace) -> int:
    run = json.loads(args.event.read_text(encoding="utf-8-sig"))["workflow_run"]
    decision = publish.decide(run, repository=os.environ["GITHUB_REPOSITORY"], github=_github(),
                              hub=http_fetch("https://hub.docker.com"), repo=args.repo, main_ref=args.main_ref)
    print(decision.reason or f"publishing {decision.tag}")
    if decision.notice:
        print(f"::notice title=Preview base changed::{decision.notice}")
    values = {"publish": decision.publish, "comment": decision.comment, "pr": decision.pr,
              "head-sha": decision.head_sha, "tag": decision.tag, "base": decision.base, "version": decision.version}
    _write_outputs(args.github_output, values)
    return 0


def _verify_archive(args: argparse.Namespace) -> int:
    trusted = publish.Trusted(pr=args.pr, head_sha=args.head_sha, tag=args.tag, base=args.base, version=args.version)
    image = publish.verify_archive(args.dir, trusted, args.variant, args.arch, docker=_docker, github=_github(),
                                   repository=os.environ["GITHUB_REPOSITORY"])
    _write_outputs(args.github_output, {"image": image})
    return 0


def _write_outputs(path: Path, values: dict) -> None:
    """``key=value`` lines for ``$GITHUB_OUTPUT``: booleans as true/false, None as empty."""
    def text(value: object) -> str:
        if isinstance(value, bool):
            return str(value).lower()
        return "" if value is None else str(value)
    with path.open("a", encoding="utf-8") as out:
        for key, value in values.items():
            out.write(f"{key}={text(value)}\n")


def _github() -> Fetch:
    return http_fetch(os.environ["GITHUB_API_URL"], os.environ["GH_TOKEN"])


# Loading or pushing a 1-2 GB image takes minutes; a hung docker must not outlive the job.
_DOCKER_TIMEOUT_SECONDS = 30 * 60


def _docker(args: list[str]) -> str:
    return subprocess.run(["docker", *args], check=True, capture_output=True, text=True, encoding="utf-8",
                          timeout=_DOCKER_TIMEOUT_SECONDS).stdout


def _push(args: argparse.Namespace) -> int:
    digest = publish.push(args.tag, args.variant, args.arch, args.image, pr=args.pr, head_sha=args.head_sha,
                          docker=_docker, github=_github(), repository=os.environ["GITHUB_REPOSITORY"])
    args.digest_file.parent.mkdir(parents=True, exist_ok=True)
    args.digest_file.write_text(digest, encoding="utf-8")
    return 0


def _manifest(args: argparse.Namespace) -> int:
    for ref in publish.manifest(args.tag, args.digests, pr=args.pr, head_sha=args.head_sha, docker=_docker,
                                github=_github(), repository=os.environ["GITHUB_REPOSITORY"]):
        print(f"published {ref}")
    return 0


def _comment(args: argparse.Namespace) -> int:
    action = publish.comment(args.tag, pr=args.pr, head_sha=args.head_sha, github=_github(),
                             repository=os.environ["GITHUB_REPOSITORY"], approved_by=args.approved_by)
    print(f"{action} the preview comment on PR #{args.pr}")
    return 0


def _approval(args: argparse.Namespace) -> int:
    approvers = require_approval(_github(), os.environ["GITHUB_REPOSITORY"], args.run_id)
    print(f"approved in {APPROVAL_ENVIRONMENT} by {', '.join(approvers)}")
    _write_outputs(args.github_output, {"approvers": ", ".join(approvers)})
    return 0


def _publish_commands(commands: argparse._SubParsersAction) -> None:
    """The trusted publish workflow's steps (docker-preview-publish.yml)."""
    decide = commands.add_parser("decide", help="whether a finished preview build is published, and as what")
    decide.add_argument("--event", required=True, type=Path, help="the workflow_run event payload")
    decide.add_argument("--github-output", required=True, type=Path, help="the step's $GITHUB_OUTPUT")
    decide.add_argument("--repo", type=Path, default=Path("."), help="main's checkout, with history and tags")
    decide.add_argument("--main-ref", default="origin/main", help="ref the merge-base is taken with")
    decide.set_defaults(run=_decide)

    verify = commands.add_parser("verify-archive", help="load a downloaded archive and check it is the tested image")
    verify.add_argument("--dir", required=True, type=Path, help="where the archive artifact was downloaded")
    for name in ("--tag", "--base", "--version", "--head-sha"):
        verify.add_argument(name, required=True, help="as decide output it")
    verify.add_argument("--pr", required=True, type=int, help="as decide output it")
    verify.add_argument("--variant", required=True, choices=("slim", "desktop"))
    verify.add_argument("--arch", required=True, choices=("amd64", "arm64"))
    verify.add_argument("--github-output", required=True, type=Path, help="the step's $GITHUB_OUTPUT")
    verify.set_defaults(run=_verify_archive)

    push = commands.add_parser("push", help="tag and push one verified image under its single-arch preview name")
    push.add_argument("--tag", required=True, help="the slim preview tag decide rendered")
    push.add_argument("--variant", required=True, choices=("slim", "desktop"))
    push.add_argument("--arch", required=True, choices=("amd64", "arm64"))
    push.add_argument("--image", required=True, help="the verified image Id (sha256:…)")
    push.add_argument("--pr", required=True, type=int, help="pull request number")
    push.add_argument("--head-sha", required=True, help="the PR head commit the image was built from")
    push.add_argument("--digest-file", required=True, type=Path, help="where the pushed digest is written")
    push.set_defaults(run=_push)

    lists = commands.add_parser("manifest", help="write and verify the slim and desktop manifest lists")
    lists.add_argument("--tag", required=True, help="the slim preview tag decide rendered")
    lists.add_argument("--pr", required=True, type=int, help="pull request number")
    lists.add_argument("--head-sha", required=True, help="the PR head commit the images were built from")
    lists.add_argument("--digests", required=True, type=Path, help="the downloaded digest artifacts")
    lists.set_defaults(run=_manifest)

    approval = commands.add_parser("approval", help="check an employee approved this publish run")
    approval.add_argument("--run-id", required=True, type=int, help="this publish run's id")
    approval.add_argument("--github-output", required=True, type=Path, help="the step's $GITHUB_OUTPUT")
    approval.set_defaults(run=_approval)

    sticky = commands.add_parser("comment", help="add the published tags to the PR's preview comment")
    sticky.add_argument("--tag", required=True, help="the slim preview tag decide rendered")
    sticky.add_argument("--pr", required=True, type=int, help="pull request number")
    sticky.add_argument("--head-sha", required=True, help="the PR head commit the images were built from")
    sticky.add_argument("--approved-by", default="", help="who approved this publish, as the approval step output it")
    sticky.set_defaults(run=_comment)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.ci.docker_preview")
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="print the preview tag, stamp version and base release")
    plan.add_argument("--head", required=True, help="PR head commit SHA (40 or 7 hex)")
    plan.add_argument("--pr", required=True, type=int, help="pull request number")
    plan.add_argument("--repo", type=Path, default=Path("."), help="git checkout holding the head and tags")
    plan.add_argument("--main-ref", default="origin/main", help="ref the merge-base is taken with")
    plan.set_defaults(run=_plan)
    _publish_commands(commands)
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
