#!/usr/bin/env python3
"""Block a PR that puts a plugin-catalog entry at a trusted tier until a named maintainer approves.

``tier: official`` and ``tier: verified`` are a trust claim Hermes shows at install time (and the
only tiers that may set ``default: true``, which installs an entry in every home), so only Nous
may grant them. A PR needs an approval from one of ``APPROVERS`` when it adds an entry at a
trusted tier or changes an existing entry's tier to one; pin bumps and edits of an entry already
at that tier do not. A rename counts as a new entry, so renaming a verified file needs the same
approval as adding one.

Runs on the ``pull_request`` / ``pull_request_review`` merge commit: HEAD^1 is the base, HEAD is
what the PR lands. An entry this script cannot read is gated (fail closed); the structural job
reports why it is invalid.

Env: ``GITHUB_REPOSITORY``, ``PR_NUMBER``, ``GH_TOKEN``. Exit 0 = nothing gated or approved,
1 = gated and not approved.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.request

from ruamel.yaml import YAML, YAMLError

TRUSTED_TIERS = ("official", "verified")
# Keyed by account id, not login: a login can be renamed and then claimed by someone else.
APPROVERS = {127238744: "teknium1", 274530371: "unsupportedpastels"}
# The review states that set a reviewer's standing verdict; COMMENTED leaves it unchanged, as on GitHub.
_DECISIVE = ("APPROVED", "CHANGES_REQUESTED", "DISMISSED")
_UNREADABLE = "<unreadable>"
_GIT_SECONDS = 300


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          encoding="utf-8", check=False, timeout=_GIT_SECONDS)


def _tier(rev: str, path: str) -> str | None:
    """The entry's tier at ``rev``; None when the file does not exist there."""
    shown = _git("show", f"{rev}:{path}")
    if shown.returncode != 0:
        return None
    try:
        data = YAML(typ="safe").load(shown.stdout)
    except YAMLError:
        return _UNREADABLE
    if not isinstance(data, dict):
        return _UNREADABLE
    return str(data.get("tier", "community"))


def gated_entries(base: str = "HEAD^1", head: str = "HEAD") -> list[str]:
    """``path: old -> new`` for each entry the PR moves onto a trusted tier."""
    diff = _git("diff", "--name-only", "--no-renames", "--diff-filter=AMT", base, head,
                "--", "plugin-catalog/*.yaml", "plugin-catalog/*.yml")
    if diff.returncode != 0:
        raise RuntimeError(f"git diff {base} {head} failed")
    gated = []
    for path in diff.stdout.split("\n"):
        if not path or path.endswith("/removed.yaml"):
            continue
        new = _tier(head, path)
        old = _tier(base, path)
        if new != old and new in (*TRUSTED_TIERS, _UNREADABLE):
            gated.append(f"{path}: {old or 'new entry'} -> {new}")
    return gated


def approved_by(reviews: list[dict]) -> list[str]:
    """Logins in ``APPROVERS`` whose latest decisive review (API order is oldest first) approves."""
    verdict: dict[int, str] = {}
    for review in reviews:
        user_id = (review.get("user") or {}).get("id")
        if user_id in APPROVERS and review.get("state") in _DECISIVE:
            verdict[user_id] = review["state"]
    return [APPROVERS[user_id] for user_id, state in verdict.items() if state == "APPROVED"]


def fetch_reviews(repo: str, pr: str, token: str) -> list[dict]:
    reviews: list[dict] = []
    page = 1
    while True:
        request = urllib.request.Request(
            f"https://api.github.com/repos/{repo}/pulls/{pr}/reviews?per_page=100&page={page}",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"})
        with urllib.request.urlopen(request, timeout=30) as response:
            batch = json.load(response)
        reviews.extend(batch)
        if len(batch) < 100:
            return reviews
        page += 1


def main() -> int:
    gated = gated_entries()
    if not gated:
        print("No catalog entry moves onto the official or verified tier.")
        return 0
    print("Entries moving onto a trusted tier:")
    for line in gated:
        # Paths are PR-controlled; print them plainly, never inside a workflow command.
        print(f"  {line}")
    reviews = fetch_reviews(os.environ["GITHUB_REPOSITORY"], os.environ["PR_NUMBER"],
                            os.environ["GH_TOKEN"])
    approvers = approved_by(reviews)
    if approvers:
        print(f"Approved by {', '.join(approvers)}.")
        return 0
    names = " or ".join(f"@{login}" for login in APPROVERS.values())
    print(f"::error::official and verified catalog tiers need an approval from {names}; "
          "this check re-runs when a review is submitted")
    return 1


if __name__ == "__main__":
    sys.exit(main())
