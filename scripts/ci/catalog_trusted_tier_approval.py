#!/usr/bin/env python3
"""Block a PR that puts a plugin-catalog entry at a trusted tier until a named maintainer approves.

``tier: official`` and ``tier: verified`` are a trust claim Hermes shows at install time (and the
only tiers that may set ``default: true``, which installs an entry in every home), so only Nous
may grant them. A PR needs an approval from one of ``APPROVERS`` when it adds an entry at a
trusted tier or changes an existing entry's tier to one; pin bumps and edits of an entry already
at that tier do not. A rename counts as a new entry. An entry that cannot be read is gated (fail
closed); the structural job reports why it is invalid.

The verdict is a commit status (``CONTEXT``) on the PR head, posted by
plugin-catalog-trusted-tier.yml, which runs from the default branch (``pull_request_target`` and
``workflow_run``): everything here reads the PR through the API and never checks out or runs PR
code, so a PR cannot rewrite the gate judging it.

    catalog_trusted_tier_approval.py --pr N
    catalog_trusted_tier_approval.py --head OWNER:BRANCH --sha SHA   # the PR a review landed on

Env: ``GITHUB_REPOSITORY``, ``GH_TOKEN`` (statuses: write), optional ``RUN_URL``.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Any

from ruamel.yaml import YAML, YAMLError

CONTEXT = "Plugin catalog trusted-tier approval"
TRUSTED_TIERS = ("official", "verified")
# Keyed by account id, not login: a login can be renamed and then claimed by someone else.
APPROVERS = {127238744: "teknium1", 274530371: "unsupportedpastels"}
# The review states that set a reviewer's standing verdict; COMMENTED leaves it unchanged, as on GitHub.
_DECISIVE = ("APPROVED", "CHANGES_REQUESTED", "DISMISSED")
_UNREADABLE = "<unreadable>"

# (method, api path, json body) -> (http status, parsed json)
Fetch = Callable[[str, str, dict | None], tuple[int, Any]]


def github_fetch(token: str) -> Fetch:
    def fetch(method: str, path: str, body: dict | None) -> tuple[int, Any]:
        request = urllib.request.Request(
            f"https://api.github.com{path}", method=method,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return 404, None
            raise
    return fetch


def _get(fetch: Fetch, path: str) -> Any:
    status, data = fetch("GET", path, None)
    if status != 200:
        raise RuntimeError(f"GET {path}: HTTP {status}")
    return data


def _pages(fetch: Fetch, path: str) -> list[dict]:
    items: list[dict] = []
    page = 1
    while True:
        batch = _get(fetch, f"{path}{'&' if '?' in path else '?'}per_page=100&page={page}")
        items.extend(batch)
        if len(batch) < 100:
            return items
        page += 1


def _tier(fetch: Fetch, repo: str, path: str, ref: str) -> str | None:
    """The entry's tier at ``ref``; None when the file does not exist there."""
    status, data = fetch("GET", f"/repos/{repo}/contents/{urllib.parse.quote(path)}?ref={ref}", None)
    if status == 404:
        return None
    if status != 200 or not isinstance(data, dict) or data.get("encoding") != "base64":
        return _UNREADABLE
    try:
        entry = YAML(typ="safe").load(base64.b64decode(data["content"]).decode("utf-8"))
    except (YAMLError, UnicodeDecodeError, ValueError):
        return _UNREADABLE
    if not isinstance(entry, dict):
        return _UNREADABLE
    return str(entry.get("tier", "community"))


def _is_entry(path: str) -> bool:
    return (path.startswith("plugin-catalog/") and path.count("/") == 1
            and path.endswith((".yaml", ".yml")) and path != "plugin-catalog/removed.yaml")


def gated_entries(fetch: Fetch, repo: str, pr: dict) -> list[str]:
    """``path: old -> new`` for each entry the PR moves onto a trusted tier."""
    head = pr["head"]["sha"]
    compare = _get(fetch, f"/repos/{repo}/compare/{pr['base']['sha']}...{head}")
    base = compare["merge_base_commit"]["sha"]
    gated = []
    for changed in _pages(fetch, f"/repos/{repo}/pulls/{pr['number']}/files"):
        path = changed["filename"]
        if changed["status"] == "removed" or not _is_entry(path):
            continue
        new = _tier(fetch, repo, path, head)
        old = _tier(fetch, repo, path, base)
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


def verdict(fetch: Fetch, repo: str, pr: dict) -> tuple[str, str]:
    """(commit status state, description) for the PR's current head."""
    gated = gated_entries(fetch, repo, pr)
    for line in gated:
        # Paths are PR-controlled; printed plainly, never inside a workflow command.
        print(f"trusted tier: {line}")
    if not gated:
        return "success", "No catalog entry moves onto the official or verified tier"
    approvers = approved_by(_pages(fetch, f"/repos/{repo}/pulls/{pr['number']}/reviews"))
    if approvers:
        return "success", f"Trusted tier approved by {', '.join(approvers)}"
    names = " or ".join(APPROVERS.values())
    return "failure", f"{len(gated)} entry(s) at official/verified tier need approval from {names}"


def find_pr(fetch: Fetch, repo: str, head: str, sha: str) -> dict | None:
    """The open PR from ``owner:branch`` whose head is ``sha``; None once the head has moved."""
    query = urllib.parse.urlencode({"state": "open", "head": head})
    for pr in _pages(fetch, f"/repos/{repo}/pulls?{query}"):
        if pr["head"]["sha"] == sha:
            return pr
    return None


def main(argv: list[str] | None = None, fetch: Fetch | None = None) -> int:
    parser = argparse.ArgumentParser(description="Post the trusted-tier approval status.")
    parser.add_argument("--pr", type=int)
    parser.add_argument("--head", help="OWNER:BRANCH of the PR head")
    parser.add_argument("--sha", help="the head commit the review was submitted on")
    args = parser.parse_args(argv)
    repo = os.environ["GITHUB_REPOSITORY"]
    fetch = fetch or github_fetch(os.environ["GH_TOKEN"])

    if args.pr is not None:
        pr = _get(fetch, f"/repos/{repo}/pulls/{args.pr}")
    else:
        pr = find_pr(fetch, repo, args.head, args.sha)
        if pr is None:
            print("No open PR has that head any more; the newer head's own run sets the status.")
            return 0
    state, description = verdict(fetch, repo, pr)
    print(f"PR #{pr['number']} @ {pr['head']['sha']}: {state}: {description}")
    status = {"state": state, "context": CONTEXT, "description": description[:140]}
    if os.environ.get("RUN_URL"):
        status["target_url"] = os.environ["RUN_URL"]
    code, _ = fetch("POST", f"/repos/{repo}/statuses/{pr['head']['sha']}", status)
    if code != 201:
        raise RuntimeError(f"posting the commit status: HTTP {code}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
