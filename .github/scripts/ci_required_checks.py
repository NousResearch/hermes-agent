#!/usr/bin/env python3
"""Fork check: every required status-check context must match a real check run.

Lesson learned (hermes-4gent): required check names must come from
``GET /commits/<sha>/check-runs``, never from review-bot suggestions. A
required name that matches no check run makes the auto-merge gate
unsatisfiable. This script reads the consolidated branch rules for ``main``
and fails if any required context matches no check-run name on the head SHA.

Inputs (env): ``GITHUB_TOKEN`` (required, repo scope), ``GITHUB_REPOSITORY``
(owner/name), ``HEAD_SHA`` (defaults to ``GITHUB_SHA``), ``BRANCH`` (defaults
to ``main``). Without a token or repository the check skips with exit 0 - it is
a PR/CI check, not a local-dev gate.

Exit 0 on pass or skip, 1 on violations.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request

API = "https://api.github.com"


def _get(url: str, token: str):
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def required_contexts(repo: str, branch: str, token: str) -> list[str]:
    rules = _get(f"{API}/repos/{repo}/rules/branches/{branch}", token)
    contexts: list[str] = []
    for rule in rules:
        if rule.get("type") != "required_status_checks":
            continue
        params = rule.get("parameters") or {}
        for check in params.get("required_status_checks", []):
            context = check.get("context")
            if context:
                contexts.append(context)
    return sorted(set(contexts))


def check_run_names(repo: str, sha: str, token: str) -> set[str]:
    names: set[str] = set()
    page = 1
    while True:
        data = _get(
            f"{API}/repos/{repo}/commits/{sha}/check-runs?per_page=100&page={page}",
            token,
        )
        runs = data.get("check_runs", [])
        names.update(run.get("name", "") for run in runs)
        if len(runs) < 100:
            return names
        page += 1


def missing_contexts(contexts: list[str], names: set[str]) -> list[str]:
    return [context for context in contexts if context not in names]


def main() -> int:
    token = os.environ.get("GITHUB_TOKEN", "")
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    if not token or not repo:
        print("ci_required_checks: no GITHUB_TOKEN/GITHUB_REPOSITORY; skipping (not a CI context)")
        return 0
    sha = os.environ.get("HEAD_SHA") or os.environ.get("GITHUB_SHA", "")
    branch = os.environ.get("BRANCH", "main")
    if not sha:
        print("ci_required_checks: no HEAD_SHA/GITHUB_SHA; skipping")
        return 0
    contexts = required_contexts(repo, branch, token)
    names = check_run_names(repo, sha, token)
    missing = missing_contexts(contexts, names)
    if missing:
        for context in missing:
            print(
                f"ci_required_checks: required context '{context}' matches no "
                f"check run on {sha[:12]}; the merge gate cannot pass"
            )
        return 1
    print(f"ci_required_checks: ok ({len(contexts)} required contexts all have check runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
