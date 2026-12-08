#!/usr/bin/env python3
"""Fork check: pinned action SHAs must match the real tag they claim to be.

Lesson learned (hermes-4gent): a pin labelled ``# v7.0.1`` once turned out to
be an untagged main commit. For every ``uses: owner/repo@<40-hex> # <tag>`` in
``.github/workflows``, resolve ``git/refs/tags/<tag>`` (dereferencing annotated
tags) and fail when the commit differs.

Inputs (env): ``GITHUB_TOKEN`` (optional but recommended for rate limits).
Without network access the check fails closed for labelled pins: a wrong pin is
cheaper to catch here than in a supply-chain review.

Exit 0 on pass, 1 on violations or unresolvable tags.
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
API = "https://api.github.com"

PIN_RE = re.compile(
    r"uses:\s*(?P<repo>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)@(?P<sha>[0-9a-f]{40})"
    r"\s*#\s*(?P<tag>v?\d[^\s]*)"
)


def _get(url: str, token: str):
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)  # NOSONAR python:S5144 -- host is the fixed api.github.com constant; owner/repo comes from PIN_RE which only allows [A-Za-z0-9_.-], so no path injection is possible
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def resolve_tag_commit(repo: str, tag: str, token: str) -> str:
    try:
        ref = _get(f"{API}/repos/{repo}/git/refs/tags/{tag}", token)
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
        # Labels are written both as `v1.2.3` and `1.2.3`; try the other form.
        alternate = tag[1:] if tag.startswith("v") else f"v{tag}"
        ref = _get(f"{API}/repos/{repo}/git/refs/tags/{alternate}", token)
    obj = ref["object"]
    while obj.get("type") == "tag":
        obj = _get(obj["url"], token)
    return obj["sha"]


def labelled_pins(root: Path) -> list[tuple[str, str, str, str, str]]:
    pins = []
    for workflow in sorted((root / ".github" / "workflows").glob("*.y*ml")):
        for line_number, line in enumerate(
            workflow.read_text(encoding="utf-8").splitlines(), start=1
        ):
            match = PIN_RE.search(line)
            if match:
                pins.append(
                    (str(workflow.relative_to(root)), str(line_number),
                     match.group("repo"), match.group("sha"), match.group("tag"))
                )
    return pins


def main() -> int:
    token = os.environ.get("GITHUB_TOKEN", "")
    pins = labelled_pins(ROOT)
    if not pins:
        print("ci_verify_action_pins: no sha pins with tag labels found; nothing to verify")
        return 0
    failures = []
    checked = set()
    for path, line_number, repo, sha, tag in pins:
        key = (repo, sha, tag)
        if key in checked:
            continue
        checked.add(key)
        try:
            real = resolve_tag_commit(repo, tag, token)
        except (urllib.error.URLError, KeyError, json.JSONDecodeError) as exc:
            failures.append(f"{path}:{line_number}: cannot resolve {repo}@{tag}: {exc}")
            continue
        if real.lower() != sha.lower():
            failures.append(
                f"{path}:{line_number}: {repo} pinned to {sha[:12]} labelled {tag}, "
                f"but {tag} resolves to {real[:12]}"
            )
    if failures:
        for failure in failures:
            print(f"ci_verify_action_pins: {failure}")
        return 1
    print(f"ci_verify_action_pins: ok ({len(checked)} distinct pins verified)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
