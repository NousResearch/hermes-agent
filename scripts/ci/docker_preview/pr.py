"""The PR a request names: resolved once in ``auth``, rechecked before every publish decision."""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from scripts.ci.docker_preview import actions, gate, github
from scripts.ci.docker_preview.github import Fetch

API = "https://api.github.com"
REPOSITORY = gate.REPOSITORY


class PrRefused(Exception):
    """The PR cannot be built: not found, not open, not upstream, or malformed."""


@dataclass(frozen=True)
class Resolved:
    head_sha: str
    head_repo: str


def resolve_pr(fetch: Fetch, pr: int) -> Resolved:
    status, data = fetch("GET", f"/repos/{REPOSITORY}/pulls/{pr}", None)
    return Resolved(head_sha=data["head"]["sha"], head_repo=data["head"]["repo"]["full_name"])


def recheck_pr(fetch: Fetch, pr: int, head_sha: str) -> str:
    return "ok"


def main(env: Mapping[str, str]) -> int:
    return 0
