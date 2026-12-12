"""The PR a request names: resolved once in ``auth``, rechecked before every publish decision.

``resolve_pr`` reads the PR: it must be open, its base the upstream repository and its head an
exact 40-hex SHA in a named repository (a fork or upstream). ``bind`` then fixes the head: only
the commit the member named in the comment, and only while it is that head, so a push between
the member's review and this read builds nothing. The PR title, body and branch names are never
read into outputs or logs.

A member whose comment named no commit in the accepted form (``malformed``) or a commit that is
not the head (``not-head``) gets ``refusal`` and ``current-head`` as outputs, and the step fails,
so nothing is built; ``notify`` replies with the head. This step runs only after membership
passed, so a non-member's comment never gets those outputs.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from scripts.ci.docker_preview import actions, gate, github
from scripts.ci.docker_preview.github import Fetch

API = "https://api.github.com"
REPOSITORY = gate.REPOSITORY
SHA_PATTERN = re.compile(r"[0-9a-f]{40}")
PR_PATTERN = re.compile(r"[1-9][0-9]{0,6}")
# owner/name as GitHub allows them; anything else (a newline, a missing owner) is refused.
REPO_NAME_PATTERN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}/[A-Za-z0-9._-]{1,100}")


class PrRefused(Exception):
    """The PR cannot be built: not found, not open, not upstream, or malformed."""


class Unbound(Exception):
    """The comment named no commit (``malformed``) or not the PR's head (``not-head``); ``head``
    is the PR's head now."""

    def __init__(self, kind: str, head: str):
        super().__init__(kind)
        self.kind = kind
        self.head = head


@dataclass(frozen=True)
class Resolved:
    head_sha: str
    head_repo: str


def _pull(fetch: Fetch, pr: int) -> dict:
    status, data = fetch("GET", f"/repos/{REPOSITORY}/pulls/{pr}", None)
    if status != 200 or not isinstance(data, dict):
        raise PrRefused(f"PR #{pr} could not be read (HTTP {status})")
    if not gate.positive_int(data.get("number")) or data["number"] != pr:
        raise PrRefused(f"GitHub answered for another PR than #{pr}")
    return data


def _field(data: dict, *keys: str) -> object:
    value: object = data
    for key in keys:
        value = value.get(key) if isinstance(value, dict) else None
    return value


def resolve_pr(fetch: Fetch, pr: int) -> Resolved:
    """The open PR ``pr``'s exact head, or ``PrRefused``."""
    try:
        data = _pull(fetch, pr)
    except github.FetchError as error:
        raise PrRefused(f"PR #{pr} could not be read ({error})") from None
    if data.get("state") != "open":
        raise PrRefused(f"PR #{pr} is not open")
    if _field(data, "base", "repo", "full_name") != REPOSITORY:
        raise PrRefused(f"PR #{pr} does not target {REPOSITORY}")
    head_sha = _field(data, "head", "sha")
    if not isinstance(head_sha, str) or SHA_PATTERN.fullmatch(head_sha) is None:
        raise PrRefused(f"PR #{pr}'s head is not a full commit SHA")
    head_repo = _field(data, "head", "repo", "full_name")
    if not isinstance(head_repo, str) or REPO_NAME_PATTERN.fullmatch(head_repo) is None:
        raise PrRefused(f"PR #{pr}'s head repository is not available")
    return Resolved(head_sha=head_sha, head_repo=head_repo)


def bind(resolved: Resolved, commit: str) -> Resolved:
    """``resolved`` when ``commit``, the one the member named, is exactly its head; else ``Unbound``."""
    if SHA_PATTERN.fullmatch(commit) is None:
        raise Unbound("malformed", resolved.head_sha)
    if commit != resolved.head_sha:
        raise Unbound("not-head", resolved.head_sha)
    return resolved


def recheck_pr(fetch: Fetch, pr: int, head_sha: str) -> str:
    """``ok`` while PR ``pr`` is open at ``head_sha``; else ``closed``, ``stale-head`` or ``error``."""
    try:
        data = _pull(fetch, pr)
    except (PrRefused, github.FetchError):
        return "error"
    if data.get("state") != "open":
        return "closed"
    if _field(data, "head", "sha") != head_sha:
        return "stale-head"
    return "ok"


def main(env: Mapping[str, str]) -> int:
    value = env.get("PR", "")
    if PR_PATTERN.fullmatch(value) is None:
        actions.annotate("error", "Preview PR not resolved", "the PR number is not valid")
        return 1
    number = int(value)
    # gate outputs a full SHA or nothing; anything else is a broken contract, not a member's typo.
    commit = env.get("COMMIT", "")
    if commit and SHA_PATTERN.fullmatch(commit) is None:
        actions.annotate("error", "Preview PR not resolved", "the requested commit is not a full commit SHA")
        return 1
    try:
        resolved = bind(resolve_pr(github.http_fetch(API, env.get("GH_TOKEN")), number), commit)
    except PrRefused as refused:
        actions.annotate("error", "Preview PR not resolved", str(refused))
        return 1
    except Unbound as unbound:
        actions.write_outputs(env, {"refusal": unbound.kind, "current-head": unbound.head})
        reason = ("the comment did not name a commit as /preview and its full SHA" if unbound.kind == "malformed"
                  else "the commit in the comment is not the PR's current head")
        actions.annotate("error", "Preview request refused", f"{reason}; PR #{number} head is {unbound.head}")
        return 1
    actions.write_outputs(env, {"head-sha": resolved.head_sha, "head-repo": resolved.head_repo})
    print(f"PR #{number} head {resolved.head_sha} in {resolved.head_repo}")
    return 0
