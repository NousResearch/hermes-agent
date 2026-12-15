"""Repository merge policy and platform auto-merge for one PR.

The only remote writes are ``enablePullRequestAutoMerge`` (head pinned with
``expectedHeadOid``) and ``disablePullRequestAutoMerge``, each followed by a read-back.
Every write names the repository the user confirmed; a checkout that now points at
another repository is refused before any write, as is a PR GitHub would not queue.
"""

from __future__ import annotations

from hermes_cli.pr_automation.gh_graphql import gh_graphql, git_unusable, repo_slug

MERGE_METHODS = ("MERGE", "REBASE", "SQUASH")

_POLICY_QUERY = """query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    nameWithOwner autoMergeAllowed mergeCommitAllowed squashMergeAllowed rebaseMergeAllowed
    pullRequest(number: $number) {
      id number url state isDraft headRefOid baseRefName mergeStateStatus
      viewerCanEnableAutoMerge viewerCanDisableAutoMerge
      autoMergeRequest { mergeMethod enabledBy { login } }
    }
  }
}"""

_QUEUE_QUERY = """query($owner: String!, $name: String!, $branch: String!) {
  repository(owner: $owner, name: $name) { mergeQueue(branch: $branch) { id } }
}"""

_ENABLE_MUTATION = """mutation($id: ID!, $method: PullRequestMergeMethod!, $head: GitObjectID!) {
  enablePullRequestAutoMerge(input: { pullRequestId: $id, mergeMethod: $method, expectedHeadOid: $head }) {
    clientMutationId
  }
}"""

_DISABLE_MUTATION = """mutation($id: ID!) {
  disablePullRequestAutoMerge(input: { pullRequestId: $id }) { clientMutationId }
}"""

NOT_READY_POLICY = {"ghReady": False, "pr": None, "repo": None}


def _policy_payload(repo: dict, pr: dict, queue: dict | None, number: int, slug: dict) -> dict:
    auto = pr.get("autoMergeRequest")
    methods = [m for m, key in (("SQUASH", "squashMergeAllowed"), ("MERGE", "mergeCommitAllowed"),
                                ("REBASE", "rebaseMergeAllowed")) if repo.get(key)]
    return {
        "ghReady": True,
        "pr": {
            "autoMerge": ({"enabledBy": str((auto.get("enabledBy") or {}).get("login") or ""),
                           "method": auto.get("mergeMethod")} if auto else None),
            "baseRef": str(pr.get("baseRefName") or ""),
            "canDisable": bool(pr.get("viewerCanDisableAutoMerge")),
            "canEnable": bool(pr.get("viewerCanEnableAutoMerge")),
            "headSha": str(pr.get("headRefOid") or ""),
            "isDraft": bool(pr.get("isDraft")),
            "mergeState": str(pr.get("mergeStateStatus") or ""),
            "number": int(pr.get("number") or number),
            "state": str(pr.get("state") or ""),
            "url": str(pr.get("url") or ""),
        },
        "repo": {
            "autoMergeAllowed": bool(repo.get("autoMergeAllowed")),
            "mergeQueue": bool((((queue or {}).get("repository") or {}).get("mergeQueue") or {}).get("id")),
            "methods": methods,
            "nameWithOwner": str(repo.get("nameWithOwner") or f"{slug['owner']}/{slug['name']}"),
        },
    }


def _read_merge_policy(cwd: str, number: int) -> tuple[str, dict]:
    slug = repo_slug(cwd)
    if not slug:
        return "", NOT_READY_POLICY
    data, _err = gh_graphql(cwd, _POLICY_QUERY, {**slug, "number": int(number)})
    repo = (data or {}).get("repository") or {}
    pr = repo.get("pullRequest")
    if not pr:
        return "", NOT_READY_POLICY
    # A merge queue may rebuild the PR and pick its own method; the confirm step names it.
    queue, _qerr = gh_graphql(cwd, _QUEUE_QUERY, {**slug, "branch": str(pr.get("baseRefName") or "")})
    return str(pr.get("id") or ""), _policy_payload(repo, pr, queue, number, slug)


def review_merge_policy(cwd: str, number: int) -> dict:
    """Repository merge policy plus the PR's auto-merge state. Reads only."""
    if not number or git_unusable(cwd):
        return NOT_READY_POLICY
    return _read_merge_policy(cwd, number)[1]


def _wrong_repo(policy: dict, expected_repo: str) -> bool:
    actual = str((policy.get("repo") or {}).get("nameWithOwner") or "")
    return not expected_repo or actual.lower() != expected_repo.lower()


def auto_merge_refusal(policy: dict, method: str, head_sha: str, expected_repo: str) -> str | None:
    """Why GitHub would refuse to queue this PR, checked before any write."""
    pr, repo = policy.get("pr"), policy.get("repo")
    if not policy.get("ghReady") or not pr or not repo:
        return "GitHub did not return this pull request"
    if _wrong_repo(policy, expected_repo):
        return "this checkout no longer points at the repository you confirmed"
    if not repo["autoMergeAllowed"]:
        return "this repository does not allow auto-merge"
    if pr["state"] != "OPEN":
        return f"the pull request is {pr['state'].lower()}"
    if pr["headSha"] != head_sha:
        return "the pull request head moved since you confirmed"
    if method not in repo["methods"]:
        return f"this repository does not allow {method.lower()} merges"
    if not pr["canEnable"]:
        return "GitHub will not queue this pull request (it can already merge, or you lack permission)"
    return None


def review_set_auto_merge(cwd: str, number: int, enable: bool, head_sha: str = "", method: str = "SQUASH",
                          repo: str = "") -> dict:
    """Enable or cancel platform auto-merge on ``repo``#``number``; returns the policy read back
    after the write. ``repo`` is the repository the user confirmed and is required."""
    if git_unusable(cwd):
        raise RuntimeError("git is not available")
    pr_id, policy = _read_merge_policy(cwd, number)
    if enable:
        refusal = auto_merge_refusal(policy, method if method in MERGE_METHODS else "", head_sha, repo)
        if refusal:
            raise RuntimeError(f"Auto-merge not requested: {refusal}")
        _data, error = gh_graphql(cwd, _ENABLE_MUTATION, {"id": pr_id, "method": method, "head": head_sha})
        if error:
            raise RuntimeError(f"Auto-merge not requested: {error}")
    else:
        if not policy.get("ghReady") or _wrong_repo(policy, repo):
            raise RuntimeError("Auto-merge not cancelled: this checkout no longer points at the repository "
                               "you confirmed")
        if not (policy.get("pr") or {}).get("autoMerge"):
            return policy
        _data, error = gh_graphql(cwd, _DISABLE_MUTATION, {"id": pr_id})
        if error:
            raise RuntimeError(f"Auto-merge not cancelled: {error}")
    return _read_merge_policy(cwd, number)[1]
