"""The employee approval a preview publish waits for.

The workflow's ``approve`` job names a GitHub environment whose required reviewers are the
people allowed to publish; GitHub pauses the job until one of them approves it.
"""
from __future__ import annotations

from scripts.ci.docker_preview.github import Fetch, get
from scripts.ci.docker_preview.publish import PublishRefused

# The environment the approve job waits in; the workflow writes it literally and a test keeps
# the two equal.
APPROVAL_ENVIRONMENT = "preview-publish-approval"


def require_approval(github: Fetch, repository: str, run_id: int) -> list[str]:
    """The logins that approved publish run ``run_id`` in the approval environment, or
    PublishRefused unless that environment has required reviewers and one of them approved.

    GitHub creates an environment a workflow names with no protection, and then nothing holds
    the job; so the environment is read, not trusted. Any API error raises.
    """
    environment = get(github, f"/repos/{repository}/environments/{APPROVAL_ENVIRONMENT}")
    gates = [rule for rule in environment["protection_rules"]
             if rule["type"] == "required_reviewers" and rule["reviewers"]]
    if not gates:
        raise PublishRefused(f"{APPROVAL_ENVIRONMENT} has no required reviewers, so nothing held this run "
                             "for an approval")
    reviews = get(github, f"/repos/{repository}/actions/runs/{run_id}/approvals")
    approvers = [review["user"]["login"] for review in reviews
                 if review["state"] == "approved"
                 and APPROVAL_ENVIRONMENT in [env["name"] for env in review["environments"]]]
    if not approvers:
        raise PublishRefused(f"nobody approved run {run_id} in {APPROVAL_ENVIRONMENT}")
    return list(dict.fromkeys(approvers))
