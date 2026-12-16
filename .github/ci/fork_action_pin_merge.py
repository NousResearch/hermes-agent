"""Auto-merge verified linter pins on kwonye's fork only, never upstream."""

import base64
import json
import os
import re
import urllib.request
from pathlib import Path

from fork_action_pin_policy import LINT_WORKFLOW, permitted_linter_change

REPO = "kwonye/hermes-agent"
CI_ID = 456767375
CI_PATH = ".github/workflows/fork-action-pin-ci.yml"
CI_JOB = "verify-lint / Lint Dockerfile (hadolint)"
EXPECTED = {
    "Lint Dockerfile (hadolint)",
    "Lint Dockerfile (hadolint, sandbox desktop image)",
    "Lint shell scripts (shellcheck)",
}


def bot(user: dict | None) -> bool:
    return bool(user and user["id"] == 49699333 and user["login"] == "dependabot[bot]")


def github(path: str, data: dict | None = None):
    body = json.dumps(data).encode() if data is not None else None
    request = urllib.request.Request(
        f"https://api.github.com/repos/{REPO}/{path}",
        data=body,
        method="PUT" if body is not None else "GET",
        headers={
            "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.load(response)


def eligible_link(run: dict) -> tuple[int, str, str] | None:
    if (run["workflow_id"] != CI_ID or run["path"] != CI_PATH or run["event"] != "pull_request"
            or run["conclusion"] != "success" or not bot(run["actor"]) or len(run["pull_requests"]) != 1):
        return None
    link = run["pull_requests"][0]
    head, base = link["head"]["sha"], link["base"]["sha"]
    if head != run["head_sha"] or not all(re.fullmatch(r"[0-9a-f]{40}", oid) for oid in (head, base)):
        return None
    return int(link["number"]), head, base


def eligible_pr(pr: dict, branch: str, head: str, base: str) -> bool:
    return (
        bot(pr["user"]) and pr["state"] == "open" and not pr["draft"]
        and pr["commits"] == pr["changed_files"] == 1 and pr["base"]["ref"] == "main"
        and pr["base"]["sha"] == base and pr["head"]["sha"] == head
        and pr["head"]["ref"] == branch and branch.startswith("dependabot/github_actions/")
        and all((pr[side]["repo"] or {}).get("full_name") == REPO for side in ("head", "base"))
        and not any(label["name"].lower() in {"do-not-merge", "no-automerge"} for label in pr["labels"])
    )


def signed_bot_commit(commit: dict, head: str, base: str) -> bool:
    return (
        commit["sha"] == head and bot(commit["author"])
        and (commit["committer"] or {}).get("login") == "web-flow"
        and commit["commit"]["verification"]["verified"]
        and [parent["sha"] for parent in commit["parents"]] == [base]
    )


def workflow_text(request, commit: str) -> str:
    contents = request(f"contents/{LINT_WORKFLOW}?ref={commit}")
    if contents["type"] != "file" or contents["encoding"] != "base64" or contents["size"] > 8192:
        raise ValueError("unexpected linter workflow type")
    return base64.b64decode(contents["content"]).decode()


def passed(run: dict, head: str, request) -> bool:
    jobs = request(f"actions/runs/{int(run['id'])}/attempts/{int(run['run_attempt'])}/jobs")
    if jobs["total_count"] != 1 or len(jobs["jobs"]) != 1:
        return False
    job = jobs["jobs"][0]
    return (
        job["name"] == CI_JOB and job["conclusion"] == "success" and job["head_sha"] == head
        and EXPECTED <= {step["name"] for step in job["steps"] if step["conclusion"] == "success"}
    )


def merge(run: dict, request=github) -> str:
    link = eligible_link(run)
    if link is None:
        return "Skipped: not an exact successful Dependabot PR CI run."
    number, head, base = link
    pr_path = f"pulls/{number}"
    branch = run["head_branch"]
    if not eligible_pr(request(pr_path), branch, head, base):
        return "Skipped: PR identity, content scope or revision changed."
    files = request(f"{pr_path}/files")
    if len(files) != 1 or files[0]["filename"] != LINT_WORKFLOW or files[0]["status"] != "modified":
        return "Skipped: only pin substitutions in Docker lint are eligible."
    commits = request(f"{pr_path}/commits")
    if len(commits) != 1 or not signed_bot_commit(commits[0], head, base):
        return "Skipped: expected a single verified Dependabot commit on the tested base."
    if not permitted_linter_change(workflow_text(request, base), workflow_text(request, head)):
        return "Skipped: diff exceeds allowed linter SHA and version replacements."
    if not passed(run, head, request):
        return "Skipped: expected hadolint and shellcheck steps did not all pass."
    reviews = request(f"{pr_path}/reviews?per_page=100")
    if len(reviews) == 100 or any(review["state"] == "CHANGES_REQUESTED" for review in reviews):
        return "Skipped: a human review needs resolving."
    if request("branches/main")["commit"]["sha"] != base or not eligible_pr(request(pr_path), branch, head, base):
        return "Skipped: base or PR moved after verification."
    # GitHub must still accept the expected head; never bypass review or branch rules.
    result = request(f"{pr_path}/merge", {"merge_method": "squash", "sha": head})
    if not result.get("merged"):
        raise RuntimeError("GitHub declined the merge.")
    return f"Merged checked Dependabot PR #{number} into the user's fork."


if __name__ == "__main__":
    if os.environ["GITHUB_REPOSITORY"] != REPO:
        raise SystemExit("This workflow is only for the user's Hermes fork.")
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    print(merge(event["workflow_run"]))
