"""docker-preview-cleanup.yml: a daily, read-only report of the preview tags due for deletion.

It holds no secret and no environment: Docker Hub is read anonymously, the job token only reads
pull requests, and deletion is done by hand.
"""
import re
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from tests.ci._gha_expr import condition

ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = ROOT / ".github" / "workflows" / "docker-preview-cleanup.yml"
ACTIONLINT = ROOT / ".github" / "actionlint.yaml"


def _load(path):
    return YAML(typ="safe").load(path.read_text(encoding="utf-8"))


def _strings(node):
    if isinstance(node, dict):
        for key, value in node.items():
            yield str(key)
            yield from _strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _strings(value)
    elif isinstance(node, str):
        yield node


def _steps(workflow):
    return [step for job in workflow["jobs"].values() for step in job.get("steps", [])]


def test_cleanup_needs_no_secrets():
    workflow = _load(WORKFLOW)
    jobs = workflow["jobs"]

    assert [name for name, job in jobs.items() if "environment" in job] == []
    assert [text for text in _strings(workflow) if re.search(r"\bsecrets\b", text)] == []
    assert workflow.get("permissions") == {"contents": "read", "pull-requests": "read"}
    assert [name for name, job in jobs.items() if "permissions" in job] == []
    assert [step["env"]["GH_TOKEN"] for step in _steps(workflow) if "GH_TOKEN" in step.get("env", {})] == [
        "${{ github.token }}"]


def test_cleanup_runs_daily_and_on_dispatch():
    triggers = _load(WORKFLOW)["on"]

    assert set(triggers) == {"schedule", "workflow_dispatch"}
    assert [re.fullmatch(r"[0-9]{1,2} [0-9]{1,2} \* \* \*", entry["cron"]) is not None
            for entry in triggers["schedule"]] == [True]


@pytest.mark.parametrize(("repository", "runs"), [("NousResearch/hermes-agent", True), ("someone/hermes-agent", False)])
def test_cleanup_runs_only_on_the_upstream_repository(repository, runs):
    jobs = _load(WORKFLOW)["jobs"]

    assert [condition(job.get("if"), {"github": {"repository": repository}}) for job in jobs.values()] == [runs]


def test_cleanup_step_runs_the_report_cli():
    runs = [step["run"].strip() for step in _steps(_load(WORKFLOW)) if "run" in step]

    assert runs == ['python3 -m scripts.ci.docker_preview cleanup-report --summary "$GITHUB_STEP_SUMMARY"']


def test_cleanup_runs_on_a_known_runner_with_pinned_actions():
    workflow = _load(WORKFLOW)
    labels = _load(ACTIONLINT)["self-hosted-runner"]["labels"]

    assert [job["runs-on"] in labels for job in workflow["jobs"].values()] == [True]
    assert [isinstance(job.get("timeout-minutes"), int) for job in workflow["jobs"].values()] == [True]
    uses = [step["uses"] for step in _steps(workflow) if "uses" in step]
    assert [use for use in uses if not re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", use)] == []


def test_checkout_does_not_keep_the_job_token():
    # The job only reads; no later step needs git credentials on disk.
    checkouts = [step for step in _steps(_load(WORKFLOW)) if "/checkout@" in step.get("uses", "")]

    assert [step.get("with", {}).get("persist-credentials") for step in checkouts] == [False]


def test_report_runs_queue_instead_of_overlapping():
    # A dispatch during the daily run waits for it; neither is cancelled.
    assert _load(WORKFLOW).get("concurrency") == {"group": "docker-preview-cleanup", "cancel-in-progress": False}
