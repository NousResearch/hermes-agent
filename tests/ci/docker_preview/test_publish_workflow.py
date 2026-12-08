"""The preview publish workflow runs only from main on a finished preview build, keeps the
Docker Hub secrets in the two jobs that push, and never lets a no-op run displace a publish.

The real ``docker-preview-publish.yml`` is loaded and its expressions are evaluated with the
repository's Actions-expression evaluator.
"""
import re
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from scripts.ci.docker_preview.approval import APPROVAL_ENVIRONMENT
from scripts.ci.docker_preview.publish import PUBLISH_ENVIRONMENT
from tests.ci import _gha_expr as gha
from tests.ci.workflow_steps import is_checkout

ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = ROOT / ".github/workflows"
REPOSITORY = "NousResearch/hermes-agent"
RUN_ID = 4242


def load(name):
    return YAML(typ="safe").load((WORKFLOWS / name).read_text(encoding="utf-8"))


def workflow():
    return load("docker-preview-publish.yml")


def jobs():
    return workflow()["jobs"]


def context(conclusion="success", *, branch="feature", head_repo=REPOSITORY, event="pull_request", run_id=1,
            needs=None):
    """The ``github`` context of a run this workflow_run started."""
    run = {"id": RUN_ID, "event": event, "conclusion": conclusion, "head_branch": branch,
           "head_repository": {"full_name": head_repo}, "head_sha": "1a2b3c4" + "0" * 33,
           "pull_requests": [{"number": 1234}]}
    ctx = {"github": {"event_name": "workflow_run", "repository": REPOSITORY, "run_id": run_id,
                      "token": "ghs_token", "event": {"workflow_run": run, "repository": {"default_branch": "main"}}},
           "runner": {"temp": "/runner/temp"}, "matrix": {"variant": "slim", "arch": "amd64"}}
    if needs is not None:
        ctx["needs"] = needs
    return ctx


def steps_of(job):
    return job.get("steps") or []


def text(value):
    """Every string inside a step or job value, for reference checks."""
    if isinstance(value, dict):
        return " ".join(text(item) for item in value.values())
    if isinstance(value, list):
        return " ".join(text(item) for item in value)
    return str(value)


def test_runs_only_when_a_preview_build_finishes():
    assert workflow()["on"] == {"workflow_run": {"workflows": ["Docker preview image"], "types": ["completed"]}}
    # The name it waits for is the build workflow's own.
    assert load("docker-preview.yml")["name"] == "Docker preview image"


def test_secrets_only_in_environment_jobs_from_main():
    wf = workflow()
    # Nothing by default: each job asks for what it needs.
    assert wf.get("permissions") == {}
    with_secrets = {name for name, job in wf["jobs"].items() if "secrets." in text(job)}
    with_environment = {name: job["environment"] for name, job in wf["jobs"].items() if "environment" in job}
    assert with_secrets == {"push", "manifest"}
    assert with_environment == {"approve": APPROVAL_ENVIRONMENT, "push": PUBLISH_ENVIRONMENT,
                                "manifest": PUBLISH_ENVIRONMENT}
    for name, job in wf["jobs"].items():
        assert isinstance(job.get("permissions"), dict), name
        assert all(value in ("read", "none") for key, value in job["permissions"].items()
                   if key != "pull-requests" or name != "comment"), name


def test_the_publish_environment_is_the_release_publish_one():
    # Q1: the preview publish reuses docker.yml's environment and its two secrets.
    docker = load("docker.yml")
    assert PUBLISH_ENVIRONMENT == docker["jobs"]["release-publish"]["environment"]


def test_every_checkout_is_mains_without_a_stored_token():
    checkouts = [step for job in jobs().values() for step in steps_of(job) if is_checkout(step)]
    assert len(checkouts) == len(jobs())
    for step in checkouts:
        options = step.get("with") or {}
        assert gha.render(options.get("ref"), context()) == "main"
        assert options.get("persist-credentials") is False


def test_archives_come_only_from_the_triggering_run_into_runner_temp():
    downloads = [step for step in steps_of(jobs()["push"]) if str(step.get("uses", "")).startswith(
        "actions/download-artifact@")]
    assert len(downloads) == 1
    options = {key: gha.render(value, {**context(), "needs": {"decide": {"outputs": {"tag": "v0.23.3-pr1234-1a2b3c4"}}}})
               for key, value in downloads[0]["with"].items()}
    assert options == {"name": "docker-test-image-slim-amd64-v0.23.3-pr1234-1a2b3c4", "run-id": RUN_ID,
                       "github-token": "ghs_token", "path": "/runner/temp/preview"}


def test_the_comment_job_has_no_environment_and_writes_only_pull_requests():
    job = jobs()["comment"]
    assert "environment" not in job
    assert {key for key, value in (job.get("permissions") or {}).items() if value == "write"} == {"pull-requests"}
    assert "secrets." not in text(job)


def test_nothing_pushes_outside_the_guarded_cli():
    for name, job in jobs().items():
        for step in steps_of(job):
            script = step.get("run", "")
            assert not re.search(r"docker\s+(push|tag)|imagetools\s+create", script), (name, script)
            # No expression is expanded into a script: values reach scripts through env only.
            assert "${{" not in script, (name, script)


def test_privileged_jobs_use_no_cache():
    for name, job in jobs().items():
        for step in steps_of(job):
            uses = str(step.get("uses", ""))
            assert not uses.startswith(("actions/cache", "useblacksmith/setup-docker-builder")), (name, uses)
            assert "cache" not in " ".join(step.get("with") or {}), (name, step)


def test_actions_are_pinned_and_runners_declared():
    labels = set(YAML(typ="safe").load((ROOT / ".github/actionlint.yaml").read_text())["self-hosted-runner"]["labels"])
    for name, job in jobs().items():
        assert job["runs-on"] in labels, name
        for step in steps_of(job):
            if "uses" in step:
                assert re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", step["uses"]), step["uses"]


def test_repository_python_runs_on_docker_ymls_pinned_python():
    pin = next(step for step in load("docker.yml")["jobs"]["build"]["steps"]
               if str(step.get("uses", "")).startswith("actions/setup-python@"))
    for name, job in jobs().items():
        steps = steps_of(job)
        pythons = [index for index, step in enumerate(steps) if "python3" in step.get("run", "")]
        assert pythons, name
        first_python = pythons[0]
        assert any(step.get("uses") == pin["uses"] and step.get("with") == pin.get("with")
                   for step in steps[:first_python]), name


def step_index(job, predicate):
    found = [index for index, step in enumerate(steps_of(job)) if predicate(step)]
    assert len(found) == 1, found
    return found[0]


def test_each_push_leg_checks_the_archive_and_the_pr_before_it_logs_in():
    job = jobs()["push"]
    verify = step_index(job, lambda step: "verify-archive" in step.get("run", ""))
    login = step_index(job, lambda step: str(step.get("uses", "")).startswith("docker/login-action@"))
    push = step_index(job, lambda step: "docker_preview push" in step.get("run", ""))
    assert verify < login < push
    assert (job.get("strategy") or {}).get("matrix") == {"variant": ["slim", "desktop"], "arch": ["amd64", "arm64"]}


def test_the_manifest_job_writes_tags_only_through_the_guarded_cli_with_a_plain_buildx():
    job = jobs()["manifest"]
    buildx = [step for step in steps_of(job) if str(step.get("uses", "")).startswith("docker/setup-buildx-action@")]
    assert [step.get("with") for step in buildx] == [{"driver": "docker"}]
    assert any("docker_preview manifest" in step.get("run", "") for step in steps_of(job))


def concurrency(ctx):
    config = workflow()["concurrency"]
    return gha.render(config["group"], ctx), gha.render(config["cancel-in-progress"], ctx), config.get("queue")


@pytest.mark.parametrize("no_op", ["skipped", "cancelled", "failure"])
def test_no_op_runs_cannot_displace_a_pending_publish(no_op):
    pending, cancel, queue = concurrency(context("success", run_id=1))
    # A build that built nothing (an unrelated label, a superseded head) finishes too.
    assert concurrency(context(no_op, run_id=2))[0] != pending
    # Publishes of passed builds of the same PR wait for each other, all of them.
    assert concurrency(context("success", run_id=3))[0] == pending
    assert (cancel, queue) == (False, "max")
    assert concurrency(context("success", branch="other", run_id=4))[0] != pending
    assert concurrency(context("success", head_repo="someone/hermes-agent", run_id=5))[0] != pending


@pytest.mark.parametrize("ctx,expected", [
    pytest.param(context(), True, id="passed same-repo PR build"),
    pytest.param(context("failure"), False, id="failed build"),
    pytest.param(context("skipped"), False, id="skipped build"),
    pytest.param(context(head_repo="someone/hermes-agent"), False, id="fork"),
    pytest.param(context(event="push"), False, id="not a PR build"),
])
def test_decide_starts_only_for_a_passed_same_repo_pr_build(ctx, expected):
    assert gha.condition(jobs()["decide"].get("if"), ctx) is expected


def status(results):
    """The job-status functions for a job whose needs ended with ``results``."""
    return {"success": all(r == "success" for r in results), "failure": "failure" in results,
            "cancelled": "cancelled" in results, "always": True}


@pytest.mark.parametrize("publish_output,runs", [("true", True), ("false", False), ("", False)])
def test_push_runs_only_when_decide_says_publish(publish_output, runs):
    job = jobs()["push"]
    ctx = {**context(), "needs": {"decide": {"result": "success", "outputs": {"publish": publish_output}}},
           "__status__": status(["success"])}
    assert set(needs_of(job)) == {"decide", "approve"}
    assert gha.condition(job.get("if", "success()"), ctx) is runs


def test_manifest_runs_only_after_every_push_leg():
    job = jobs()["manifest"]
    assert set(job.get("needs") or []) == {"decide", "approve", "push"}
    for push_result, runs in (("success", True), ("failure", False), ("skipped", False)):
        ctx = {**context(), "__status__": status(["success", "success", push_result])}
        assert gha.condition(job.get("if", "success()"), ctx) is runs


@pytest.mark.parametrize("comment,publish,manifest,runs", [
    ("true", "true", "success", True),
    ("true", "true", "failure", False),
    ("true", "true", "cancelled", False),
    ("true", "false", "skipped", True),
    ("false", "false", "skipped", False),
    ("", "", "skipped", False),
])
def test_the_comment_follows_a_publish_or_an_earlier_one(comment, publish, manifest, runs):
    job = jobs()["comment"]
    needs = {"decide": {"result": "success", "outputs": {"comment": comment, "publish": publish}},
             "manifest": {"result": manifest}}
    ctx = {**context(), "needs": needs, "__status__": status(["success", manifest])}
    assert set(job.get("needs") or []) == {"decide", "approve", "manifest"}
    assert gha.condition(job.get("if", "success()"), ctx) is runs


def test_a_cancelled_publish_run_does_not_comment():
    # Already published, so manifest is skipped, but the run itself was cancelled.
    job = jobs()["comment"]
    needs = {"decide": {"result": "success", "outputs": {"comment": "true", "publish": "false"}},
             "manifest": {"result": "skipped"}}
    ctx = {**context(), "needs": needs, "__status__": {**status(["success", "skipped"]), "cancelled": True}}
    assert gha.condition(job.get("if", "success()"), ctx) is False


def needs_of(job):
    needs = job.get("needs") or []
    return [needs] if isinstance(needs, str) else list(needs)


def upstream(name):
    """Every job ``name`` waits for, directly or through another job."""
    seen, todo = set(), [name]
    while todo:
        for need in needs_of(jobs()[todo.pop()]):
            if need not in seen:
                seen.add(need)
                todo.append(need)
    return seen


def job_runs(job, ctx):
    """A job's ``if:`` as GitHub runs it: without a status function it means ``success() && (if)``."""
    expr = job.get("if", "success()")
    if not re.search(r"\b(success|failure|always|cancelled)\(\)", str(expr)):
        expr = f"success() && ({expr})"
    return gha.condition(expr, ctx)


def test_the_approve_job_waits_in_the_approval_environment_without_secrets():
    job = jobs().get("approve") or {}
    assert job.get("environment") == APPROVAL_ENVIRONMENT
    assert needs_of(job) == ["decide"]
    # Asked for exactly when there is something to publish.
    assert job.get("if") == jobs()["push"].get("if")
    # The environment and the run's approvals need Actions: read; the checkout of main's
    # scripts needs Contents: read. Nothing else, and nothing to write.
    assert job.get("permissions") == {"actions": "read", "contents": "read"}
    assert "secrets." not in text(job)
    checks = [step for step in steps_of(job) if "docker_preview approval" in step.get("run", "")]
    assert len(checks) == 1
    # The check's exit code is the job's result: nothing skips it, makes it non-fatal or runs
    # after it.
    assert "continue-on-error" not in job
    for step in steps_of(job):
        assert "continue-on-error" not in step
        assert "if" not in step
    assert steps_of(job)[-1] is checks[0]
    # Nothing changes how the command runs or what its exit code means.
    assert "defaults" not in workflow() and "defaults" not in job
    assert set(checks[0]) == {"name", "id", "env", "run"}
    assert checks[0]["run"] == ('python3 -m scripts.ci.docker_preview approval --run-id "$GITHUB_RUN_ID" '
                                '--github-output "$GITHUB_OUTPUT"')
    assert gha.render(checks[0]["env"]["GH_TOKEN"], context()) == "ghs_token"
    assert '--run-id "$GITHUB_RUN_ID"' in checks[0]["run"]
    assert '--github-output "$GITHUB_OUTPUT"' in checks[0]["run"]
    ctx = {"steps": {checks[0]["id"]: {"outputs": {"approvers": "octocat"}}}}
    assert gha.render(job["outputs"]["approvers"], ctx) == "octocat"


def test_nothing_that_holds_the_docker_hub_token_runs_before_an_approval():
    holders = [name for name, job in jobs().items()
               if "secrets." in text(job) or job.get("environment") == PUBLISH_ENVIRONMENT]
    assert holders
    for name in holders:
        assert "approve" in upstream(name), name


@pytest.mark.parametrize("name", ["push", "manifest"])
@pytest.mark.parametrize("approval", ["failure", "skipped", "cancelled"])
def test_push_and_manifest_wait_for_a_passed_approval(name, approval):
    job = jobs()[name]
    results = {"decide": "success", "approve": approval, "push": "success"}
    needs = {need: {"result": results[need]} for need in needs_of(job)}
    needs["decide"]["outputs"] = {"publish": "true"}
    ctx = {**context(), "needs": needs, "__status__": status([results[need] for need in needs_of(job)])}
    assert job_runs(job, ctx) is False
    # The same job with the approval passed does run.
    needs["approve"]["result"] = "success"
    ctx["__status__"] = status([{**results, "approve": "success"}[need] for need in needs_of(job)])
    assert job_runs(job, ctx) is True


def test_the_comment_names_whoever_approved_this_run():
    job = jobs()["comment"]
    step = next(step for step in steps_of(job) if "docker_preview comment" in step.get("run", ""))
    ctx = {**context(), "needs": {"approve": {"outputs": {"approvers": "octocat, hubot"}}}}
    assert {key: gha.render(value, ctx) for key, value in step["env"].items()}.get("APPROVED_BY") == "octocat, hubot"
    assert '--approved-by "$APPROVED_BY"' in step["run"]
