"""A preview publish goes on only after someone in the approval environment's required
reviewers approved this run, and only while that environment really has required reviewers:
GitHub creates an environment a workflow names with no protection at all.

Canned GitHub API (``publish_fakes``); no network.
"""
import pytest

from scripts.ci.docker_preview.approval import APPROVAL_ENVIRONMENT, require_approval
from scripts.ci.docker_preview.publish import PublishRefused
from tests.ci.docker_preview.publish_fakes import REPOSITORY, Canned, cli, serve

# This publish run (not the build run it publishes).
PUBLISH_RUN = 9191
ENVIRONMENT = f"/repos/{REPOSITORY}/environments/{APPROVAL_ENVIRONMENT}"
APPROVALS = f"/repos/{REPOSITORY}/actions/runs/{PUBLISH_RUN}/approvals"
TEAM = {"type": "Team", "reviewer": {"id": 7, "slug": "all-of-nous", "name": "Everyone at Nous Research"}}


def environment(*rules):
    """``GET /environments/{name}``; by default required reviewers = the all-of-nous team."""
    if not rules:
        rules = ({"id": 1, "type": "required_reviewers", "prevent_self_review": False, "reviewers": [TEAM]},)
    return {"id": 55, "name": APPROVAL_ENVIRONMENT, "protection_rules": list(rules)}


def review(login, state="approved", env=APPROVAL_ENVIRONMENT):
    """One entry of ``GET /actions/runs/{id}/approvals``."""
    return {"state": state, "comment": "", "environments": [{"id": 55, "name": env}],
            "user": {"login": login, "type": "User"}}


def api(env=None, reviews=None):
    return Canned({
        ("GET", ENVIRONMENT): (200, env if env is not None else environment()),
        ("GET", APPROVALS): (200, reviews if reviews is not None else [review("octocat")]),
    })


def approve(github):
    return require_approval(github, REPOSITORY, PUBLISH_RUN)


@pytest.mark.parametrize("status", [403, 404, 500])
def test_an_unreadable_review_history_stops_the_publish(status):
    github = api()
    github.routes[("GET", APPROVALS)] = (status, None)

    with pytest.raises(RuntimeError, match=f"HTTP {status}"):
        approve(github)


def test_an_approval_in_the_environment_names_its_approver():
    assert approve(api()) == ["octocat"]


def test_a_run_nobody_approved_stops_the_publish():
    with pytest.raises(PublishRefused, match="nobody approved"):
        approve(api(reviews=[]))


def test_an_approval_for_another_environment_does_not_count():
    reviews = [review("someone", env="container-publish")]

    with pytest.raises(PublishRefused, match="nobody approved"):
        approve(api(reviews=reviews))


@pytest.mark.parametrize("state", ["rejected", "pending"])
def test_only_an_approved_review_counts(state):
    with pytest.raises(PublishRefused, match="nobody approved"):
        approve(api(reviews=[review("someone", state=state)]))


@pytest.mark.parametrize("status", [403, 404, 500])
def test_an_unreadable_approval_environment_stops_the_publish(status):
    # 404: nobody set the environment up, and GitHub would create it unprotected.
    github = api()
    github.routes[("GET", ENVIRONMENT)] = (status, None)

    with pytest.raises(RuntimeError, match=f"HTTP {status}"):
        approve(github)


@pytest.mark.parametrize("rules", [
    pytest.param([], id="no protection (as GitHub creates it)"),
    pytest.param([{"id": 2, "type": "wait_timer", "wait_timer": 5}], id="a wait timer only"),
    pytest.param([{"id": 3, "type": "branch_policy"}], id="a branch policy only"),
])
def test_an_environment_without_required_reviewers_stops_the_publish(rules):
    # An approval entry cannot exist without reviewers, but the history is not what proves the
    # gate: GitHub must have paused the job for a reviewer.
    with pytest.raises(PublishRefused, match="required reviewers"):
        approve(api(env={"id": 55, "name": APPROVAL_ENVIRONMENT, "protection_rules": rules}))


def test_a_required_reviewers_rule_naming_nobody_stops_the_publish():
    rule = {"id": 1, "type": "required_reviewers", "prevent_self_review": False, "reviewers": []}

    with pytest.raises(PublishRefused, match="required reviewers"):
        approve(api(env=environment(rule)))


def test_each_approver_is_named_once():
    # A re-run of the publish asks again; the history keeps every attempt's review.
    reviews = [review("octocat"), review("someone", state="rejected"), review("hubot"), review("octocat")]

    assert approve(api(reviews=reviews)) == ["octocat", "hubot"]


def approval_cli(github, tmp_path):
    output = tmp_path / "github_output"
    output.write_text("", encoding="utf-8")
    with serve(github) as url:
        ran = cli("approval", "--run-id", str(PUBLISH_RUN), "--github-output", str(output),
                  env={"GITHUB_API_URL": url})
    return ran, output.read_text(encoding="utf-8")


def test_the_approval_step_fails_when_nobody_approved(tmp_path):
    ran, output = approval_cli(api(reviews=[]), tmp_path)

    assert ran.returncode != 0
    assert output == ""


def test_the_approval_step_outputs_the_approvers(tmp_path):
    ran, output = approval_cli(api(reviews=[review("octocat"), review("hubot")]), tmp_path)

    assert ran.returncode == 0, ran.stderr
    assert output.splitlines() == ["approvers=octocat, hubot"]


def test_the_approval_step_logs_who_approved(tmp_path):
    ran, _ = approval_cli(api(), tmp_path)

    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.splitlines() == [f"approved in {APPROVAL_ENVIRONMENT} by octocat"]
