"""The preview image workflow builds a tested image only for a labelled same-repo PR.

The real ``docker-preview.yml`` is loaded and its ``if:``, concurrency and ``with:``
are evaluated with the repository's Actions-expression evaluator.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from tests.ci import _gha_expr as gha
from tests.ci.test_docker_release_concurrency import called_inputs
from tests.ci.workflow_steps import is_checkout

ROOT = Path(__file__).resolve().parents[3]
REPOSITORY = "NousResearch/hermes-agent"
HEAD_SHA = "1a2b3c4" + "deadbeef" * 4 + "d"
PLAN_OUTPUTS = {"tag": "v0.23.3-pr1234-1a2b3c4", "version": "0.23.3+2.g1a2b3c4"}


def preview():
    return YAML(typ="safe").load((ROOT / ".github/workflows/docker-preview.yml").read_text(encoding="utf-8"))


def context(action="synchronize", *, labels=("preview-image",), label=None, head_repo=REPOSITORY, number=1234,
            run_id=1):
    """The ``github`` context of a ``pull_request`` run (``label`` only on labeled/unlabeled)."""
    event = {"action": action, "number": number,
             "pull_request": {"number": number, "labels": [{"name": name} for name in labels],
                              "head": {"sha": HEAD_SHA, "repo": {"full_name": head_repo}}}}
    if label is not None:
        event["label"] = {"name": label}
    return {"github": {"event_name": "pull_request", "repository": REPOSITORY, "run_id": run_id, "event": event}}


def builds(ctx):
    return gha.condition(preview()["jobs"]["plan"].get("if"), ctx)


def test_runs_on_the_pull_request_events_a_preview_reacts_to():
    # labeled starts a build, unlabeled cancels one; the rest are new heads of the PR.
    assert preview()["on"] == {
        "pull_request": {"types": ["opened", "reopened", "synchronize", "labeled", "unlabeled"]},
    }


def test_pr_code_runs_with_a_read_only_token_and_no_secrets():
    workflow = preview()
    # Absent means the repository default token, which may write.
    assert workflow.get("permissions") == {"contents": "read"}
    for name, job in workflow["jobs"].items():
        assert {"permissions", "environment", "secrets"}.isdisjoint(job), name


def test_checkouts_leave_no_token_in_the_workspace():
    # The steps after a checkout run the PR's own scripts.
    checkouts = [step for job in preview()["jobs"].values() for step in job.get("steps", []) if is_checkout(step)]
    assert checkouts
    assert all((step.get("with") or {}).get("persist-credentials") is False for step in checkouts)


@pytest.mark.parametrize("ctx,expected", [
    pytest.param(context("synchronize"), True, id="labelled push"),
    pytest.param(context("opened"), True, id="opened with the label"),
    pytest.param(context("reopened"), True, id="reopened with the label"),
    pytest.param(context("labeled", labels=("bug", "preview-image"), label="preview-image"), True,
                 id="preview-image applied"),
    pytest.param(context("synchronize", head_repo="someone/hermes-agent"), False, id="fork"),
    pytest.param(context("synchronize", labels=("bug",)), False, id="unlabelled push"),
    pytest.param(context("opened", labels=()), False, id="opened without labels"),
    pytest.param(context("labeled", labels=("bug", "preview-image"), label="bug"), False,
                 id="another label applied"),
    pytest.param(context("unlabeled", labels=("preview-image",), label="bug"), False,
                 id="another label removed"),
    pytest.param(context("unlabeled", labels=(), label="preview-image"), False, id="preview-image removed"),
])
def test_builds_only_for_labelled_same_repo_prs(ctx, expected):
    assert builds(ctx) is expected


def concurrency(ctx):
    """The rendered (group, cancel-in-progress) a run with this context joins."""
    config = preview()["concurrency"]
    return gha.render(config["group"], ctx), gha.render(config["cancel-in-progress"], ctx)


@pytest.mark.parametrize("newer", [
    pytest.param(context("synchronize", run_id=2), id="push"),
    pytest.param(context("reopened", run_id=2), id="reopened"),
    pytest.param(context("labeled", label="preview-image", run_id=2), id="label applied again"),
])
def test_a_newer_head_cancels_the_build_in_flight(newer):
    in_flight, _ = concurrency(context("synchronize", run_id=1))
    assert concurrency(newer) == (in_flight, True)
    assert concurrency(context("synchronize", number=99, run_id=2))[0] != in_flight


@pytest.mark.parametrize("ctx", [
    pytest.param(context("labeled", labels=("bug", "preview-image"), label="bug", run_id=2), id="applied"),
    pytest.param(context("unlabeled", labels=("preview-image",), label="bug", run_id=2), id="removed"),
])
def test_unrelated_label_events_never_cancel_a_build(ctx):
    in_flight, _ = concurrency(context("synchronize", run_id=1))
    assert concurrency(ctx)[0] != in_flight


def test_removing_the_label_cancels_the_build_in_flight():
    in_flight, _ = concurrency(context("synchronize", run_id=1))
    removed = context("unlabeled", labels=("bug",), label="preview-image", run_id=2)
    assert concurrency(removed) == (in_flight, True)
    assert builds(removed) is False


def test_image_job_calls_the_release_test_phase_for_the_head():
    job = preview()["jobs"]["image"]
    ctx = {**context("synchronize"), "needs": {"plan": {"outputs": PLAN_OUTPUTS}}}
    rendered = {name: gha.render(value, ctx) for name, value in (job.get("with") or {}).items()}

    assert job["uses"] == "./.github/workflows/docker.yml"
    # No skip-tests: a preview always runs the docker integration tests.
    assert rendered == {"commit": HEAD_SHA, "release-phase": "test", **PLAN_OUTPUTS, "artifact-retention-days": 2}
    called_inputs(rendered)


@pytest.mark.parametrize("plan_result,runs", [
    ("success", True), ("skipped", False), ("failure", False), ("cancelled", False),
])
def test_image_runs_only_after_a_successful_plan(plan_result, runs):
    job = preview()["jobs"]["image"]
    status = {"success": plan_result == "success", "failure": plan_result == "failure",
              "cancelled": plan_result == "cancelled", "always": True}
    assert job["needs"] in ("plan", ["plan"])
    # No if: means success(): every need succeeded.
    assert gha.condition(job.get("if", "success()"), {"__status__": status}) is runs


def git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo, text=True, encoding="utf-8").strip()


@pytest.fixture
def remote(tmp_path):
    """The repository a run checks out: v0.23.3 on main, the PR branch two commits past it."""
    repo = tmp_path / "remote"
    repo.mkdir()
    git(repo, "init", "--initial-branch=main", "--quiet")
    for key, value in (("user.name", "Test"), ("user.email", "test@example.test"), ("commit.gpgsign", "false"),
                       ("tag.gpgsign", "false")):
        git(repo, "config", key, value)
    git(repo, "commit", "--allow-empty", "--quiet", "-m", "0.23.3")
    git(repo, "tag", "v0.23.3")
    git(repo, "checkout", "--quiet", "-b", "pr")
    for message in ("pr one", "pr two"):
        git(repo, "commit", "--allow-empty", "--quiet", "-m", message)
    git(repo, "checkout", "--quiet", "main")
    return repo


def check_out(step, remote, workspace):
    """What the checkout step leaves in the workspace: ``fetch-depth`` commits of the checked-out
    ref (default 1, which brings no other branch and no tags), or with 0 every branch and tag.
    The PR branch stands in for the merge ref."""
    depth = int((step.get("with") or {}).get("fetch-depth", 1))
    shallow = ["--depth", str(depth), "--branch", "pr"] if depth else []
    git(remote.parent, "clone", "--quiet", *shallow, f"file://{remote}", str(workspace))
    git(workspace, "checkout", "--quiet", "--detach", "origin/pr")


def pinned_setup_python():
    """``docker.yml``'s setup-python step: the pin every job that runs repository Python copies."""
    docker = YAML(typ="safe").load((ROOT / ".github/workflows/docker.yml").read_text(encoding="utf-8"))
    return next(step for step in docker["jobs"]["build"]["steps"]
                if str(step.get("uses", "")).startswith("actions/setup-python@"))


def runner_bin(tmp_path):
    """A runner's ``PATH`` before setup-python: its ``python3`` is the image's, whose version is
    not pinned, so it refuses to run here."""
    bin_dir = tmp_path / "runner-bin"
    bin_dir.mkdir()
    unpinned = bin_dir / "python3"
    unpinned.write_text("#!/bin/sh\necho \"unpinned runner python3: no setup-python step ran\" >&2\nexit 97\n",
                        encoding="utf-8")
    unpinned.chmod(0o755)
    return bin_dir


def set_up_python(step, tmp_path):
    """The directory setup-python puts first on ``PATH``, or None when ``step`` is not
    ``docker.yml``'s exact pin (same action SHA, same version)."""
    pin = pinned_setup_python()
    if step.get("uses") != pin["uses"] or step.get("with") != pin.get("with"):
        return None
    pinned = tmp_path / "setup-python-bin"
    pinned.mkdir(exist_ok=True)
    if not (pinned / "python3").exists():
        (pinned / "python3").symlink_to(sys.executable)
    return pinned


def run_steps(job, ctx, remote, tmp_path):
    """Run the job's checkout and ``run:`` steps, as a runner would, and return the ``steps`` context.

    ``python3`` is this interpreter once a step sets up ``docker.yml``'s pinned Python, and the
    runner's unpinned one (which refuses) before that. The scripts come from this checkout
    (``PYTHONPATH``) while the git history is the fixture's.
    """
    workspace = tmp_path / "workspace"
    path = [str(runner_bin(tmp_path)), os.environ["PATH"]]
    steps = {}
    for index, step in enumerate(job["steps"]):
        if is_checkout(step):
            check_out(step, remote, workspace)
        pinned = set_up_python(step, tmp_path)
        if pinned is not None:
            path.insert(0, str(pinned))
        if "run" not in step:
            continue
        output = tmp_path / f"output-{index}"
        output.touch()
        scope = {**ctx, "steps": steps}
        env = {**os.environ, "PATH": os.pathsep.join(path), "PYTHONPATH": str(ROOT),
               "GITHUB_OUTPUT": str(output),
               **{name: gha.to_string(gha.render(value, scope)) for name, value in (step.get("env") or {}).items()}}
        ran = subprocess.run([shutil.which("bash"), "-e", "-c", gha.render(step["run"], scope)], cwd=workspace,
                             env=env, capture_output=True, text=True, timeout=120, check=False)
        assert ran.returncode == 0, f"step {step.get('name') or index} failed: {ran.stderr[-600:]}"
        lines = output.read_text(encoding="utf-8").splitlines()
        steps[step.get("id", f"step-{index}")] = {"outputs": dict(line.split("=", 1) for line in lines)}
    return steps


def test_plan_outputs_the_tag_and_stamp_version_of_the_pr_head(remote, tmp_path):
    head, sha7 = git(remote, "rev-parse", "pr"), git(remote, "rev-parse", "--short=7", "pr")
    ctx = context("synchronize")
    ctx["github"]["event"]["pull_request"]["head"]["sha"] = head
    job = preview()["jobs"]["plan"]

    steps = run_steps(job, ctx, remote, tmp_path)
    outputs = {name: gha.render(value, {**ctx, "steps": steps}) for name, value in (job.get("outputs") or {}).items()}

    assert outputs == {"tag": f"v0.23.3-pr1234-{sha7}", "version": f"0.23.3+2.g{sha7}"}
