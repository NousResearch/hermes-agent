"""Revision admission for .github/workflows/bootstrap-installer-build.yml.

The build jobs run under ``release-signing`` and sign whatever they check out, so the
``admit`` job decides first: ``ref``, ``pin_commit`` and ``pin_branch`` must be on a branch
or tag of this repository. The production step runs here inside real temp repositories.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from tests.ci.test_desktop_release_tag_admission import _BASH, _child_env, _git, _seed_repo, bash

pytestmark = pytest.mark.skipif(bash is None, reason="bash is required to run the admission step")

_WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "bootstrap-installer-build.yml"


def _jobs() -> dict:
    yaml = pytest.importorskip("hermes_yaml")
    return yaml.safe_load(_WORKFLOW.read_text(encoding="utf-8"))["jobs"]


def _commit(repo: Path, name: str) -> str:
    (repo / name).write_text(name, encoding="utf-8")
    _git("add", "-A", cwd=repo)
    _git("commit", "-qm", name, cwd=repo)
    return _git("rev-parse", "HEAD", cwd=repo)


@pytest.fixture
def repos(tmp_path):
    """origin with main, a tag, an unmerged branch, and a commit only a pull ref holds."""
    origin, clone = _seed_repo(tmp_path)
    main = _git("rev-parse", "HEAD", cwd=origin)
    _git("tag", "v1", cwd=origin)
    _git("checkout", "-qb", "feature", cwd=origin)
    feature = _commit(origin, "feature.txt")
    _git("checkout", "-qb", "elsewhere", "main", cwd=origin)
    foreign = _commit(origin, "foreign.txt")
    _git("update-ref", "refs/pull/7/head", foreign, cwd=origin)
    _git("checkout", "-q", "main", cwd=origin)
    _git("branch", "-qD", "elsewhere", cwd=origin)
    # The runner's checkout can already hold the object (a mirror, a pull ref fetched earlier).
    _git("fetch", "-q", "origin", "refs/pull/7/head:refs/remotes/pull/7/head", cwd=clone)
    return {"clone": clone, "main": main, "feature": feature, "foreign": foreign}


def _admit(clone: Path, *, ref: str = "main", pin_branch: str = "main", pin_commit: str = ""):
    step = next(step for step in _jobs()["admit"]["steps"] if step.get("id") == "revisions")
    script = clone / "admit.sh"
    script.write_text(step["run"], encoding="utf-8", newline="\n")
    outputs = clone / "outputs"
    outputs.write_text("", encoding="utf-8")
    env = _child_env(BUILD_REF=ref, PIN_BRANCH=pin_branch, PIN_COMMIT=pin_commit,
                     GITHUB_OUTPUT=str(outputs), GITHUB_REPOSITORY="fixture/repo",
                     GIT_ALLOW_PROTOCOL="file")
    result = subprocess.run([_BASH, "-e", "-o", "pipefail", str(script)], cwd=clone, env=env,
                            capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    written = dict(line.split("=", 1) for line in outputs.read_text(encoding="utf-8").splitlines())
    return result, written


def test_branch_tag_and_commit_of_this_repository_are_admitted_as_full_shas(repos):
    clone = repos["clone"]
    for ref, expected in (("main", "main"), ("feature", "feature"), ("v1", "main"),
                          ("refs/heads/feature", "feature"), ("refs/tags/v1", "main"),
                          (repos["feature"], "feature"), (repos["feature"].upper(), "feature"),
                          (repos["main"][:12], "main")):
        result, written = _admit(clone, ref=ref)
        assert result.returncode == 0, (ref, result.stdout + result.stderr)
        assert written == {"sha": repos[expected], "pin-commit": ""}, ref


def test_pins_on_a_branch_or_tag_are_admitted_and_the_commit_pin_is_resolved(repos):
    result, written = _admit(repos["clone"], pin_branch="feature", pin_commit="v1")
    assert result.returncode == 0, result.stdout + result.stderr
    assert written == {"sha": repos["main"], "pin-commit": repos["main"]}
    result, written = _admit(repos["clone"], pin_branch="v1", pin_commit=repos["feature"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert written["pin-commit"] == repos["feature"]


@pytest.mark.parametrize("name", ["ref", "pin_commit"])
def test_a_commit_on_no_branch_or_tag_is_refused(repos, name):
    clone, foreign = repos["clone"], repos["foreign"]
    for value in (foreign, foreign[:12], "refs/pull/7/head", "pull/7/head", "refs/heads/v1",
                  "refs/tags/feature", "refs/remotes/pull/7/head", "main^{tree}", "FETCH_HEAD", "0" * 40, "nope"):
        result, written = _admit(clone, **{name: value})
        assert result.returncode != 0, (value, result.stdout + result.stderr)
        assert written == {}, value
        assert f"{name} is not a commit on a branch or tag" in result.stdout
        assert result.stderr == "", value


def test_a_pin_branch_that_is_no_branch_or_tag_is_refused(repos):
    clone, foreign = repos["clone"], repos["foreign"]
    for value in (foreign, repos["main"], "refs/pull/7/head", "main~0", "FETCH_HEAD", "nope"):
        result, written = _admit(clone, pin_branch=value)
        assert result.returncode != 0, (value, result.stdout + result.stderr)
        assert written == {}, value


def test_a_branch_or_tag_the_repository_no_longer_has_admits_nothing(repos):
    clone, foreign = repos["clone"], repos["foreign"]
    _git("update-ref", "refs/remotes/origin/gone", foreign, cwd=clone)
    _git("tag", "gone-tag", foreign, cwd=clone)
    for inputs in ({"ref": foreign}, {"ref": "gone"}, {"ref": "gone-tag"},
                   {"pin_commit": foreign}, {"pin_branch": "gone"}, {"pin_branch": "gone-tag"}):
        result, written = _admit(clone, **inputs)
        assert result.returncode != 0, (inputs, result.stdout + result.stderr)
        assert written == {}, inputs


def test_signing_jobs_build_and_pin_only_what_admit_resolved():
    jobs = _jobs()
    signing = {name: job for name, job in jobs.items() if job.get("environment") == "release-signing"}
    assert set(signing) == {"windows-x64", "macos-arm64"}
    for name, job in signing.items():
        assert job["needs"] == "admit", name
        refs = [step["with"]["ref"] for step in job["steps"] if "checkout" in step.get("uses", "")]
        assert refs == ["${{ needs.admit.outputs.sha }}"], name
        assert job["env"]["HERMES_BUILD_PIN_COMMIT"] == "${{ needs.admit.outputs.pin-commit }}", name
        assert "inputs." not in json.dumps(job), f"{name} reads a dispatch input in its own steps or env"
        assert "if" not in job, f"{name} could run after admit failed"
    admit = jobs["admit"]
    assert "environment" not in admit and admit["permissions"] == {"contents": "read"}
    assert not admit.get("continue-on-error"), "the signing jobs would run after a refusal"
    assert ["ref" in step.get("with", {}) for step in admit["steps"] if "uses" in step] == [False]
    step = next(step for step in admit["steps"] if step.get("id") == "revisions")
    assert not step.get("continue-on-error") and "if" not in step
    assert admit["outputs"] == {"sha": "${{ steps.revisions.outputs.sha }}",
                                "pin-commit": "${{ steps.revisions.outputs.pin-commit }}"}
    assert step["env"] == {"BUILD_REF": "${{ inputs.ref }}", "PIN_BRANCH": "${{ inputs.pin_branch }}",
                           "PIN_COMMIT": "${{ inputs.pin_commit }}"}
