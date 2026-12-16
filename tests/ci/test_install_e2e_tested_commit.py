"""A manual install-e2e dispatch may swap only the test code of the candidate it tests.

`Pick release tags` runs its "Check the test overlay" step exactly as the workflow ships it,
in a shallow checkout of the overlay like the job's own, against an origin holding the
candidate and three overlays: the one `release.py test-overlay` makes, one that also changes
product code, and one built on another commit.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import hermes_yaml
import pytest

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "install-e2e.yml"
_GIT_ENV = {"GIT_AUTHOR_NAME": "e2e", "GIT_AUTHOR_EMAIL": "e2e@example.invalid",
            "GIT_COMMITTER_NAME": "e2e", "GIT_COMMITTER_EMAIL": "e2e@example.invalid",
            "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True,
                          env={**os.environ, **_GIT_ENV}).stdout.strip()


def _jobs() -> dict:
    return hermes_yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]


def _check_step() -> dict:
    [step] = [step for step in _jobs()["pick-releases"]["steps"] if step.get("name") == "Check the test overlay"]
    return step


def _commit(work: Path, files: dict[str, str], message: str) -> str:
    for name, text in files.items():
        (work / name).parent.mkdir(parents=True, exist_ok=True)
        (work / name).write_text(text)
    _git(work, "add", "-A")
    _git(work, "commit", "-q", "-m", message)
    return _git(work, "rev-parse", "HEAD")


@pytest.fixture
def origin(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    _git(work, "init", "-q", "-b", "main")
    other = _commit(work, {"product.py": "older\n", "tests/install/driver.sh": "old\n"}, "older")
    candidate = _commit(work, {"product.py": "candidate\n"}, "candidate")
    shas = {"candidate": candidate}
    for name, base, files in (("overlay", candidate, {"tests/install/driver.sh": "fixed\n"}),
                              ("product", candidate, {"tests/install/driver.sh": "fixed\n", "product.py": "x\n"}),
                              ("elsewhere", other, {"tests/install/driver.sh": "fixed\n"})):
        _git(work, "checkout", "-q", "--detach", base)
        shas[name] = _commit(work, files, name)
        _git(work, "tag", f"t-{name}")
    bare = tmp_path / "origin.git"
    _git(tmp_path, "clone", "-q", "--bare", str(work), str(bare))
    return bare, shas


def _run_check(tmp_path: Path, bare: Path, commit: str, tested: str) -> subprocess.CompletedProcess:
    leg = tmp_path / f"leg-{tested[:8]}"
    _git(tmp_path, "clone", "-q", "--depth", "1", "--no-tags", f"file://{bare}", str(leg))
    _git(leg, "fetch", "-q", "--depth", "1", "origin", tested)
    _git(leg, "checkout", "-q", "--detach", tested)
    step = _check_step()
    assert step["if"] == "inputs.tested-commit != ''"
    return subprocess.run(["bash", "-c", step["run"]], cwd=leg, capture_output=True, text=True, check=False,
                          env={**os.environ, **_GIT_ENV, "COMMIT": commit, "TESTED": tested})


def test_an_overlay_of_the_candidate_passes(tmp_path, origin):
    bare, shas = origin
    result = _run_check(tmp_path, bare, shas["candidate"], shas["overlay"])
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(("overlay", "says"), [("product", "outside tests/"), ("elsewhere", "only parent")])
def test_an_overlay_that_is_not_only_tests_on_the_candidate_is_refused(tmp_path, origin, overlay, says):
    bare, shas = origin
    result = _run_check(tmp_path, bare, shas["candidate"], shas[overlay])
    assert result.returncode != 0
    assert says in result.stdout


def test_every_leg_and_the_bundled_legs_wait_for_the_check():
    jobs = _jobs()
    assert "pick-releases" in jobs["generate-matrix"]["needs"]
    assert jobs["bundle-inputs"]["needs"] == "pick-releases"
    for name, job in jobs.items():
        if job.get("uses", "").startswith("./.github/workflows/install-e2e-"):
            assert job["with"].get("tested-commit") == "${{ inputs.tested-commit }}", name
