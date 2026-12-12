"""Tests for scripts/ci_gate_target.py (card t_d1ee6fe9).

The gate's diff base must follow the PR's base branch: fork-sync PRs target ``nmm``
and are false-red when judged against ``main`` (PR #205 pipeline 378). These tests
pin the resolver's decision table, including the trap that made the CI_TARGET_BRANCH
fast path conditional on ``CI_EVENT == pull_request``: on this server every build is
a ``manual`` poller event whose CI_TARGET_BRANCH, when present, names the SOURCE
branch — trusting it would judge a branch build against itself.
"""

from __future__ import annotations

import importlib.util
import io
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hermes_cli.pr_pipeline import PipelineError


def _load_script_module():
    # scripts/ is not a package (same reason test_deploy_pipeline_gates.py loads
    # check_pr_rollback through a spec): import it from its file.
    spec = importlib.util.spec_from_file_location(
        "ci_gate_target", REPO_ROOT / "scripts" / "ci_gate_target.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


target_mod = _load_script_module()

SHA = "0123456789abcdef0123456789abcdef01234567"
REPO = "elight/hermes-agent"


class FakeGitHub:
    """Stands in for pr_pipeline.GitHub: returns canned open PRs or raises."""

    def __init__(self, pulls=(), error: Exception | None = None) -> None:
        self._pulls = list(pulls)
        self._error = error
        self.calls: list[tuple[str, str]] = []

    def open_prs_for_commit(self, repo: str, sha: str) -> list[dict]:
        self.calls.append((repo, sha))
        if self._error is not None:
            raise self._error
        return self._pulls


def pr(number: int, base_ref: str, *, repo: str = REPO, sha: str = SHA) -> dict:
    return {
        "number": number,
        "state": "open",
        "head": {"sha": sha},
        "base": {"ref": base_ref, "repo": {"full_name": repo}},
    }


def resolve(*, env: dict | None = None, github: FakeGitHub | None = None) -> tuple[str, str]:
    err = io.StringIO()
    github = github if github is not None else FakeGitHub()
    out = target_mod.resolve_target(
        env=env if env is not None else {"CI_EVENT": "manual"},
        github=github,
        repo=REPO,
        sha=SHA,
        warn=err.write,
    )
    return out[0], err.getvalue()


# --- leg 1: a real pull_request event is the forge's own word --------------------------

def test_pull_request_event_with_nmm_target_wins_without_any_api_call():
    boom = FakeGitHub(error=AssertionError("the API must not be consulted"))
    target, _ = resolve(
        env={"CI_EVENT": "pull_request", "CI_TARGET_BRANCH": "nmm"}, github=boom)
    assert target == "nmm"
    assert boom.calls == []


def test_pull_request_event_with_main_target_is_main():
    boom = FakeGitHub(error=AssertionError("the API must not be consulted"))
    target, _ = resolve(
        env={"CI_EVENT": "pull_request", "CI_TARGET_BRANCH": "main"}, github=boom)
    assert target == "main"
    assert boom.calls == []


def test_pull_request_event_target_must_be_ref_safe():
    # The target goes into a git refspec: a hostile/odd value falls through to the
    # PR lookup instead of poisoning the fetch.
    github = FakeGitHub(pulls=[pr(206, "main")])
    target, warn = resolve(
        env={"CI_EVENT": "pull_request", "CI_TARGET_BRANCH": "nmm; rm -rf /"},
        github=github)
    assert target == "main"
    assert "not a safe ref" in warn
    assert github.calls == [(REPO, SHA)]


# --- the trap: manual builds must never trust CI_TARGET_BRANCH -------------------------

def test_manual_event_ci_target_branch_is_ignored_and_the_pr_decides():
    # A manual build of an nmm-based branch: CI_TARGET_BRANCH names the SOURCE
    # branch. Resolving the target from the PR (base main) must beat it.
    github = FakeGitHub(pulls=[pr(247, "main")])
    target, warn = resolve(
        env={"CI_EVENT": "manual", "CI_TARGET_BRANCH": "code-monkey/some-branch"},
        github=github)
    assert target == "main"
    assert "ignored" in warn


# --- leg 2: the open PR at this commit decides -----------------------------------------

def test_manual_build_of_an_nmm_based_pr_head_judges_against_nmm():
    # The defect from card t_d1ee6fe9, exactly: PR #205's shape.
    github = FakeGitHub(pulls=[pr(205, "nmm")])
    target, _ = resolve(env={"CI_EVENT": "manual"}, github=github)
    assert target == "nmm"


def test_manual_build_of_a_main_based_pr_head_judges_against_main():
    github = FakeGitHub(pulls=[pr(247, "main")])
    target, _ = resolve(env={"CI_EVENT": "manual"}, github=github)
    assert target == "main"


def test_pr_targeting_another_feature_branch_is_honored_generically():
    # PR #219's shape: base feat/forget-x-sweep. The base is whatever the PR says,
    # not a hardcoded main/nmm pair.
    github = FakeGitHub(pulls=[pr(219, "feat/forget-x-sweep")])
    target, _ = resolve(env={"CI_EVENT": "manual"}, github=github)
    assert target == "feat/forget-x-sweep"


def test_no_open_pr_resolves_to_main():
    github = FakeGitHub(pulls=[])
    target, _ = resolve(env={"CI_EVENT": "manual"}, github=github)
    assert target == "main"
    assert github.calls == [(REPO, SHA)]


def test_cross_repo_base_falls_back_to_main():
    # base.ref lives in a fork, not in this repo's origin: the origin refspec would
    # name an unrelated branch, so main is the honest fallback.
    github = FakeGitHub(pulls=[pr(206, "nmm", repo="somefork/hermes-agent")])
    target, warn = resolve(env={"CI_EVENT": "manual"}, github=github)
    assert target == "main"
    assert "cross-repo or unsafe" in warn


@pytest.mark.parametrize("bad_ref", ["nmm; rm -rf /", "a/../b", ".hidden", "ref.lock", ""])
def test_unsafe_base_ref_falls_back_to_main(bad_ref: str):
    github = FakeGitHub(pulls=[pr(206, bad_ref)])
    target, warn = resolve(env={"CI_EVENT": "manual"}, github=github)
    assert target == "main"
    assert "cross-repo or unsafe" in warn


def test_multi_target_head_picks_the_lowest_pr_number_deterministically():
    github = FakeGitHub(pulls=[pr(240, "main"), pr(206, "nmm")])
    target, warn = resolve(env={"CI_EVENT": "manual"}, github=github)
    assert target == "nmm"  # PR #206 has the lower number
    assert "multi-target" not in warn  # the phrase belongs to the reason, not the warning
    assert "deterministic" in warn


# --- failure paths: decided outcomes, never a crash ------------------------------------

def test_pipeline_error_falls_back_to_main_with_a_warning():
    github = FakeGitHub(error=PipelineError("HTTP 403 rate limited"))
    target, warn = resolve(env={"CI_EVENT": "manual"}, github=github)
    assert target == "main"
    assert "false-red" in warn  # warns about the nmm-PR false-red the fallback accepts


# --- main(): stdout is exactly one branch name -----------------------------------------

def test_main_prints_only_the_branch_name_on_stdout(capsys):
    code = target_mod.main(
        ["--repo", REPO, "--sha", SHA],
        github=FakeGitHub(pulls=[pr(206, "nmm")]),
        env={"CI_EVENT": "manual"},
    )
    captured = capsys.readouterr()
    assert code == 0
    assert captured.out.strip() == "nmm"


def test_main_without_repo_or_git_still_decides_main(capsys, monkeypatch):
    # resolve_repo blows up outside a git checkout with no CI_REPO: a base CHOOSER
    # still answers main (exit 0), it does not crash the gate step open or shut.
    monkeypatch.setattr(target_mod.pr_pipeline, "resolve_repo",
                        lambda *a, **k: (_ for _ in ()).throw(PipelineError("no origin")))
    code = target_mod.main([], github=FakeGitHub(), env={})
    captured = capsys.readouterr()
    assert code == 0
    assert captured.out.strip() == "main"
