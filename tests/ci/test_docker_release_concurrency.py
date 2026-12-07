"""Reusable release Docker calls must not evict another claim's pending work."""
import re

import pytest

from tests.ci import _gha_expr as gha
from tests.ci.desktop_release_roles import evaluate
from tests.ci.test_stable_release_graph import workflow


def concurrency(*, run, phase="", event="workflow_dispatch", ref="refs/heads/main", pr=""):
    config = workflow("docker.yml")["concurrency"]
    github = {"run_id": run, "ref": ref, "event_name": event,
              "event": {"pull_request": {"number": pr}}}
    inputs = {"release-phase": phase}
    group = re.sub(r"\$\{\{(.*?)\}\}",
                   lambda match: str(evaluate(match[1], inputs, {}, github=github)),
                   config["group"])
    return group, evaluate(config["cancel-in-progress"], inputs, {}, github=github)


def test_release_calls_are_isolated_by_caller_run_and_phase():
    calls = [concurrency(run=run, phase=phase) for run in (101, 102)
             for phase in ("test", "publish")]
    assert len({group for group, _ in calls}) == len(calls)
    assert not any(cancel for _, cancel in calls)


@pytest.mark.parametrize("event,pr,cancel", [("push", "", False), ("pull_request", 42, True)])
def test_standalone_calls_keep_ref_or_pr_scoped_concurrency(event, pr, cancel):
    first = concurrency(run=101, event=event, pr=pr)
    second = concurrency(run=102, event=event, pr=pr)
    assert first == second
    assert first == (f"docker-{pr or 'refs/heads/main'}-standalone", cancel)


def cache_keys(*, event, phase):
    """What each Buildx step of the build job is given as its Blacksmith sticky-disk key."""
    steps = workflow("docker.yml")["jobs"]["build"]["steps"]
    keys = [step["with"]["cache-key"] for step in steps if "cache-key" in step.get("with", {})]
    # A run started by its own trigger has no inputs: the phase is null, not ''.
    inputs = {} if phase is None else {"release-phase": phase}
    ctx = {"github": {"event_name": event}, "inputs": inputs, "matrix": {"variant": "slim", "arch": "arm64"}}
    return [gha.render(key, ctx) for key in keys]


@pytest.mark.parametrize("event,phase,key", [
    ("pull_request", "test", ""),
    ("pull_request", "", "hermes-agent/pr-slim-arm64"),
    ("pull_request", None, "hermes-agent/pr-slim-arm64"),
    ("push", "", ""),
    ("workflow_dispatch", "test", ""),
])
def test_release_phases_never_read_the_pr_sticky_cache(event, phase, key):
    assert set(cache_keys(event=event, phase=phase)) == {key}


_INPUT_TYPES = {"string": str, "number": (int, float), "boolean": bool}


def called_inputs(caller_with):
    """The inputs docker.yml sees when called: each declared default, then the caller's values.

    GitHub refuses to start a call that passes an undeclared input or a value of the wrong type.
    """
    declared = workflow("docker.yml")["on"]["workflow_call"]["inputs"]
    assert set(caller_with) <= set(declared), f"undeclared inputs {set(caller_with) - set(declared)}"
    for name, value in caller_with.items():
        assert isinstance(value, _INPUT_TYPES[declared[name]["type"]]), (name, value)
    return {name: spec.get("default") for name, spec in declared.items()} | caller_with


def archive_upload():
    steps = workflow("docker.yml")["jobs"]["build"]["steps"]
    [upload] = [step for step in steps if str(step.get("uses", "")).startswith("actions/upload-artifact@")
                and step["with"]["name"].startswith("docker-test-image-")]
    return upload


@pytest.mark.parametrize("caller_with,days", [({}, "7"), ({"artifact-retention-days": 2}, "2")])
def test_archive_retention_follows_the_input(caller_with, days):
    ctx = {"inputs": called_inputs(caller_with), "matrix": {"variant": "slim", "arch": "amd64"}}
    assert gha.to_string(gha.render(archive_upload()["with"]["retention-days"], ctx)) == days
