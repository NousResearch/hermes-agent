"""Only reviewed code can feed a release run, and best-effort preparation never turns red.

A hand dispatch of install-e2e.yml names the commit it tests. Before any job runs code from
that checkout (setup-pm, scripts, the tests) or saves a cache from it, pick-releases checks the
commit is on the default branch or named by a release or claim tag. ``Prepare <os> leg inputs``
is best effort: a failed step leaves a warning and a green job, so it never reads as a planner
red that blocks the auto-waive of a flaky leg.
"""
from __future__ import annotations

from pathlib import Path

import hermes_yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "install-e2e.yml"
CHECK = "Check the dispatched commit"


def _jobs() -> dict:
    return hermes_yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]


def _needs(job: dict) -> set[str]:
    listed = job.get("needs") or []
    return {listed} if isinstance(listed, str) else set(listed)


def _ancestors(jobs: dict, name: str) -> set[str]:
    found, todo = set(), list(_needs(jobs[name]))
    while todo:
        parent = todo.pop()
        if parent not in found:
            found.add(parent)
            todo.extend(_needs(jobs[parent]))
    return found


def _checks_out_the_input(job: dict) -> bool:
    return any("actions/checkout" in str(step.get("uses", "")) or "useblacksmith/checkout" in str(step.get("uses", ""))
               for step in job.get("steps", []))


def test_every_job_that_checks_out_the_dispatched_commit_waits_for_its_check():
    jobs = _jobs()
    steps = jobs["pick-releases"]["steps"]
    names = [step.get("name") or step.get("id") or step.get("uses") for step in steps]
    check = names.index(CHECK)
    # Nothing from the checkout runs before the check: only the checkout itself precedes it.
    assert all("checkout" in str(step.get("uses", "")) for step in steps[:check])
    assert "inputs.release != true" in steps[check]["if"]
    for name, job in jobs.items():
        if name != "pick-releases" and (_checks_out_the_input(job) or "uses" in job):
            assert "pick-releases" in _ancestors(jobs, name), name


def test_preparing_leg_inputs_is_best_effort_at_every_step():
    job = _jobs()["prepare-inputs"]
    steps = job["steps"]
    budget = sum(step.get("timeout-minutes", 0) for step in steps if step.get("continue-on-error") is True)
    for step in steps:
        if "run" in step and "::warning" in step["run"]:
            continue
        assert step.get("continue-on-error") is True, step.get("name") or step.get("uses")
        assert step.get("timeout-minutes"), step.get("name") or step.get("uses")
    # The steps' budgets fit the job's, so a hung step never times the job out red.
    assert budget < job["timeout-minutes"]
