"""A stable run turns publishable once every job whose output ships passed, while its tests run.

``Stable release is publishable`` passes after the builds, signing, staging, smokes, Docker
and the versioned bundle publish. The sequencer reads a run still in progress whose
publishable gate passed as green with its unfinished test jobs pending; only
``release.py publish --accept-pending`` ships it, autopublish never does, and the report it
prints lists every pending and every failed test job.
"""
import json

import pytest

from scripts.releases import waiver
from scripts.releases.sequencer import classify_runs, discover, plan
from tests.scripts.test_release_sequencer import _claim_message, _discover_run

LEG = "Windows signed-package acceptance / windows-arm64 / acceptance"
FAILED_LEG = "Full CI pipeline / Python tests / Run tests (1/6)"
BUILD = "Build signed release candidates (win32-x64) / bundled win32-x64 (win32-x64, windows)"
COMMIT = "c" * 40
CLAIM = "rc.1-v0.22.1"
RUN = {"id": 777, "run_attempt": 1, "status": "in_progress", "conclusion": None,
       "head_branch": CLAIM, "head_sha": COMMIT, "html_url": "https://example.test/runs/777"}


def _record(jobs: dict) -> dict:
    tags = {CLAIM: ("1" * 40, COMMIT, _claim_message("0.22.1", 1, COMMIT))}
    draft = {"id": 9, "tag_name": CLAIM, "draft": True, "prerelease": False}
    base = _discover_run(tags, releases=[draft], workflow_runs=[RUN])

    def run(argv):
        if argv[:3] == ["gh", "api", "--paginate"] and "/actions/runs/777/jobs" in argv[3]:
            return "".join(json.dumps({"name": name, "conclusion": result}) + "\n" for name, result in jobs.items())
        return base(argv)
    (record,) = discover("example/hermes-agent", run, read_log=lambda job_id: "")
    return record


def test_a_run_still_testing_is_publishable_once_its_publishable_gate_passed():
    building = {BUILD: None, LEG: None, waiver.PUBLISHABLE: None}
    assert _record(building)["state"] == "running"
    live = {BUILD: "success", LEG: None, FAILED_LEG: "failure", waiver.PUBLISHABLE: "success",
            "Stable release is green": None}
    record = _record(live)
    assert (record["state"], record["pending"], record["auto_waived"]) == ("green", [LEG], [FAILED_LEG])
    # A red publishable gate (a build or smoke failed) never makes a running run publishable.
    assert _record({**live, waiver.PUBLISHABLE: "failure"})["state"] == "running"
    with pytest.raises(ValueError, match="without a draft"):
        classify_runs([RUN], has_draft=False, publishable=True)


def test_a_run_still_finishing_after_its_tests_needs_accept_pending_not_accept_waived():
    # Every test job concluded, one red (a planner: no waiver could excuse it), while
    # acceptance and the final gate still run. Nothing has decided the red is waivable yet.
    finishing = {BUILD: "success", FAILED_LEG: "failure", LEG: "success", waiver.PUBLISHABLE: "success",
                 "All release acceptance checks pass": None, "Stable release is green": None}
    record = _record(finishing)
    assert record["state"] == "green" and record["auto_waived"] == [FAILED_LEG]
    assert record["pending"], "an unfinished run must read as pending"
    assert plan([record], head="0.22.0", requested_version="0.22.1", accept_waived=True) == []
    assert plan([record], head="0.22.0", requested_version="0.22.1", accept_pending=True) == [
        {"flip": "0.22.1"}, {"advance": "0.22.1"}]


def _claim(version: str, *, pending=(), auto=(), autopublish=False) -> dict:
    return {"version": version, "state": "green", "autopublish": autopublish,
            "auto_waived": list(auto), "pending": list(pending)}


def test_only_an_accept_pending_request_ships_a_run_whose_tests_still_run():
    held = [_claim("0.22.1", pending=(LEG,), auto=(FAILED_LEG,), autopublish=True)]
    flip = [{"flip": "0.22.1"}, {"advance": "0.22.1"}]
    assert plan(held, head="0.22.0") == []
    assert plan(held, head="0.22.0", requested_version="0.22.1", accept_waived=True) == []
    assert plan(held, head="0.22.0", requested_version="0.22.1", accept_pending=True) == flip
    # --accept-pending also accepts a finished run's auto-waived legs.
    assert plan([_claim("0.22.1", auto=(FAILED_LEG,))], head="0.22.0", requested_version="0.22.1",
                accept_pending=True) == flip
    # A later green claim never flushes a pending one, and acceptance names one version.
    chain = [_claim("0.22.1", pending=(LEG,)), _claim("0.22.2")]
    assert plan(chain, head="0.22.0", requested_version="0.22.2", accept_pending=True) == []


def test_publish_prints_pending_and_failed_tests_and_needs_accept_pending():
    from scripts.releases.entrypoint import ReleaseRefused, publish, publish_steps

    dispatched = []
    state = {"auto": [FAILED_LEG], "pending": [LEG], "report": "## Failure report\nStill running:\n- " + LEG}
    for flags in ({}, {"accept_waived": True}):
        with pytest.raises(ReleaseRefused, match="--accept-pending") as refused:
            publish("0.22.1", repository="example/hermes-agent", dispatch=dispatched.append,
                    state=lambda: state, **flags)
        assert LEG in str(refused.value) and dispatched == []
    result = publish("0.22.1", repository="example/hermes-agent", dispatch=dispatched.append,
                     state=lambda: state, accept_pending=True)
    assert dispatched == [["gh", "workflow", "run", "stable-release-publication.yml", "--repo", "example/hermes-agent",
                           "--raw-field", "version=0.22.1", "--raw-field", "accept-pending=true"]]
    assert "Accepted 1 still-running test job(s) and 1 failed" in publish_steps({**result, "run_url": ""})


def test_accept_pending_refuses_while_another_publication_pass_is_unfinished():
    # A second --accept-pending pass queued behind a running one must never displace the
    # run's pending `complete` job in `stable-heads`.
    from scripts.releases.entrypoint import ReleaseRefused, publish

    state = {"auto": [], "pending": [LEG], "report": "r"}
    dispatched = []
    runs = [{"databaseId": 1, "status": "in_progress", "url": "https://example.test/runs/1"}]
    with pytest.raises(ReleaseRefused, match="is in_progress"):
        publish("0.22.1", repository="example/hermes-agent", dispatch=dispatched.append,
                inspect=lambda argv: json.dumps(runs), state=lambda: state, accept_pending=True)
    assert dispatched == []
    runs[0]["status"] = "completed"
    publish("0.22.1", repository="example/hermes-agent", dispatch=dispatched.append,
            inspect=lambda argv: json.dumps(runs), state=lambda: state, accept_pending=True)
    assert len(dispatched) == 1


def test_the_pending_report_and_release_note_name_every_pending_and_failed_test():
    from scripts.releases import failure_report

    jobs = {BUILD: "success", LEG: None, FAILED_LEG: "failure", waiver.PUBLISHABLE: "success"}
    verdict = waiver.pending_verdicts(jobs)
    assert {name: failure_report.label(ruling) for name, ruling in verdict.items()} == {
        FAILED_LEG: "failed test job (its caller is still running)"}
    rows = [{"name": name, "conclusion": result} for name, result in jobs.items()]
    text = failure_report.markdown(failure_report.collect(rows, verdict, read_log=lambda job_id: ""),
                                   title="t", auto=waiver.failed_tests(jobs), pending=waiver.pending_tests(jobs))
    assert "Publishable with 1 test job still running and 1 failed" in text
    assert f"- {LEG}" in text and FAILED_LEG in text
    note = waiver.release_note([], [FAILED_LEG], "https://example.test/runs/777", [LEG])
    assert note.endswith(f"> Published before 1 test job finished in [the release run](https://example.test/runs/777): `{LEG}`")
