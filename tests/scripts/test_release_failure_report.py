"""Auto-waived test legs: the failure report, the infra-only rerun, and the publish decision.

A red test leg leaves the run publishable, with a report a person reads before choosing to
publish; ``release.py publish`` refuses without ``--accept-waived`` and the sequencer never
autopublishes such an attempt. Only an infrastructure red reruns, once.
"""
import json
import subprocess

import pytest

from scripts.releases import failure_report, lanes as lane_set, stable, waiver
from scripts.releases.sequencer import infra_red, plan

LEG = "Full CI pipeline / Python tests / Run tests (1/6)"
SHARD = "Full CI pipeline / Desktop core E2E / Desktop core E2E (Linux, 4/6)"
BUILD = "Build signed release candidates (win32-x64) / bundled win32-x64 (win32-x64, windows)"
PLANNER = "Full CI pipeline / Python tests / e2e-upgrade-plan"
RUN_ID = 777
AUTO = waiver.Ruling(waiver.Verdict.AUTO_LEG)
BLOCK = waiver.Ruling(waiver.Verdict.BLOCKING)
COMMIT = "c" * 40
PYTEST_LOG = """2026-12-08T09:40:00.0000000Z ============ test session starts ============
2026-12-08T09:41:00.0000000Z tests/e2e/test_chat.py::test_reply FAILED
2026-12-08T09:41:01.0000000Z     def test_reply():
2026-12-08T09:41:01.0000000Z >       assert reply == "pong"
2026-12-08T09:41:01.0000000Z E       AssertionError: assert 'ping' == 'pong'
2026-12-08T09:41:02.0000000Z ##[error]Process completed with exit code 1.
"""


def _row(name: str, step: str = "Run e2e tests", job_id: int = 1, conclusion: str = "failure") -> dict:
    return {"name": name, "conclusion": conclusion, "id": job_id, "html_url": f"https://example.test/job/{job_id}",
            "steps": [{"name": "Set up job", "conclusion": "success",
                       "started_at": "2026-12-08T09:39:00Z", "completed_at": "2026-12-08T09:40:00Z"},
                      {"name": step, "conclusion": conclusion,
                       "started_at": "2026-12-08T09:40:00Z", "completed_at": "2026-12-08T09:41:02Z"}]}


def test_the_excerpt_starts_at_the_first_failing_assertion_and_drops_timestamps():
    text = failure_report.excerpt(PYTEST_LOG)
    assert "AssertionError: assert 'ping' == 'pong'" in text
    assert "2026-12-08T" not in text and "exit code 1" not in text.splitlines()[0]
    # No assertion: the last real error line; nothing at all: empty, never an exception.
    assert failure_report.excerpt("x\n##[error]Invoke-WebRequest: content-length mismatch\n") \
        .endswith("content-length mismatch")
    assert failure_report.excerpt("") == ""


@pytest.mark.parametrize(("step", "log", "infra"), [
    ("Run ./.github/actions/setup-pm", "", True),
    ("Set up job", "", True),
    ("Checkout code", "", True),
    ("", "", True),  # no step failed: the runner was lost
    ("Stage macOS packages and feed inputs to R2", "2026-12-08T09:41:02.1739980Z TimeoutError: Operation timed out", True),
    ("Fetch one exact downloadable artifact", "2026-12-08T09:41:00Z curl: (7) Failed to connect to releases.astral.sh", True),
    ("Build and package", "error TS2304: Cannot find name 'x'", False),
    ("Run e2e tests", PYTEST_LOG, False),
])
def test_infra_is_a_red_that_never_reached_its_work_or_one_the_network_explains(step, log, infra):
    row = _row(BUILD, step) if step else {"name": BUILD, "conclusion": "failure", "steps": []}
    assert failure_report.infra(row, log) is infra


def test_only_network_errors_in_the_failed_build_step_can_trigger_a_rerun():
    row = _row(BUILD, "Build and package")
    row["steps"].append({"name": "Post Restore cache", "conclusion": "success",
                         "started_at": "2026-12-08T09:41:02Z", "completed_at": "2026-12-08T09:41:05Z"})

    def reruns(log):
        return infra_red([row], lambda _: log)

    # Setup recovered in the second the build started. The build itself printed nothing.
    assert not reruns("2026-12-08T09:40:00.050Z Warning: 502 Bad Gateway while restoring cache\n")
    assert not reruns("2026-12-08T09:39:59Z ECONNRESET\n2026-12-08T09:41:03Z ETIMEDOUT\n")
    assert not reruns("Failed to connect to the cache\n")
    exit_line = "2026-12-08T09:41:02.190Z ##[error]Process completed with exit code 1.\n"
    post = "2026-12-08T09:41:02.300Z Warning: 503 Service Unavailable\n"
    assert not reruns(exit_line + post)
    assert not reruns(post)
    later_exit = "2026-12-08T09:41:02.800Z ##[error]Process completed with exit code 1.\n"
    assert not reruns("2026-12-08T09:41:01Z ##[error]Invalid configuration\n" + post + later_exit)
    assert not reruns("2026-12-08T09:41:02.100Z ##[error]Invalid configuration\n" + post + later_exit)
    assert not reruns("2026-12-08T09:41:02.210Z Post job cleanup.\n" + post + later_exit)
    # The staging timeout and runner exit can both precede cleanup in that same second.
    assert reruns("2026-12-08T09:41:02.1739980Z TimeoutError: Operation timed out\n" + exit_line)
    assert reruns("2026-12-08T09:41:02.100Z ##[error]502 Bad Gateway\n")
    row["steps"][1]["completed_at"] = None
    assert not reruns("2026-12-08T09:41:01Z Operation timed out\n")


def test_shared_start_error_blocks_shared_end_rerun(monkeypatch):
    def bounded_row(prev_end="2026-12-08T09:40:00Z", end="2026-12-08T09:41:02Z",
                    next_start="2026-12-08T09:41:02Z"):
        row = _row(BUILD, "Build and package")
        row["steps"][0]["completed_at"] = prev_end
        row["steps"][1]["completed_at"] = end
        row["steps"].append({"name": "Post Restore cache", "conclusion": "success",
                             "started_at": next_start, "completed_at": "2026-12-08T09:41:05Z"})
        return row

    row = bounded_row()
    shared_end = ("2026-12-08T09:41:02.300Z Warning: 503 Service Unavailable\n"
                  "2026-12-08T09:41:02.800Z ##[error]Process completed with exit code 1.\n")
    # Any ##[error] in the shared start second (including a process-exit marker or network error)
    # never triggers a rerun itself and suppresses trusting a shared-end warning + exit.
    assert not infra_red([row], lambda _: "2026-12-08T09:40:00.800Z ##[error]Invalid configuration\n" + shared_end)
    assert not infra_red([row], lambda _: "2026-12-08T09:40:00.800Z ##[error]Invalid configuration\n"
                                          "2026-12-08T09:41:02.100Z ##[error]502 Bad Gateway\n")
    assert not infra_red([row], lambda _: "2026-12-08T09:40:00.800Z ##[error]Process completed with exit code 1.\n"
                                          + shared_end)
    assert not infra_red([row], lambda _: "2026-12-08T09:40:00.800Z ##[error]502 Bad Gateway\n" + shared_end)
    # ANSI-coloured shared-start ##[error] is stripped by fetch_log before classification.
    coloured = "2026-12-08T09:40:00.800Z \x1b[31m##[error]Invalid configuration\x1b[0m\n" + shared_end
    monkeypatch.setattr(failure_report.subprocess, "run",
                        lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0, coloured, ""))
    assert not infra_red([row], lambda job_id: failure_report.fetch_log("example/project", job_id, sleep=lambda _: None))
    # Strictly earlier (second < start) ##[error] belongs to the preceding step, not this one.
    unshared_prev = bounded_row(prev_end="2026-12-08T09:39:59Z")
    assert infra_red([unshared_prev], lambda _: "2026-12-08T09:39:59.900Z ##[error]Invalid configuration\n" + shared_end)
    # A non-error warning in the shared start second leaves later network evidence intact.
    start_warn = "2026-12-08T09:40:00.050Z Warning: 502 Bad Gateway while restoring cache\n"
    assert infra_red([row], lambda _: start_warn + "2026-12-08T09:41:01Z TimeoutError: Operation timed out\n")
    assert infra_red([row], lambda _: start_warn + shared_end)
    # A failed step sharing the same single second with both neighbours stays conservative.
    same_second = bounded_row(end="2026-12-08T09:40:00Z", next_start="2026-12-08T09:40:00Z")
    assert not infra_red([same_second], lambda _: "2026-12-08T09:40:00.100Z ##[error]502 Bad Gateway\n")
    # A multi-second step with no earlier lines still stops at a following step's Run header.
    assert not infra_red([row], lambda _: "2026-12-08T09:41:02.010Z ##[group]Run actions/cache@v4\n" + shared_end)
    # A sub-second step starting after the previous step skips only its own opening Run header.
    fast_row = bounded_row(prev_end="2026-12-08T09:39:59Z", end="2026-12-08T09:40:00Z",
                           next_start="2026-12-08T09:40:00Z")
    fast_head = ("2026-12-08T09:40:00.010Z ##[group]Run python scripts/stage.py\n"
                 "2026-12-08T09:40:00.011Z shell: /usr/bin/bash -e {0}\n"
                 "2026-12-08T09:40:00.012Z ##[endgroup]\n")
    fast_fail = ("2026-12-08T09:40:00.100Z TimeoutError: Operation timed out\n"
                 "2026-12-08T09:40:00.150Z ##[error]Process completed with exit code 1.\n")
    assert infra_red([fast_row], lambda _: fast_head + fast_fail + "2026-12-08T09:40:00.200Z Post job cleanup.\n")
    assert not infra_red([fast_row], lambda _: fast_head + "2026-12-08T09:40:00.050Z ##[group]Run ./next.sh\n"
                                               + fast_fail)
    assert not infra_red([fast_row], lambda _: "2026-12-08T09:40:00.005Z error TS2304\n"
                                               "2026-12-08T09:40:00.050Z ##[group]Run ./next.sh\n" + fast_fail)
    assert not infra_red([fast_row], lambda _: "2026-12-08T09:40:00.010Z Post job cleanup.\n" + fast_fail)
    # Echoed script source inside the opening Run group is ignored until ##[endgroup].
    echo_head = ("2026-12-08T09:40:00.010Z ##[group]Run if true; then\n"
                 "2026-12-08T09:40:00.011Z   echo \"::error::Operation timed out: waiting\"\n"
                 "2026-12-08T09:40:00.012Z ##[endgroup]\n")
    fast_exit = "2026-12-08T09:40:00.150Z ##[error]Process completed with exit code 1.\n"
    assert not infra_red([fast_row], lambda _: echo_head + fast_exit)
    assert infra_red([fast_row], lambda _: echo_head + fast_fail)
    # Unclosed opening Run group stops immediately at cleanup or a second Run header.
    unclosed = "2026-12-08T09:40:00.010Z ##[group]Run python scripts/stage.py\n"
    assert not infra_red([fast_row], lambda _: unclosed + fast_fail)
    assert not infra_red([fast_row], lambda _: unclosed + "2026-12-08T09:40:00.020Z Post job cleanup.\n"
                                               "2026-12-08T09:40:00.021Z ##[endgroup]\n" + fast_fail)
    assert not infra_red([fast_row], lambda _: unclosed + "2026-12-08T09:40:00.020Z ##[group]Run ./next.sh\n"
                                               "2026-12-08T09:40:00.021Z ##[endgroup]\n" + fast_fail)
    # A literal ##[error] inside the echoed Run group neither triggers nor suppresses a real timeout after it.
    err_head = ("2026-12-08T09:40:00.010Z ##[group]Run cat <<'EOF'\n"
                "2026-12-08T09:40:00.011Z ##[error]Operation timed out\n"
                "2026-12-08T09:40:00.012Z ##[endgroup]\n")
    assert not infra_red([fast_row], lambda _: err_head + fast_exit)
    assert infra_red([fast_row], lambda _: err_head + fast_fail)


def test_passing_check_output_that_spans_the_setup_boundary_is_not_infra():
    row = _row(BUILD, "Build and package")
    log = ("2026-12-08T09:40:00.500Z ##[group]PASS tests-js :: check (1.0s)\n"
           "2026-12-08T09:40:01Z stderr | simulated ECONNRESET\n"
           "2026-12-08T09:40:02Z ##[endgroup]\n"
           "2026-12-08T09:41:01Z ##[error]Invalid configuration\n")
    failure, = failure_report.collect([row], {BUILD: BLOCK}, read_log=lambda _: log)
    assert not failure.infra
    assert "Invalid configuration" in failure.excerpt
    assert failure_report.infra(row, log + "2026-12-08T09:41:02Z fatal: Connection reset by peer\n")


def test_only_a_blocking_infra_red_reruns_and_auto_waived_legs_never_do():
    reads = []

    def read(job_id):
        reads.append(job_id)
        return {2: "error TS2304", 3: "2026-12-08T09:41:00Z Failed to connect to releases.astral.sh"}.get(job_id, "")

    gate = {"name": "Stable release is green", "conclusion": "failure", "id": 9, "steps": []}
    # Only a red test leg: nothing blocks, nothing reruns, and its log is not read for this.
    assert not infra_red([_row(LEG, job_id=1), gate], read) and reads == []
    assert not infra_red([_row(BUILD, "Build and package", 2), _row(LEG, job_id=1), gate], read)
    assert infra_red([_row(BUILD, "Stage packages", 3), _row(LEG, job_id=1), gate], read)
    # A summary gate that died in its own checkout, with nothing upstream red, reruns; one
    # that failed its gate step is never its own cause.
    lost_runner = _row("All release acceptance checks pass", "Run useblacksmith/checkout@v1", 9)
    assert infra_red([lost_runner], read)
    assert not infra_red([_row("All release acceptance checks pass", "Run python -m scripts.releases.stable gate", 9)], read)


def test_relabelling_a_verdict_changes_only_the_report_text(monkeypatch):
    """The rerun decision and the blocked banner read the policy verdict, never its label."""
    rows = [_row(BUILD, "Stage packages", 3), _row(LEG, job_id=1)]
    read = {3: "2026-12-08T09:41:00Z Failed to connect to releases.astral.sh"}.get
    monkeypatch.setattr(failure_report, "LABELS", {**failure_report.LABELS, waiver.Verdict.BLOCKING: "Hard stop",
                                                   waiver.Verdict.AUTO_LEG: "BLOCKING-looking leg"})
    assert infra_red(rows, lambda job_id: read(job_id, ""))
    failures = [failure_report.Failure(LEG, "failure", "u1", "Run e2e tests", "", False, AUTO)]
    assert "Blocked by" not in failure_report.markdown(failures, title="t", auto=[LEG])
    failures.append(failure_report.Failure(BUILD, "failure", "u2", "Stage packages", "", True, BLOCK))
    assert "Blocked by 1 job" in failure_report.markdown(failures, title="t", auto=[LEG])
    assert [item["verdict"] for item in failure_report.document(
        failures, run_id=1, run_attempt=1, claim_tag="c", auto=[LEG], blocking={})["failures"]] == [
        "BLOCKING-looking leg", "Hard stop"]


def test_a_blocked_run_never_reads_green_and_lost_coverage_is_reported():
    failures = [failure_report.Failure(LEG, "failure", "u1", "Run e2e tests", "", False, AUTO),
                failure_report.Failure(BUILD, "failure", "u2", "Build and package", "", False, BLOCK)]
    text = failure_report.markdown(failures, title="t", auto=[LEG], lost={"install-e2e": ["windows"]})
    assert "Blocked by 1 job" in text and "Green with" not in text and "--accept-waived" not in text
    assert "COVERAGE LOST** in install-e2e: no leg passed for windows" in text
    assert failure_report.document(failures, run_id=1, run_attempt=1, claim_tag="c", auto=[LEG], blocking={},
                                   lost={"install-e2e": ["windows"]})["coverageLost"] == {"install-e2e": ["windows"]}


@pytest.mark.parametrize("legacy", [False, True])
def test_coloured_job_log_reaches_the_classifier_as_plain_text(monkeypatch, legacy):
    def gh(argv, **kwargs):
        if legacy and "--allow-escape-sequences" in argv:
            return subprocess.CompletedProcess(argv, 1, "", "unknown flag: --allow-escape-sequences")
        if not legacy and "--allow-escape-sequences" not in argv:
            return subprocess.CompletedProcess(argv, 1, "", "the response contains terminal escape sequences")
        coloured = "2026-12-08T09:41:01Z \x1b[31mTimeoutError: Operation timed out\x1b[0m\n"
        return subprocess.CompletedProcess(argv, 0, coloured, "")

    monkeypatch.setattr(failure_report.subprocess, "run", gh)
    log = failure_report.fetch_log("example/project", 7, sleep=lambda _: None)
    assert failure_report.infra(_row(BUILD, "Stage packages"), log)
    assert failure_report.excerpt(log) == "TimeoutError: Operation timed out"


def test_a_slow_log_service_leaves_an_empty_excerpt_instead_of_holding_the_gate(monkeypatch):
    import threading

    release = threading.Event()
    monkeypatch.setattr(failure_report, "REPORT_DEADLINE", 0.05)
    rows = [_row(BUILD, "Build and package", 2), _row(LEG, job_id=1)]
    verdict = {BUILD: BLOCK, LEG: AUTO}
    try:
        failures = failure_report.collect(rows, verdict, read_log=lambda job_id: release.wait() and "")
    finally:
        release.set()
    assert [item.excerpt for item in failures] == ["", ""]


def test_verdicts_separate_auto_waived_legs_from_blocking_jobs():
    jobs = {LEG: "failure", SHARD: "failure", BUILD: "failure", "Full CI pipeline / All required checks pass (v2)":
            "failure", "All release acceptance checks pass": "failure"}
    verdict = waiver.verdicts(jobs, [], RUN_ID)
    assert verdict[LEG] == verdict[SHARD] == AUTO
    assert verdict["Full CI pipeline / All required checks pass (v2)"].verdict is waiver.Verdict.AGGREGATOR
    assert verdict[BUILD].verdict is waiver.Verdict.BLOCKING
    assert "All release acceptance checks pass" not in verdict  # summary gates only repeat upstream
    # A red planner means the tests never ran: its caller blocks, nothing under it is auto-waived.
    planned = waiver.verdicts({PLANNER: "failure", LEG: "failure"}, [], RUN_ID)
    assert {ruling.verdict for ruling in planned.values()} == {waiver.Verdict.BLOCKING}
    assert waiver.auto_waived({PLANNER: "failure", LEG: "failure"}, [], RUN_ID) == []


def _gate_env(tmp_path) -> dict:
    needs = {name: {"result": "success"} for name in ("admit", "ci", "candidates-win32-x64")}
    needs["ci"]["result"] = "failure"
    return {"RELEASE_NEEDS": json.dumps(needs), "LANES": json.dumps(lane_set.flags(lane_set.DEFAULT)),
            "POLICY": "stable", "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
            "GITHUB_REPOSITORY": "example/hermes-agent", "GITHUB_RUN_ID": str(RUN_ID), "GITHUB_RUN_ATTEMPT": "1",
            "RELEASE_COMMIT": COMMIT, "RELEASE_CLAIM_TAG": "rc.1-v0.22.1",
            "FAILURE_REPORT_DIR": str(tmp_path / "report")}


def _listing(rows):
    def run(argv):
        if "/git/matching-refs/tags/" in argv[2]:
            return "[]"
        assert argv[:3] == ["gh", "api", "--paginate"] and f"/runs/{RUN_ID}/jobs" in argv[3], argv
        return "".join(json.dumps(row) + "\n" for row in rows)
    return run


def test_the_acceptance_gate_passes_a_red_test_leg_and_writes_the_failure_report(tmp_path):
    env = _gate_env(tmp_path)
    rows = [_row(LEG, job_id=5), _row("Full CI pipeline / All required checks pass (v2)", "Evaluate", 6)]
    stable.gate(["admit", "ci", "candidates-win32-x64"], env, run=_listing(rows),
                read_log=lambda job_id: PYTEST_LOG if job_id == 5 else "")
    report = json.loads((tmp_path / "report" / "failure-report.json").read_text())
    assert report["autoWaived"] == [LEG] and report["runId"] == RUN_ID and report["claimTag"] == "rc.1-v0.22.1"
    leg = next(item for item in report["failures"] if item["name"] == LEG)
    assert leg["url"] == "https://example.test/job/5" and leg["step"] == "Run e2e tests"
    assert "AssertionError: assert 'ping' == 'pong'" in leg["excerpt"] and leg["verdict"] == "auto-waived test leg"
    summary = (tmp_path / "summary.md").read_text()
    assert "Green with 1 auto-waived test failure" in summary and "--accept-waived" in summary

    # The same gate with a red build blocks, and its report names the build first.
    rows.append(_row(BUILD, "Build and package", 7))
    env["RELEASE_NEEDS"] = json.dumps({**json.loads(env["RELEASE_NEEDS"]),
                                       "candidates-win32-x64": {"result": "failure"}})
    with pytest.raises(ValueError, match="candidates-win32-x64=failure"):
        stable.gate(["admit", "ci", "candidates-win32-x64"], env, run=_listing(rows), read_log=lambda job_id: "")
    report = json.loads((tmp_path / "report" / "failure-report.json").read_text())
    assert report["failures"][0]["name"] == BUILD and report["failures"][0]["verdict"].startswith("BLOCKING")


def _claim(version: str, state: str = "green", auto: tuple[str, ...] = (), autopublish: bool = False) -> dict:
    return {"version": version, "state": state, "autopublish": autopublish, "auto_waived": list(auto)}


def test_an_attempt_with_auto_waived_legs_publishes_only_on_an_accepting_request():
    held = [_claim("0.22.1", auto=(LEG,), autopublish=True)]
    assert plan(held, head="0.22.0") == []
    assert plan(held, head="0.22.0", requested_version="0.22.1") == []
    assert plan(held, head="0.22.0", requested_version="0.22.1", accept_waived=True) == [
        {"flip": "0.22.1"}, {"advance": "0.22.1"}]
    # A later green claim never flushes a held one past its report.
    chain = [_claim("0.22.1", auto=(LEG,)), _claim("0.22.2")]
    assert plan(chain, head="0.22.0", requested_version="0.22.2", accept_waived=True) == []
    # An attempt with no auto-waived legs is unchanged.
    assert plan([_claim("0.22.1", autopublish=True)], head="0.22.0") == [{"flip": "0.22.1"}, {"advance": "0.22.1"}]


def test_publish_prints_the_report_and_needs_accept_waived_to_dispatch():
    from scripts.releases.entrypoint import ReleaseRefused, publish, publish_steps

    dispatched = []
    state = {"auto": [LEG], "report": "## Failure report\n| Job |", "run_url": "https://example.test/runs/777"}
    with pytest.raises(ReleaseRefused, match="--accept-waived") as refused:
        publish("0.22.1", repository="example/hermes-agent", dispatch=dispatched.append, state=lambda: state)
    assert "## Failure report" in str(refused.value) and dispatched == []

    result = publish("0.22.1", repository="example/hermes-agent", dispatch=dispatched.append,
                     state=lambda: state, accept_waived=True)
    assert dispatched == [["gh", "workflow", "run", "stable-release-publication.yml", "--repo", "example/hermes-agent",
                           "--raw-field", "version=0.22.1", "--raw-field", "accept-waived=true"]]
    printed = publish_steps({**result, "run_url": ""})
    assert printed.startswith("## Failure report") and "Accepted 1 auto-waived test failure" in printed

    # Nothing auto-waived: the dispatch is exactly the plain request, and no flag is needed.
    dispatched.clear()
    publish("0.22.1", repository="example/hermes-agent", dispatch=dispatched.append,
            state=lambda: {"auto": [], "report": ""})
    assert dispatched == [["gh", "workflow", "run", "stable-release-publication.yml", "--repo", "example/hermes-agent",
                           "--raw-field", "version=0.22.1"]]
