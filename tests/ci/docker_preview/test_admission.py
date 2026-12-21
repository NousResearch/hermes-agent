"""One active preview per pull request: ``admission.decide`` and the ``admit`` step.

A run of this workflow is "active" for PR N when it is another attempt-1 ``issue_comment`` run
titled for N, still unfinished, whose attempt-1 ``Admit PR #N`` job concluded ``success`` and a
re-read still shows it unfinished on attempt 1. Anything the check cannot establish fails closed
("unavailable"); it never proceeds on doubt. Requests go through ``comment_fakes.Canned``.
"""
from __future__ import annotations

import pytest

from scripts.ci.docker_preview import admission
from tests.ci.docker_preview import comment_fakes as fakes
from tests.ci.docker_preview.comment_fakes import (
    PR,
    RUN_ID,
    STATUSES,
    Canned,
    Clock,
    admit,
    job,
    jobs_path,
    list_path,
    run,
    run_path,
    world,
)

OTHER = 4999
OTHER_URL = f"https://github.com/NousResearch/hermes-agent/actions/runs/{OTHER}"
LISTS = [list_path(status) for status in STATUSES]
SELF_ONLY = [*LISTS, jobs_path(RUN_ID)]
BUSY_NOTICE = (f"::notice title=Preview ignored::another preview run for PR #{PR} is in progress: {OTHER_URL}")
MARKER = "FORGED-MARKER"
FORGED = f"\n::notice::{MARKER}"
ERROR = "::error title=Preview not started::"


@pytest.fixture(autouse=True)
def _no_unexpected_requests():
    Canned.instances.clear()
    yield
    assert [call for fetch in Canned.instances for call in fetch.unexpected] == []


def run_admit(tmp_path, fetch, clock=None, **env_overrides):
    env = fakes.base_env(tmp_path, **env_overrides)
    code = admission.main(env, fetch, clock or Clock())
    return code, fakes.outputs(env), env


def active_world(candidate: dict | None = None, *, status="in_progress", jobs=None, reread=None, extra=None):
    """This run plus ``candidate`` (default: run OTHER, admitted and still in progress)."""
    candidate = candidate or run(OTHER)
    return world(
        {"in_progress": [run(RUN_ID)], status: [candidate]} if status != "in_progress"
        else {"in_progress": [run(RUN_ID), candidate]},
        jobs={OTHER: jobs if jobs is not None else [job("auth"), admit()]},
        rereads={OTHER: reread if reread is not None else run(OTHER)},
        extra=extra)


def assert_proceed(code, outputs, capsys):
    assert (code, outputs) == (0, {"decision": "proceed"})
    out = capsys.readouterr().out
    assert "::error" not in out and "::notice" not in out


def assert_unavailable(code, outputs, env, capsys):
    assert (code, outputs) == (1, {"decision": "unavailable"})
    out = capsys.readouterr().out
    lines = [line for line in out.splitlines() if line.startswith(ERROR)]
    assert len(lines) == 1
    assert lines[0] in fakes.summary(env)
    return lines[0]


def test_names():
    assert admission.RUN_NAME_FORMAT.format(pr=1234) == "Docker preview PR #1234"
    assert admission.ADMIT_JOB_FORMAT.format(pr=1234) == "Admit PR #1234"


# ── AD-env ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("name", "value"), [
    ("GITHUB_RUN_ATTEMPT", "2"), ("GITHUB_RUN_ATTEMPT", None),
    ("GITHUB_REPOSITORY", "someone/hermes-agent"),
    ("PR", "0"), ("PR", "01"), ("PR", "12345678"), ("PR", "1a"), ("PR", None),
    ("GITHUB_RUN_ID", "0"), ("GITHUB_RUN_ID", "x"), ("GITHUB_RUN_ID", None),
    ("GH_TOKEN", ""), ("GH_TOKEN", None),
])
def test_refuses_before_any_request(tmp_path, capsys, name, value):
    fetch = world()
    code, outputs, _ = run_admit(tmp_path, fetch, **{name: value})
    assert (code, outputs, fetch.calls) == (1, {}, [])
    out = capsys.readouterr().out
    assert "::error" in out
    if name == "GITHUB_RUN_ATTEMPT":
        assert "re-runs post nothing; comment /preview with the full head SHA again" in out


# ── AD-shape, AD-proceed, AD-busy ────────────────────────────────────────────


def test_request_shape(tmp_path):
    fetch = world()
    run_admit(tmp_path, fetch)
    assert fetch.calls == [("GET", path, None) for path in SELF_ONLY]
    assert LISTS[0] == ("/repos/NousResearch/hermes-agent/actions/workflows/docker-preview.yml/runs"
                        "?event=issue_comment&status=in_progress&per_page=100&page=1")
    assert jobs_path(RUN_ID) == f"/repos/NousResearch/hermes-agent/actions/runs/{RUN_ID}/attempts/1/jobs?per_page=100"


def test_proceed_when_only_this_run_is_listed(tmp_path, capsys):
    fetch = world()
    code, outputs, _ = run_admit(tmp_path, fetch)
    assert_proceed(code, outputs, capsys)
    assert fetch.paths.count(jobs_path(RUN_ID)) == 1  # this run is never a candidate of its own


def test_busy_when_another_admitted_run_is_active(tmp_path, capsys):
    fetch = active_world()
    code, outputs, _ = run_admit(tmp_path, fetch)
    assert (code, outputs) == (1, {"decision": "busy", "active-run-id": str(OTHER)})
    lines = capsys.readouterr().out.splitlines()
    assert BUSY_NOTICE in lines
    assert f"candidate run {OTHER}: attempt 1, run status in_progress, admit job completed/success" in lines
    assert fetch.paths == [*SELF_ONLY, jobs_path(OTHER), run_path(OTHER)]


def test_decide_returns_the_decision():
    decision = admission.decide(pr=PR, run_id=RUN_ID, fetch=active_world(), clock=Clock())
    assert (decision.kind, decision.active_run_id) == ("busy", OTHER)
    decision = admission.decide(pr=PR, run_id=RUN_ID, fetch=world(), clock=Clock())
    assert (decision.kind, decision.active_run_id) == ("proceed", None)


@pytest.mark.parametrize("status", ["queued", "waiting", "pending", "requested"])
def test_busy_for_a_candidate_listed_under_any_unfinished_status(tmp_path, status):
    fetch = active_world(run(OTHER, status=status), status=status, reread=run(OTHER, status=status))
    code, outputs, _ = run_admit(tmp_path, fetch)
    assert (code, outputs) == (1, {"decision": "busy", "active-run-id": str(OTHER)})


# ── conjuncts: each alone false → not active → proceed ──────────────────────


@pytest.mark.parametrize("candidate", [
    pytest.param(run(OTHER, status="completed"), id="b-completed-in-an-in_progress-page"),
    pytest.param(run(OTHER, event="push"), id="c-push"),
    pytest.param(run(OTHER, event="pull_request"), id="c-pull_request-with-a-forged-title-and-admit-job"),
    pytest.param(run(OTHER, title=f"Docker preview PR #{PR}5"), id="d-other-pr"),
    pytest.param(run(OTHER, title=f"docker preview pr #{PR}"), id="d-case"),
    pytest.param(run(OTHER, title=f"Docker preview PR #{PR} "), id="d-trailing-space"),
    pytest.param(run(OTHER, attempt=2), id="e-attempt-2"),
])
def test_listing_conjuncts(tmp_path, capsys, candidate):
    fetch = active_world(candidate)  # its jobs show an admitted run and the re-read says unfinished
    code, outputs, _ = run_admit(tmp_path, fetch)
    assert_proceed(code, outputs, capsys)
    assert fetch.paths == SELF_ONLY


@pytest.mark.parametrize("jobs", [
    pytest.param([job("auth"), admit(conclusion="failure")], id="failure"),
    pytest.param([job("auth"), admit(conclusion="skipped")], id="skipped"),
    pytest.param([job("auth"), admit(conclusion="cancelled")], id="cancelled"),
    pytest.param([job("auth"), admit(status="queued", conclusion=None)], id="admit-queued"),
    pytest.param([job("auth"), admit(status="waiting", conclusion=None)], id="admit-waiting"),
    pytest.param([job("auth"), admit(status="pending", conclusion=None)], id="admit-pending"),
    pytest.param([job("auth"), admit(status="requested", conclusion=None)], id="admit-requested"),
    pytest.param([job("auth"), admit(pr=4321)], id="admit-of-another-pr"),
    pytest.param([job("auth"), job("plan")], id="no-admit-job"),
    pytest.param([], id="no-jobs"),
])
def test_admit_job_conjunct(tmp_path, capsys, jobs):
    fetch = active_world(jobs=jobs)
    code, outputs, _ = run_admit(tmp_path, fetch)
    assert_proceed(code, outputs, capsys)
    assert fetch.paths == [*SELF_ONLY, jobs_path(OTHER)]


@pytest.mark.parametrize("admit_job", [
    pytest.param(admit(status="in_progress", conclusion=None), id="in_progress"),
    pytest.param(admit(status="running", conclusion=None), id="unknown-status"),
    pytest.param(admit(status=None, conclusion=None), id="status-null"),
])
def test_candidate_admit_job_running_or_unknown_fails_closed(tmp_path, capsys, admit_job):
    fetch = active_world(jobs=[job("auth"), admit_job])
    code, outputs, env = run_admit(tmp_path, fetch)
    assert_unavailable(code, outputs, env, capsys)
    assert run_path(OTHER) not in fetch.paths


@pytest.mark.parametrize("reread", [
    pytest.param(run(OTHER, status="completed"), id="completed"),
    pytest.param(run(OTHER, attempt=2), id="attempt-2"),
])
def test_reread_conjunct(tmp_path, capsys, reread):
    fetch = active_world(reread=reread)
    code, outputs, _ = run_admit(tmp_path, fetch)
    assert_proceed(code, outputs, capsys)
    assert fetch.paths == [*SELF_ONLY, jobs_path(OTHER), run_path(OTHER)]


# ── a run status outside the six GitHub documents is doubt, never "finished" ──


@pytest.mark.parametrize("listed", [
    pytest.param([run(RUN_ID), run(OTHER, status="weird_new_status")], id="admitted-run-of-this-pr"),
    pytest.param([run(RUN_ID), run(OTHER, status="Queued")], id="case-differs"),
    pytest.param([run(RUN_ID), run(OTHER, status="weird_new_status", title="Docker preview PR #77")],
                 id="run-of-another-pr"),
    pytest.param([run(RUN_ID), run(OTHER, status="weird_new_status", attempt=2)], id="attempt-2"),
    pytest.param([run(RUN_ID, status="weird_new_status")], id="this-run"),
])
def test_listed_run_status_outside_the_documented_set(tmp_path, capsys, listed):
    fetch = world({"in_progress": listed}, jobs={OTHER: [admit()]}, rereads={OTHER: run(OTHER)})
    code, outputs, env = run_admit(tmp_path, fetch)
    assert_unavailable(code, outputs, env, capsys)
    assert fetch.paths == SELF_ONLY


@pytest.mark.parametrize("reread", [
    pytest.param(run(OTHER, status="weird_new_status"), id="unknown"),
    pytest.param(run(OTHER, status="IN_PROGRESS"), id="case-differs"),
    pytest.param(run(OTHER, status=""), id="empty"),
    pytest.param(run(OTHER, status="weird_new_status", attempt=2), id="unknown-on-attempt-2"),
])
def test_reread_run_status_outside_the_documented_set(tmp_path, capsys, reread):
    fetch = active_world(reread=reread)
    code, outputs, env = run_admit(tmp_path, fetch)
    assert_unavailable(code, outputs, env, capsys)
    assert fetch.paths == [*SELF_ONLY, jobs_path(OTHER), run_path(OTHER)]


def test_reread_unknown_status_is_not_passed_over_for_a_later_candidate(tmp_path, capsys):
    fetch = world({"in_progress": [run(RUN_ID), run(OTHER), run(OTHER - 1)]},
                  jobs={OTHER: [admit()], OTHER - 1: [admit()]},
                  rereads={OTHER: run(OTHER), OTHER - 1: run(OTHER - 1, status="weird_new_status")})
    code, outputs, env = run_admit(tmp_path, fetch)
    assert_unavailable(code, outputs, env, capsys)
    assert fetch.paths == [*SELF_ONLY, jobs_path(OTHER - 1), run_path(OTHER - 1)]


# ── AD-closed ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("status", [500, 403, 429, 404, 301, 201])
def test_list_http_error(tmp_path, capsys, status):
    fetch = world(extra={("GET", LISTS[0]): (status, None)})
    code, outputs, env = run_admit(tmp_path, fetch)
    line = assert_unavailable(code, outputs, env, capsys)
    assert f"HTTP {status}" in line
    assert fetch.paths == LISTS[:1]


@pytest.mark.parametrize("answer", [
    pytest.param(OSError("connection reset"), id="transport-exception"),
    pytest.param(TimeoutError("timed out"), id="timeout"),
    pytest.param((200, None), id="body-none"),
    pytest.param((200, []), id="body-list"),
    pytest.param((200, {"total_count": 1}), id="workflow_runs-missing"),
    pytest.param((200, {"total_count": 1, "workflow_runs": {}}), id="workflow_runs-not-a-list"),
    pytest.param((200, {"total_count": "1", "workflow_runs": [run(RUN_ID)]}), id="total_count-str"),
    pytest.param((200, {"total_count": True, "workflow_runs": [run(RUN_ID)]}), id="total_count-bool"),
    pytest.param((200, {"total_count": 1.0, "workflow_runs": [run(RUN_ID)]}), id="total_count-float"),
    pytest.param((200, {"total_count": -1, "workflow_runs": [run(RUN_ID)]}), id="total_count-negative"),
    pytest.param((200, {"workflow_runs": [run(RUN_ID)]}), id="total_count-missing"),
    pytest.param((200, {"total_count": 301, "workflow_runs": [run(RUN_ID)]}), id="total_count-301"),
])
def test_list_unreadable(tmp_path, capsys, answer):
    fetch = world(extra={("GET", LISTS[0]): answer})
    code, outputs, env = run_admit(tmp_path, fetch)
    assert_unavailable(code, outputs, env, capsys)


def without(data: dict, key: str) -> dict:
    return {name: value for name, value in data.items() if name != key}


@pytest.mark.parametrize("bad_run", [
    *(pytest.param(without(run(OTHER), key), id=f"{key}-missing")
      for key in ("id", "status", "event", "display_title", "run_attempt")),
    pytest.param(run(0), id="id-0"),
    pytest.param(run(-4), id="id-negative"),
    pytest.param(run(OTHER, id=True), id="id-bool"),
    pytest.param(run(OTHER, id=str(OTHER)), id="id-str"),
    pytest.param(run(OTHER, attempt=True), id="run_attempt-bool"),
    pytest.param(run(OTHER, attempt=0), id="run_attempt-0"),
    pytest.param(run(OTHER, attempt="1"), id="run_attempt-str"),
    pytest.param(run(OTHER, status=None), id="status-null"),
    pytest.param(run(OTHER, event=None), id="event-null"),
    pytest.param(run(OTHER, title=None, display_title=None), id="display_title-null"),
    pytest.param("run", id="not-an-object"),
])
def test_malformed_run_object(tmp_path, capsys, bad_run):
    fetch = world({"in_progress": [run(RUN_ID), bad_run]})
    code, outputs, env = run_admit(tmp_path, fetch)
    assert_unavailable(code, outputs, env, capsys)


MAX_JSON_INT = 2**53 - 1


@pytest.mark.parametrize("by_status", [
    pytest.param({"in_progress": [run(RUN_ID), run(MAX_JSON_INT + 1, title="Docker preview PR #77")]},
                 id="listed-2^53"),
    pytest.param({"in_progress": [run(RUN_ID)], "queued": [run(2**64, status="queued", title="Docker preview PR #77")]},
                 id="listed-2^64"),
])
def test_listed_run_id_above_the_json_safe_range(tmp_path, capsys, by_status):
    fetch = world(by_status)
    code, outputs, env = run_admit(tmp_path, fetch)
    assert_unavailable(code, outputs, env, capsys)


def test_reread_run_id_above_the_json_safe_range(tmp_path, capsys):
    fetch = active_world(reread=run(MAX_JSON_INT + 1))
    code, outputs, env = run_admit(tmp_path, fetch)
    assert_unavailable(code, outputs, env, capsys)
    assert fetch.paths == [*SELF_ONLY, jobs_path(OTHER), run_path(OTHER)]


def test_largest_json_safe_run_id_is_reported(tmp_path):
    fetch = world({"in_progress": [run(RUN_ID), run(MAX_JSON_INT)]}, jobs={MAX_JSON_INT: [admit()]},
                  rereads={MAX_JSON_INT: run(MAX_JSON_INT)})
    code, outputs, _ = run_admit(tmp_path, fetch)
    assert (code, outputs) == (1, {"decision": "busy", "active-run-id": str(MAX_JSON_INT)})


@pytest.mark.parametrize("answer", [
    pytest.param((500, None), id="500"),
    pytest.param(OSError("reset"), id="exception"),
    pytest.param((200, {"total_count": 101, "jobs": [job("auth"), admit()]}), id="total_count-101"),
    pytest.param((200, {"total_count": True, "jobs": [job("auth"), admit()]}), id="total_count-bool"),
    pytest.param((200, {"total_count": 2, "jobs": {}}), id="jobs-not-a-list"),
    pytest.param((200, {"jobs": [admit()]}), id="total_count-missing"),
    pytest.param((200, None), id="body-none"),
    pytest.param((200, {"total_count": 2, "jobs": [{"status": "completed"}, admit()]}), id="job-name-missing"),
    pytest.param((200, {"total_count": 1, "jobs": [{"name": f"Admit PR #{PR}", "conclusion": "success"}]}),
                 id="job-status-missing"),
    pytest.param((200, {"total_count": 1, "jobs": ["admit"]}), id="job-not-an-object"),
    pytest.param((200, {"total_count": 3, "jobs": [job("auth"), admit(), admit()]}), id="two-admit-jobs"),
    pytest.param((200, {"total_count": 2, "jobs": [job("auth"), admit(conclusion=None)]}),
                 id="admit-completed-conclusion-null"),
    pytest.param((200, {"total_count": 2, "jobs": [job("auth"), admit(conclusion=1)]}),
                 id="admit-completed-conclusion-int"),
])
def test_candidate_jobs_unreadable(tmp_path, capsys, answer):
    fetch = active_world(extra={("GET", jobs_path(OTHER)): answer})
    code, outputs, env = run_admit(tmp_path, fetch)
    assert_unavailable(code, outputs, env, capsys)
    assert run_path(OTHER) not in fetch.paths


@pytest.mark.parametrize("answer", [
    pytest.param((500, None), id="500"),
    pytest.param((404, None), id="404"),
    pytest.param(OSError("reset"), id="exception"),
    pytest.param((200, None), id="body-none"),
    pytest.param((200, without(run(OTHER), "status")), id="status-missing"),
    pytest.param((200, run(OTHER, attempt=True)), id="run_attempt-bool"),
])
def test_reread_unreadable(tmp_path, capsys, answer):
    fetch = active_world(extra={("GET", run_path(OTHER)): answer})
    code, outputs, env = run_admit(tmp_path, fetch)
    assert_unavailable(code, outputs, env, capsys)


def test_deadline_before_the_first_request(tmp_path, capsys):
    fetch = world()
    code, outputs, env = run_admit(tmp_path, fetch, Clock(1000.0, 1121.0))
    assert_unavailable(code, outputs, env, capsys)
    assert fetch.calls == []


def test_deadline_passed_mid_check(tmp_path, capsys):
    fetch = active_world()

    def clock() -> float:  # 121 s pass while the five list requests run
        return 1121.0 if len(fetch.calls) >= 5 else 1000.0

    code, outputs, env = run_admit(tmp_path, fetch, clock)
    assert_unavailable(code, outputs, env, capsys)
    assert fetch.paths == LISTS


def test_at_the_deadline_still_decides(tmp_path, capsys):
    fetch = world()
    code, outputs, _ = run_admit(tmp_path, fetch, Clock(1000.0, 1120.0))
    assert_proceed(code, outputs, capsys)


def test_more_than_30_candidates(tmp_path, capsys):
    candidates = [run(1000 + index) for index in range(31)]
    fetch = world({"in_progress": [run(RUN_ID), *candidates]})
    code, outputs, env = run_admit(tmp_path, fetch)
    assert_unavailable(code, outputs, env, capsys)
    assert fetch.paths == SELF_ONLY


def test_30_candidates_are_checked(tmp_path, capsys):
    candidates = [run(1000 + index) for index in range(30)]
    fetch = world({"in_progress": [run(RUN_ID), *candidates]},
                  jobs={1000 + index: [job("auth"), admit(conclusion="failure")] for index in range(30)})
    code, outputs, _ = run_admit(tmp_path, fetch)
    assert_proceed(code, outputs, capsys)
    assert fetch.paths == [*SELF_ONLY, *(jobs_path(1000 + index) for index in range(30))]


# ── AD-self ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("listed", "own_jobs"), [
    pytest.param([run(OTHER, title="Docker preview PR #77")], None, id="own-run-absent"),
    pytest.param([run(RUN_ID, title=f"Docker preview PR #{PR + 1}")], None, id="own-title-differs"),
    pytest.param([run(RUN_ID, title="Docker preview image")], None, id="own-title-unevaluated"),
    pytest.param([run(RUN_ID, attempt=2)], None, id="own-attempt-2"),
    pytest.param([run(RUN_ID)], [job("auth")], id="own-admit-job-missing"),
    pytest.param([run(RUN_ID)], [job("auth"), admit(pr=PR + 1, status="in_progress", conclusion=None)],
                 id="own-admit-job-of-another-pr"),
    pytest.param([run(RUN_ID)], [job("auth"), admit()], id="own-admit-job-completed"),
    pytest.param([run(RUN_ID)], [job("auth"), admit(status="queued", conclusion=None)], id="own-admit-job-queued"),
    pytest.param([run(RUN_ID)], [admit(status="in_progress", conclusion=None)] * 2, id="own-admit-job-twice"),
])
def test_self_check(tmp_path, capsys, listed, own_jobs):
    fetch = world({"in_progress": listed}, jobs={RUN_ID: own_jobs} if own_jobs is not None else None)
    code, outputs, env = run_admit(tmp_path, fetch)
    assert_unavailable(code, outputs, env, capsys)


def test_self_check_comes_before_any_candidate(tmp_path, capsys):
    fetch = active_world(extra={("GET", jobs_path(RUN_ID)): (200, {"total_count": 1, "jobs": [job("auth")]})})
    code, outputs, env = run_admit(tmp_path, fetch)
    assert_unavailable(code, outputs, env, capsys)
    assert fetch.paths == SELF_ONLY


# ── AD-pages ─────────────────────────────────────────────────────────────────


def fillers(count: int, start: int = 10_000) -> list[dict]:
    """Unfinished runs of other pull requests: listed, never candidates."""
    return [run(start + index, title="Docker preview PR #77") for index in range(count)]


@pytest.mark.parametrize(("count", "pages"), [(129, 2), (98, 1), (99, 2), (100, 2), (249, 3), (299, 3)])
def test_pages(tmp_path, capsys, count, pages):
    listed = [*fillers(count), run(RUN_ID)]
    fetch = world({"in_progress": listed})
    code, outputs, _ = run_admit(tmp_path, fetch)
    assert_proceed(code, outputs, capsys)
    assert [path for path in fetch.paths if "status=in_progress" in path] == [
        list_path("in_progress", page) for page in range(1, pages + 1)]


def test_page_bound_is_three(tmp_path, capsys):
    listed = [*fillers(299), run(RUN_ID)]
    fetch = world({"in_progress": listed}, extra={("GET", list_path("in_progress", 4)): (
        200, {"total_count": 300, "workflow_runs": [run(OTHER)]})})
    code, outputs, _ = run_admit(tmp_path, fetch)
    assert_proceed(code, outputs, capsys)
    assert list_path("in_progress", 4) not in fetch.paths


def paged(status: str, pages: list[list[dict]], total_count: int) -> dict:
    """List answers for ``status``: page n holds ``pages[n - 1]`` and claims ``total_count``."""
    return {("GET", list_path(status, number)): (200, {"total_count": total_count, "workflow_runs": runs})
            for number, runs in enumerate(pages, 1)}


@pytest.mark.parametrize(("pages", "total_count", "read"), [
    pytest.param([[run(RUN_ID), *fillers(4)]], 2, 1, id="short-page-of-5-claims-2"),
    pytest.param([[run(RUN_ID), *fillers(99)], fillers(100, 20_000), fillers(100, 30_000), [run(OTHER)]], 120, 2,
                 id="full-pages-claim-120"),
])
def test_more_runs_read_than_total_count(tmp_path, capsys, pages, total_count, read):
    fetch = world(extra=paged("in_progress", pages, total_count))
    code, outputs, env = run_admit(tmp_path, fetch)
    assert_unavailable(code, outputs, env, capsys)
    assert fetch.paths == [list_path("in_progress", page) for page in range(1, read + 1)]


def test_last_page_full_with_fewer_runs_than_total_count(tmp_path, capsys):
    # A run moved between page requests shows up twice, so 299 runs fill the three pages of 300.
    second = fillers(100, 20_000)
    pages = [[run(RUN_ID), *fillers(99)], second, [second[-1], *fillers(99, 30_000)]]
    fetch = world(extra=paged("in_progress", pages, 300))
    code, outputs, env = run_admit(tmp_path, fetch)
    assert_unavailable(code, outputs, env, capsys)
    assert fetch.paths == [list_path("in_progress", page) for page in (1, 2, 3)]


# A short page ends the listing; when the distinct runs read by then are fewer than its
# total_count, the answer itself says runs are missing: it cannot be read as complete.
@pytest.mark.parametrize(("pages", "total_count"), [
    pytest.param([[*fillers(4)]], 5, id="one-short-page-of-4-claims-5"),
    pytest.param([[]], 1, id="empty-page-claims-1"),
    pytest.param([fillers(100), fillers(20, 20_000)], 125, id="full-then-short-page-claim-125"),
    pytest.param([fillers(100), [fillers(100)[-1], *fillers(19, 20_000)]], 120,
                 id="short-last-page-repeats-a-run-claims-120"),
])
def test_a_short_last_page_with_fewer_runs_than_total_count(tmp_path, capsys, pages, total_count):
    fetch = world(extra=paged("queued", pages, total_count))
    code, outputs, env = run_admit(tmp_path, fetch)
    line = assert_unavailable(code, outputs, env, capsys)
    assert "fewer queued runs than its total_count" in line
    assert [path for path in fetch.paths if "status=queued" in path] == [
        list_path("queued", page) for page in range(1, len(pages) + 1)]


def test_a_short_last_page_with_exactly_total_count_runs_proceeds(tmp_path, capsys):
    fetch = world(extra=paged("queued", [fillers(100), fillers(20, 20_000)], 120))
    code, outputs, _ = run_admit(tmp_path, fetch)
    assert_proceed(code, outputs, capsys)


# The jobs list of a candidate or of this run must hold as many jobs as its total_count: one
# left out may be the admit job, and an absent admit job means "not admitted".
@pytest.mark.parametrize("answer", [
    pytest.param((200, {"total_count": 2, "jobs": [job("auth")]}), id="admit-job-left-out"),
    pytest.param((200, {"total_count": 3, "jobs": [job("auth"), admit(conclusion="failure")]}),
                 id="one-of-three-left-out"),
    pytest.param((200, {"total_count": 1, "jobs": [job("auth"), admit()]}), id="more-jobs-than-total_count"),
])
def test_a_candidate_job_list_that_is_not_its_total_count(tmp_path, capsys, answer):
    fetch = active_world(extra={("GET", jobs_path(OTHER)): answer})
    code, outputs, env = run_admit(tmp_path, fetch)
    line = assert_unavailable(code, outputs, env, capsys)
    assert "total_count" in line
    assert run_path(OTHER) not in fetch.paths


def test_this_run_s_job_list_that_is_not_its_total_count(tmp_path, capsys):
    own = [job("auth"), admit(status="in_progress", conclusion=None)]
    fetch = world(extra={("GET", jobs_path(RUN_ID)): (200, {"total_count": 3, "jobs": own})})
    code, outputs, env = run_admit(tmp_path, fetch)
    assert "total_count" in assert_unavailable(code, outputs, env, capsys)


def test_candidate_on_a_later_page(tmp_path):
    listed = [*fillers(150), run(RUN_ID), run(OTHER)]
    fetch = world({"in_progress": listed}, jobs={OTHER: [admit()]}, rereads={OTHER: run(OTHER)})
    code, outputs, _ = run_admit(tmp_path, fetch)
    assert (code, outputs) == (1, {"decision": "busy", "active-run-id": str(OTHER)})


def test_same_run_under_two_statuses_counts_once(tmp_path):
    fetch = world({"in_progress": [run(RUN_ID), run(OTHER)], "queued": [run(OTHER, status="queued")]},
                  jobs={OTHER: [admit()]}, rereads={OTHER: run(OTHER)})
    code, outputs, _ = run_admit(tmp_path, fetch)
    assert (code, outputs) == (1, {"decision": "busy", "active-run-id": str(OTHER)})
    assert fetch.paths.count(jobs_path(OTHER)) == 1


def test_first_listing_of_a_run_wins(tmp_path, capsys):
    # Listed in progress as another PR's run, then again under "queued" with this PR's title.
    fetch = world({"in_progress": [run(RUN_ID), run(OTHER, title="Docker preview PR #77")],
                   "queued": [run(OTHER, status="queued")]},
                  jobs={OTHER: [admit()]}, rereads={OTHER: run(OTHER)})
    code, outputs, _ = run_admit(tmp_path, fetch)
    assert_proceed(code, outputs, capsys)


# ── AD-order ─────────────────────────────────────────────────────────────────


def test_lowest_admitted_candidate_is_reported(tmp_path):
    fetch = world({"in_progress": [run(RUN_ID), run(OTHER), run(OTHER - 1)]},
                  jobs={OTHER: [admit()], OTHER - 1: [admit()]},
                  rereads={OTHER: run(OTHER), OTHER - 1: run(OTHER - 1)})
    code, outputs, _ = run_admit(tmp_path, fetch)
    assert (code, outputs) == (1, {"decision": "busy", "active-run-id": str(OTHER - 1)})
    assert jobs_path(OTHER) not in fetch.paths


def test_a_finished_candidate_does_not_hide_a_later_active_one(tmp_path):
    fetch = world({"in_progress": [run(RUN_ID), run(OTHER), run(OTHER - 1)]},
                  jobs={OTHER: [admit()], OTHER - 1: [admit()]},
                  rereads={OTHER: run(OTHER), OTHER - 1: run(OTHER - 1, status="completed")})
    code, outputs, _ = run_admit(tmp_path, fetch)
    assert (code, outputs) == (1, {"decision": "busy", "active-run-id": str(OTHER)})


# ── no API text in any log, output or summary ───────────────────────────────


def captured(capsys, env) -> str:
    streams = capsys.readouterr()
    return streams.out + streams.err + fakes.summary(env) + open(env["GITHUB_OUTPUT"], encoding="utf-8").read()


def test_forged_run_of_another_event_leaves_no_text_behind(tmp_path, capsys):
    forged = run(OTHER, event="pull_request", status=f"in_progress{FORGED}", title=f"Docker preview PR #{PR}{FORGED}")
    fetch = world({"in_progress": [run(RUN_ID), forged]},
                  jobs={OTHER: [job(f"Admit PR #{PR}{FORGED}", conclusion=FORGED)]}, rereads={OTHER: forged})
    code, outputs, env = run_admit(tmp_path, fetch)
    text = captured(capsys, env)
    assert (code, outputs) == (0, {"decision": "proceed"})
    assert MARKER not in text
    assert f"candidate run {OTHER}: attempt 1, run status invalid, admit job -" in text.splitlines()


def test_admit_conclusion_text_is_never_printed(tmp_path, capsys):
    fetch = active_world(jobs=[admit(conclusion=FORGED)])
    code, outputs, env = run_admit(tmp_path, fetch)
    text = captured(capsys, env)
    assert (code, outputs) == (0, {"decision": "proceed"})
    assert MARKER not in text
    assert f"candidate run {OTHER}: attempt 1, run status in_progress, admit job completed/invalid" in text.splitlines()


def test_unavailable_detail_carries_no_api_text(tmp_path, capsys):
    fetch = world(extra={("GET", LISTS[0]): (200, {"total_count": FORGED, "workflow_runs": [FORGED]})})
    code, outputs, env = run_admit(tmp_path, fetch)
    text = captured(capsys, env)
    assert (code, outputs) == (1, {"decision": "unavailable"})
    assert MARKER not in text
