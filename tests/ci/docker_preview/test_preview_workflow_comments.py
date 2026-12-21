"""The ``/preview`` workflow's PR comments and its one-active-preview-per-PR admission.

``admit`` decides whether another admitted run of the PR is still active; ``ack`` posts the
"started" comment, ``notify`` the one-off "ignored"/"could not start" comment, and ``finish`` edits
the ``ack`` comment when the run ends. These four jobs run only the default-branch tools, fetched
without a token, with ``actions: read`` or ``pull-requests: write`` and nothing else. A PR comment needs
``pull-requests: write``: with ``issues: write`` alone, GitHub refuses the ``GITHUB_TOKEN``'s
``POST /issues/{n}/comments`` on a pull request with HTTP 403, although the endpoint's reference
lists either permission (the first live run, 17 Dec 2026).

Conditions are evaluated with the harness of ``test_preview_workflow`` (implicit ``success()``),
over the whole job graph: each job starts or is skipped given the results before it.
"""
from __future__ import annotations

import itertools
import re
from typing import Any

import pytest

from tests.ci import _gha_expr as gha
from tests.ci.docker_preview.test_preview_workflow import (
    PR,
    RESULTS,
    REPOSITORY,
    WORKFLOW_PATH,
    WORKFLOW_SHA,
    git_calls,
    github,
    job,
    jobs,
    located,
    needs_of,
    out,
    result,
    run_bash,
    runs,
    step,
    step_ids,
    steps,
    strings,
    workflow,
)

COMMENT_JOBS = ("admit", "ack", "notify", "finish")


def spec_of(name: str) -> dict:
    """The job, which must exist (a missing job would otherwise read as one with no condition)."""
    spec = job(name)
    assert spec, f"no job {name}"
    return spec
GH_TOKEN = {"GH_TOKEN": "${{ github.token }}"}

EXPECTED_NEEDS = {
    "auth": [],
    "admit": ["auth"],
    "ack": ["auth", "admit"],
    "notify": ["auth", "admit"],
    "plan": ["auth", "admit"],
    "build": ["auth", "plan"],
    "publish": ["auth", "admit", "plan", "build"],
    "report": ["auth", "admit", "ack", "plan", "build", "publish"],
    "finish": ["auth", "admit", "ack", "plan", "build", "publish", "report"],
}

PERMISSIONS = {
    "auth": {"contents": "read", "pull-requests": "read"},
    "admit": {"actions": "read"},
    "ack": {"pull-requests": "write"},
    "notify": {"pull-requests": "write"},
    "plan": {"contents": "read"},
    "build": {},
    "publish": {"contents": "read", "pull-requests": "read"},
    "report": {"contents": "read"},
    "finish": {"pull-requests": "write"},
}

COMMAND_ENV = {
    "admit": {**GH_TOKEN, "PR": out("auth", "pr")},
    "ack": {**GH_TOKEN, "PR": out("auth", "pr"), "HEAD_SHA": out("auth", "head-sha"),
            "REQUESTER_LOGIN": out("auth", "requester-login")},
    "notify": {**GH_TOKEN, "PR": out("auth", "pr"), "REQUESTER_LOGIN": out("auth", "requester-login"),
               "HEAD_SHA": out("auth", "head-sha"), "AUTH_RESULT": result("auth"),
               "REFUSAL": out("auth", "refusal"), "CURRENT_HEAD": out("auth", "current-head"),
               "ADMIT_RESULT": result("admit"), "DECISION": out("admit", "decision"),
               "ACTIVE_RUN_ID": out("admit", "active-run-id")},
    "finish": {**GH_TOKEN, "COMMENT_ID": out("ack", "comment-id"), "PR": out("auth", "pr"),
               "HEAD_SHA": out("auth", "head-sha"), "REQUESTER_LOGIN": out("auth", "requester-login"),
               "SLIM_TAG": out("plan", "slim-tag"), "DESKTOP_TAG": out("plan", "desktop-tag"),
               "SLIM_OUTCOME": out("publish", "slim-outcome"), "SLIM_DIGEST": out("publish", "slim-digest"),
               "DESKTOP_OUTCOME": out("publish", "desktop-outcome"),
               "DESKTOP_DIGEST": out("publish", "desktop-digest"),
               **{f"{name.upper()}_RESULT": result(name) for name in ("plan", "build", "publish", "report")}},
}

# The shared step that fetches the workflow's own commit, by SHA and without a token.
TRUSTED_RUN = (
    'git init -q "$RUNNER_TEMP/trusted"\n'
    'git -C "$RUNNER_TEMP/trusted" -c core.hooksPath=/dev/null -c protocol.file.allow=never'
    ' fetch -q --depth=1 --no-tags https://github.com/NousResearch/hermes-agent "$WORKFLOW_SHA"\n'
    'git -C "$RUNNER_TEMP/trusted" -c core.hooksPath=/dev/null checkout -q --detach FETCH_HEAD\n'
    'test "$(git -C "$RUNNER_TEMP/trusted" rev-parse HEAD)" = "$WORKFLOW_SHA"\n'
)


# --- graph and permissions -------------------------------------------------------------------

def test_the_job_graph_is_exactly_auth_admit_then_the_build_and_comment_jobs():
    assert {name: needs_of(spec) for name, spec in jobs().items()} == EXPECTED_NEEDS


def test_each_job_has_exactly_its_token_permissions():
    assert {name: spec.get("permissions", "absent") for name, spec in jobs().items()} == PERMISSIONS


def test_the_run_and_the_admission_job_are_named_after_the_pull_request():
    ctx = {"github": github()}
    assert gha.render(workflow().get("run-name", ""), ctx) == f"Docker preview PR #{PR}"
    assert gha.render(job("admit").get("name", ""), ctx) == f"Admit PR #{PR}"


# --- concurrency -----------------------------------------------------------------------------

def test_only_admit_and_publish_join_a_concurrency_group():
    assert "concurrency" not in workflow()
    assert sorted(name for name, spec in jobs().items() if "concurrency" in spec) == ["admit", "publish"]
    assert "cancel-in-progress: true" not in WORKFLOW_PATH.read_text(encoding="utf-8")


def test_admit_decides_one_request_of_a_pr_at_a_time_and_never_cancels_or_drops_one():
    group = job("admit").get("concurrency") or {}
    assert gha.render(group.get("group", ""), {"github": github()}) == f"docker-preview-admit-pr-{PR}"
    assert gha.render(group.get("group", ""), {"github": github(run_id=78)}) == f"docker-preview-admit-pr-{PR}"
    assert group.get("cancel-in-progress") is False
    assert group.get("queue") == "max"


def test_publish_keeps_a_non_queuing_backstop_group_per_pr():
    group = job("publish").get("concurrency") or {}
    assert gha.render(group.get("group", ""), {"github": github()}) == f"docker-preview-publish-pr-{PR}"
    assert group.get("cancel-in-progress") is False
    assert "queue" not in group and group


# --- conditions over the whole graph ----------------------------------------------------------

ORDER = ["auth", "admit", "ack", "notify", "plan", "build", "publish", "report", "finish"]


def ancestors(name: str) -> set[str]:
    found: set[str] = set()
    todo = list(EXPECTED_NEEDS[name])
    while todo:
        parent = todo.pop()
        if parent not in found:
            found.add(parent)
            todo.extend(EXPECTED_NEEDS[parent])
    return found


def produced(name: str, outcome: str, *, decision: str, active_run_id: str, comment_id: str,
             refusal: str = "") -> dict:
    """What a job that ran leaves in ``needs.<job>.outputs``."""
    if name == "admit":
        return {"decision": decision, "active-run-id": active_run_id}
    if name == "auth" and outcome == "failure":
        return {"pr": str(PR), "requester-login": "octocat", "refusal": refusal,
                "current-head": "2" * 40 if refusal else ""}
    if outcome != "success":
        return {}
    return {
        "auth": {"pr": str(PR), "head-sha": "1" * 40, "requester-login": "octocat"},
        "ack": {"comment-id": comment_id} if comment_id else {},
        "plan": {"variants": '["slim","desktop"]', "slim-tag": "v0.23.3-pr1234-1111111"},
        "publish": {"slim-outcome": "published", "desktop-outcome": "published"},
    }.get(name, {})


def simulate(*, gh: dict | None = None, outcome: dict | None = None, decision: str = "proceed",
             active_run_id: str = "", comment_id: str = "555", cancel_from: str | None = None,
             refusal: str = "") -> set[str]:
    """The jobs that start, walking the graph in order; ``cancel_from`` is the first job evaluated
    after the run was cancelled."""
    results: dict[str, str] = {}
    outputs: dict[str, dict] = {}
    for index, name in enumerate(ORDER):
        cancelled = cancel_from is not None and index >= ORDER.index(cancel_from)
        failed = any(results.get(a) == "failure" for a in ancestors(name))
        started = runs(spec_of(name), results, outputs=outputs, cancelled=cancelled, ancestors_failed=failed,
                       ctx={"github": github(**(gh or {}))})
        results[name] = (outcome or {}).get(name, "success") if started else "skipped"
        if started:
            outputs[name] = produced(name, results[name], decision=decision, active_run_id=active_run_id,
                                     comment_id=comment_id, refusal=refusal)
    return {name for name, r in results.items() if r != "skipped"}


ORDINARY = {"event": {**github()["event"], "comment": {"body": "thanks!", "user": {"login": "octocat"}}}}
BUILD_AND_PUBLISH = {"auth", "admit", "ack", "plan", "build", "publish", "report", "finish"}


@pytest.mark.parametrize("kwargs,started", [
    pytest.param({"gh": ORDINARY}, set(), id="ordinary comment"),
    pytest.param({"outcome": {"auth": "failure"}}, {"auth", "report"}, id="non-member, not a request or re-run"),
    pytest.param({"outcome": {"auth": "failure"}, "refusal": "not-head"}, {"auth", "notify", "report"},
                 id="member named a commit that is not the head: reply, nothing built"),
    pytest.param({"outcome": {"auth": "failure"}, "refusal": "malformed"}, {"auth", "notify", "report"},
                 id="member's command in another form: reply, nothing built"),
    pytest.param({}, BUILD_AND_PUBLISH, id="admitted"),
    pytest.param({"comment_id": ""}, BUILD_AND_PUBLISH - {"finish"}, id="admitted, ack posted nothing"),
    pytest.param({"outcome": {"ack": "failure"}}, BUILD_AND_PUBLISH - {"finish"}, id="admitted, ack refused"),
    pytest.param({"outcome": {"admit": "failure"}, "decision": "busy", "active_run_id": "41"},
                 {"auth", "admit", "notify", "report"}, id="busy"),
    pytest.param({"outcome": {"admit": "failure"}, "decision": "unavailable"},
                 {"auth", "admit", "notify", "report"}, id="unavailable"),
    pytest.param({"outcome": {"admit": "cancelled"}, "decision": ""},
                 {"auth", "admit", "notify", "report"}, id="admit cancelled by the group"),
    pytest.param({"outcome": {"admit": "cancelled"}, "decision": "", "cancel_from": "ack"},
                 {"auth", "admit", "notify", "report"}, id="run cancelled while admit waited"),
    pytest.param({"cancel_from": "ack"}, {"auth", "admit", "report"}, id="cancelled right after admission"),
    pytest.param({"cancel_from": "plan"}, {"auth", "admit", "ack", "report", "finish"},
                 id="cancelled after the ack"),
    pytest.param({"outcome": {"build": "cancelled"}, "cancel_from": "publish"},
                 {"auth", "admit", "ack", "plan", "build", "report", "finish"}, id="cancelled during the build"),
    pytest.param({"outcome": {"build": "failure"}}, {"auth", "admit", "ack", "plan", "build", "report", "finish"},
                 id="build failed"),
    pytest.param({"outcome": {"plan": "failure"}}, {"auth", "admit", "ack", "plan", "report", "finish"},
                 id="plan failed"),
])
def test_the_jobs_that_start_for_each_outcome_of_auth_and_admit(kwargs, started):
    assert simulate(**kwargs) == started


def test_admit_runs_only_after_auth_succeeded():
    for auth, cancelled in itertools.product(RESULTS, (False, True)):
        assert runs(spec_of("admit"), {"auth": auth}, cancelled=cancelled) is (auth == "success" and not cancelled)


@pytest.mark.parametrize("decision,expected", [("proceed", True), ("busy", False), ("unavailable", False),
                                               ("", False)])
def test_ack_is_posted_only_for_a_proceed_decision(decision, expected):
    outputs = {"admit": {"decision": decision}}
    assert runs(spec_of("ack"), {"auth": "success", "admit": "success"}, outputs=outputs) is expected


def test_ack_needs_auth_to_have_succeeded_even_without_its_admit_conjunct():
    condition = str(spec_of("ack").get("if", ""))
    mutated = condition.replace("needs.admit.result == 'success' && ", "")
    assert mutated != condition
    outputs = {"admit": {"decision": "proceed"}}
    assert runs({**spec_of("ack"), "if": mutated}, {"auth": "failure", "admit": "success"}, outputs=outputs) is False


@pytest.mark.parametrize("auth,admit", list(itertools.product(RESULTS, RESULTS)))
@pytest.mark.parametrize("refusal", ["", "malformed", "not-head", "bogus"])
@pytest.mark.parametrize("cancelled", [False, True])
def test_notify_comments_only_when_a_member_was_not_admitted_or_named_no_head(auth, admit, refusal, cancelled):
    # refusal is written only by resolve-pr, which runs only after membership succeeded.
    expected = (auth == "success" and admit in ("failure", "cancelled")) or (
        auth == "failure" and refusal in ("malformed", "not-head"))
    outputs = {"auth": {"refusal": refusal}}
    assert runs(spec_of("notify"), {"auth": auth, "admit": admit}, outputs=outputs, cancelled=cancelled) is expected


@pytest.mark.parametrize("later", RESULTS)
@pytest.mark.parametrize("cancelled", [False, True])
def test_finish_edits_the_ack_whatever_happened_after_it(later, cancelled):
    results = {"auth": "success", "admit": "success", "ack": "success",
               **{name: later for name in ("plan", "build", "publish", "report")}}
    assert runs(spec_of("finish"), results, outputs={"ack": {"comment-id": "555"}}, cancelled=cancelled) is True


@pytest.mark.parametrize("ack,comment_id", [("success", ""), ("skipped", "555"), ("failure", "555"),
                                            ("cancelled", "555"), ("skipped", "")])
def test_finish_edits_nothing_without_an_ack_comment(ack, comment_id):
    results = {"auth": "success", "admit": "success", "ack": ack, "plan": "success", "build": "success",
               "publish": "success", "report": "success"}
    outputs = {"ack": {"comment-id": comment_id}} if comment_id else {}
    assert runs(spec_of("finish"), results, outputs=outputs) is False


def test_plan_runs_only_after_admission():
    for auth, admit in itertools.product(RESULTS, RESULTS):
        expected = auth == "success" and admit == "success"
        outputs = {"admit": {"decision": "proceed"}}
        assert runs(spec_of("plan"), {"auth": auth, "admit": admit}, outputs=outputs) is expected


@pytest.mark.parametrize("decision", ["busy", "unavailable", ""])
def test_nothing_is_built_or_published_behind_an_admission_that_did_not_say_proceed(decision):
    outputs = {"admit": {"decision": decision}}
    assert runs(spec_of("plan"), {"auth": "success", "admit": "success"}, outputs=outputs) is False
    assert simulate(decision=decision) == {"auth", "admit", "report"}


@pytest.mark.parametrize("attempt,variants,expected", [
    ("1", '["slim","desktop"]', True), ("1", '["desktop"]', True), ("1", "[]", False),
    ("2", '["slim","desktop"]', False), ("3", '["slim"]', False),
])
def test_build_runs_only_on_the_first_attempt_and_only_for_missing_variants(attempt, variants, expected):
    ctx = {"github": github(run_attempt=attempt)}
    outputs = {"plan": {"variants": variants}}
    assert runs(spec_of("build"), {"auth": "success", "plan": "success"}, outputs=outputs, ctx=ctx) is expected


@pytest.mark.parametrize("admit", ["failure", "cancelled", "skipped"])
def test_publish_never_runs_without_admission(admit):
    results = {"auth": "success", "admit": admit, "plan": "success", "build": "success"}
    assert runs(spec_of("publish"), results) is False
    assert runs(spec_of("publish"), {**results, "admit": "success"}) is True


@pytest.mark.parametrize("build", ["success", "skipped"])
def test_a_rerun_never_starts_publish_so_it_cannot_enter_the_publish_group(build):
    results = {"auth": "success", "admit": "success", "plan": "success", "build": build}
    assert runs(spec_of("publish"), results, ctx={"github": github(run_attempt="2")}) is False
    assert runs(spec_of("publish"), results, ctx={"github": github(run_attempt="1")}) is True


# --- the four comment and admission jobs ------------------------------------------------------

@pytest.mark.parametrize("name", COMMENT_JOBS)
def test_comment_jobs_run_the_trusted_tools_and_one_command(name):
    spec = job(name)
    assert step_ids(name) == ["trusted", "setup-python", name]
    assert spec.get("runs-on") == "ubuntu-24.04" and spec.get("timeout-minutes") == 5
    assert {"environment", "container", "services", "env", "strategy"}.isdisjoint(spec)
    trusted = step(name, "trusted")
    assert trusted.get("run") == TRUSTED_RUN
    assert trusted.get("env") == {"WORKFLOW_SHA": "${{ github.workflow_sha }}"}
    assert set(trusted) == {"id", "env", "run"}
    command = step(name, name)
    assert command.get("run") == f"python3 -m scripts.ci.docker_preview {name}"
    assert command.get("working-directory") == "${{ runner.temp }}/trusted"


@pytest.mark.parametrize("name", COMMENT_JOBS)
def test_comment_commands_get_exactly_the_values_they_read(name):
    # auth also outputs a comment-id (the requester's own comment): finish must edit only ack's.
    assert step(name, name).get("env") == COMMAND_ENV[name]


@pytest.mark.parametrize("name", COMMENT_JOBS)
def test_the_job_token_reaches_only_the_command_step(name):
    found = {located(path)[1:] for path, text in strings(workflow())
             if path[:2] == ("jobs", name) and "github.token" in text}
    assert found == {(name, "env", "GH_TOKEN")}


def test_the_trusted_step_fetches_the_workflow_commit_and_checks_it(tmp_path):
    ran = run_bash(TRUSTED_RUN, {"WORKFLOW_SHA": WORKFLOW_SHA}, tmp_path)
    assert ran.returncode == 0, ran.stderr
    rt = tmp_path / "rt"
    assert git_calls(tmp_path) == [
        f"init -q {rt}/trusted",
        f"-C {rt}/trusted -c core.hooksPath=/dev/null -c protocol.file.allow=never fetch -q --depth=1 --no-tags"
        f" https://github.com/{REPOSITORY} {WORKFLOW_SHA}",
        f"-C {rt}/trusted -c core.hooksPath=/dev/null checkout -q --detach FETCH_HEAD",
        f"-C {rt}/trusted rev-parse HEAD",
    ]
    again = tmp_path / "again"
    again.mkdir()
    wrong = run_bash(TRUSTED_RUN, {"WORKFLOW_SHA": WORKFLOW_SHA, "FAKE_WRONG_HEAD_IN": "trusted"}, again)
    assert wrong.returncode != 0


ALLOWED_EXPRESSIONS = re.compile(
    r"github\.token|github\.workflow_sha|runner\.temp"
    r"|steps\.(?:admit|ack)\.outputs\.(?:decision|active-run-id|comment-id)"
    r"|needs\.(?:auth|admit|ack|plan|publish)\.outputs\.(?:pr|head-sha|requester-login|decision|active-run-id"
    r"|comment-id|slim-tag|desktop-tag|slim-outcome|slim-digest|desktop-outcome|desktop-digest|refusal|current-head)"
    r"|needs\.(?:auth|admit|plan|build|publish|report)\.result")
PR_CONTROLLED = ("github.event.comment", "github.event.issue.title", "github.event.issue.body", "github.head_ref",
                 "github.actor", "github.event.pull_request")


@pytest.mark.parametrize("name", COMMENT_JOBS)
def test_comment_jobs_interpolate_only_trusted_values(name):
    for path, text in strings(spec_of(name)):
        for expression in re.findall(r"\$\{\{(.*?)\}\}", text, re.DOTALL):
            expression = expression.strip()
            if expression == "github.event.issue.number":
                assert name == "admit" and path in (("name",), ("concurrency", "group")), path
                continue
            assert ALLOWED_EXPRESSIONS.fullmatch(expression), (name, path, expression)
        assert not [token for token in PR_CONTROLLED if token in text], (name, path)


def test_admit_and_ack_output_only_the_decision_and_the_comment_id():
    assert job("admit").get("outputs") == {"decision": "${{ steps.admit.outputs.decision }}",
                                           "active-run-id": "${{ steps.admit.outputs.active-run-id }}"}
    assert job("ack").get("outputs") == {"comment-id": "${{ steps.ack.outputs.comment-id }}"}
    assert job("notify") and job("finish") and "outputs" not in job("notify") and "outputs" not in job("finish")


def test_report_records_the_admission_and_the_ack():
    env = step("report", "report").get("env") or {}
    assert {key: env.get(key) for key in ("ADMIT_RESULT", "DECISION", "ACTIVE_RUN_ID", "ACK_RESULT",
                                          "ACK_COMMENT_ID")} == {
        "ADMIT_RESULT": result("admit"), "DECISION": out("admit", "decision"),
        "ACTIVE_RUN_ID": out("admit", "active-run-id"), "ACK_RESULT": result("ack"),
        "ACK_COMMENT_ID": out("ack", "comment-id")}


def test_publish_outcomes_are_read_only_by_report_and_finish():
    readers = {located(path)[0] for path, text in strings(workflow()) if "needs.publish.outputs" in text}
    assert readers == {"report", "finish"}


def test_no_job_but_publish_and_report_reads_an_artifact_and_comment_jobs_check_out_nothing():
    for name in COMMENT_JOBS:
        assert job(name) and not [s for s in steps(name) if "uses" in s and s.get("id") != "setup-python"]
