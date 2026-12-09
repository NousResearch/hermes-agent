"""The run's result: status rules, schema, validated values only, and the verdict.

Values arrive as job outputs and results; every one is validated before it enters
``preview-result.json`` or the summary, and the PR title is never read.
"""
from __future__ import annotations

import json

import pytest

from scripts.ci.docker_preview import report

HEAD = "1a2b3c4" + "d" * 33
WORKFLOW_SHA = "9" * 40
SLIM = "v0.23.3-pr1234-1a2b3c4"
DIGEST = {"slim": "sha256:" + "a" * 64, "desktop": "sha256:" + "b" * 64}
EVENT = {"action": "created", "repository": {"full_name": "NousResearch/hermes-agent"},
         "issue": {"number": 1234, "pull_request": {}, "title": "TITLE-MUST-NOT-LEAK"},
         "comment": {"id": 555, "body": f"/preview {HEAD}", "user": {"login": "octocat", "id": 583231, "type": "User"}}}


@pytest.fixture
def event_path(tmp_path):
    def write(event=EVENT):
        path = tmp_path / "event.json"
        path.write_text(json.dumps(event), encoding="utf-8")
        return str(path)
    return write


@pytest.fixture
def env(tmp_path, event_path):
    """A fully successful run: both variants published."""
    return {
        "AUTH_RESULT": "success", "ADMIT_RESULT": "success", "ACK_RESULT": "success", "PLAN_RESULT": "success",
        "BUILD_RESULT": "success", "PUBLISH_RESULT": "success",
        "PR": "1234", "HEAD_SHA": HEAD, "HEAD_REPO": "someone/hermes-agent", "COMMENT_ID": "555",
        "REQUESTER_LOGIN": "octocat", "REQUESTER_ID": "583231",
        "DECISION": "proceed", "ACTIVE_RUN_ID": "", "ACK_COMMENT_ID": "987",
        "BASE": "0.23.3", "VERSION": "0.23.3+12.g1a2b3c4", "DISTANCE": "12", "COMMIT_DATE": "1765000000",
        "SLIM_TAG": SLIM, "DESKTOP_TAG": f"{SLIM}-desktop", "VARIANTS": '["slim","desktop"]',
        "SLIM_OUTCOME": "published", "SLIM_DIGEST": DIGEST["slim"], "SLIM_DETAIL": "",
        "DESKTOP_OUTCOME": "published", "DESKTOP_DIGEST": DIGEST["desktop"], "DESKTOP_DETAIL": "",
        "GITHUB_EVENT_NAME": "issue_comment", "GITHUB_EVENT_PATH": event_path(), "GITHUB_RUN_ID": "4242",
        "GITHUB_RUN_ATTEMPT": "1", "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_REPOSITORY": "NousResearch/hermes-agent", "GITHUB_WORKFLOW_SHA": WORKFLOW_SHA,
        "RUNNER_TEMP": str(tmp_path), "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
    }


def result(env, **changes):
    return report.build_result({**env, **changes})


def test_a_full_publish_has_the_whole_schema(env):
    data = result(env)

    assert data == {
        "schema": 1,
        "status": "published",
        "repository": "NousResearch/hermes-agent",
        "pr": 1234, "headSha": HEAD, "headRepo": "someone/hermes-agent",
        "request": {"commentId": 555, "login": "octocat", "userId": 583231, "authorized": True},
        "base": "0.23.3", "version": "0.23.3+12.g1a2b3c4",
        "registry": "docker.io", "imageRepository": "nousresearch/hermes-agent", "platform": "linux/amd64",
        "variants": {
            "slim": {"tag": SLIM, "ref": f"docker.io/nousresearch/hermes-agent:{SLIM}",
                     "outcome": "published", "digest": DIGEST["slim"], "detail": None},
            "desktop": {"tag": f"{SLIM}-desktop", "ref": f"docker.io/nousresearch/hermes-agent:{SLIM}-desktop",
                        "outcome": "published", "digest": DIGEST["desktop"], "detail": None},
        },
        "jobs": {"auth": "success", "plan": "success", "build": "success", "publish": "success"},
        "admission": {"decision": "proceed", "activeRunId": None},
        "comment": {"ackCommentId": 987},
        "run": {"id": 4242, "attempt": 1, "url": "https://github.com/NousResearch/hermes-agent/actions/runs/4242",
                "workflowSha": WORKFLOW_SHA},
        "error": None,
    }


@pytest.mark.parametrize(("slim", "desktop", "status"), [
    ("published", "published", "published"),
    ("published", "existing", "published"),
    ("existing", "published", "published"),
    ("existing", "existing", "already-published"),
    ("published", "conflict", "partial"),
    ("error", "existing", "partial"),
    ("conflict", "conflict", "failed"),
    ("stale-head", "stale-head", "failed"),
    ("closed", "closed", "failed"),
    ("missing", "error", "failed"),
])
def test_publish_outcomes_decide_the_status(env, slim, desktop, status):
    data = result(env, SLIM_OUTCOME=slim, DESKTOP_OUTCOME=desktop)

    assert data["status"] == status
    assert (data["variants"]["slim"]["outcome"], data["variants"]["desktop"]["outcome"]) == (slim, desktop)


@pytest.mark.parametrize(("slim", "desktop", "named"), [("published", "conflict", "desktop: conflict"),
                                                        ("error", "existing", "slim: error")])
def test_a_partial_result_names_the_other_variant_s_outcome(env, slim, desktop, named):
    assert named in result(env, SLIM_OUTCOME=slim, DESKTOP_OUTCOME=desktop)["error"]


def test_an_ordinary_comment_is_ignored(env, event_path):
    event = {**EVENT, "comment": {**EVENT["comment"], "body": f"/Preview {HEAD}"}}
    data = result(env, AUTH_RESULT="failure", GITHUB_EVENT_PATH=event_path(event), PR="", HEAD_SHA="")

    assert data["status"] == "ignored"
    assert data["request"]["authorized"] is False


@pytest.mark.parametrize("changes", [{"GITHUB_RUN_ATTEMPT": "2"}, {}], ids=["re-run", "membership"])
def test_a_refused_request_is_denied(env, changes):
    data = result(env, AUTH_RESULT="failure", HEAD_SHA="", HEAD_REPO="", **changes)

    assert data["status"] == "denied"
    assert data["request"] == {"commentId": 555, "login": "octocat", "userId": 583231, "authorized": False}


@pytest.mark.parametrize(("body", "refusal", "error"), [
    ("/preview", "malformed", "the comment did not name the PR's head commit as /preview and its full SHA"),
    (f"/preview {HEAD[:7]}", "malformed", "the comment did not name the PR's head commit as /preview and its full SHA"),
    (f"/preview {'f' * 40}", "not-head", "the commit in the comment is not the PR's current head"),
])
def test_a_member_whose_command_bound_no_head_is_denied_with_the_reason(env, event_path, body, refusal, error):
    event = {**EVENT, "comment": {**EVENT["comment"], "body": body}}
    data = result(env, AUTH_RESULT="failure", GITHUB_EVENT_PATH=event_path(event), HEAD_SHA="", HEAD_REPO="",
                  ADMIT_RESULT="skipped", REFUSAL=refusal)

    assert data["status"] == "denied" and data["error"] == error
    assert data["headSha"] is None
    assert "f" * 40 not in json.dumps(data)


@pytest.mark.parametrize("refusal", ["", "bogus", "not-head\n"])
def test_an_unknown_refusal_is_the_generic_denial(env, refusal):
    data = result(env, AUTH_RESULT="failure", HEAD_SHA="", HEAD_REPO="", REFUSAL=refusal)

    assert data["status"] == "denied"
    assert data["error"] == "the request was not authorized, or its PR could not be resolved"


def test_denied_beats_busy(env):
    assert result(env, AUTH_RESULT="failure", ADMIT_RESULT="skipped", DECISION="busy", ACTIVE_RUN_ID="77")["status"] == "denied"


def test_an_ignored_request_while_another_runs_is_busy(env):
    data = result(env, ADMIT_RESULT="failure", DECISION="busy", ACTIVE_RUN_ID="77", PLAN_RESULT="skipped",
                  BUILD_RESULT="skipped", PUBLISH_RESULT="skipped")

    assert data["status"] == "busy"
    assert data["admission"] == {"decision": "busy", "activeRunId": 77}


@pytest.mark.parametrize(("admit", "decision"), [("failure", "unavailable"), ("cancelled", ""), ("failure", ""),
                                                 ("skipped", "")])
def test_a_request_that_could_not_be_admitted_is_not_started(env, admit, decision):
    data = result(env, ADMIT_RESULT=admit, DECISION=decision, PLAN_RESULT="skipped", BUILD_RESULT="skipped",
                  PUBLISH_RESULT="skipped")

    assert data["status"] == "not-started"


@pytest.mark.parametrize(("key", "value"), [("ACTIVE_RUN_ID", "12; x"), ("ACTIVE_RUN_ID", ""), ("ACTIVE_RUN_ID", "0"),
                                            ("ACTIVE_RUN_ID", "9007199254740992"), ("ACTIVE_RUN_ID", "01")])
def test_an_invalid_active_run_id_is_null(env, key, value):
    data = result(env, ADMIT_RESULT="failure", DECISION="busy", **{key: value})

    assert data["admission"]["activeRunId"] is None


def test_the_largest_safe_active_run_id_is_kept(env):
    assert result(env, ADMIT_RESULT="failure", DECISION="busy",
                  ACTIVE_RUN_ID="9007199254740991")["admission"]["activeRunId"] == 9007199254740991


@pytest.mark.parametrize("value", ["01", "", "0", "1e3", " 12", "9007199254740992", "abc"])
def test_an_invalid_ack_comment_id_is_null(env, value):
    assert result(env, ACK_COMMENT_ID=value)["comment"]["ackCommentId"] is None


@pytest.mark.parametrize("value", ["other", "", "Busy", "proceed\n"])
def test_an_unknown_decision_is_null(env, value):
    assert result(env, DECISION=value)["admission"]["decision"] is None


@pytest.mark.parametrize("build", ["failure", "cancelled"])
def test_a_failed_build_holds_back_both_variants(env, build):
    data = result(env, BUILD_RESULT=build, PUBLISH_RESULT="skipped", SLIM_OUTCOME="", DESKTOP_OUTCOME="")

    assert data["status"] == "failed"
    assert [data["variants"][v]["outcome"] for v in ("slim", "desktop")] == ["not-attempted", "not-attempted"]
    assert "build" in data["error"]


def test_a_crashed_publish_reports_undecided_variants_as_unknown(env):
    data = result(env, PUBLISH_RESULT="failure", DESKTOP_OUTCOME="", DESKTOP_DIGEST="")

    assert data["variants"]["desktop"]["outcome"] == "unknown"
    assert data["status"] == "partial"


@pytest.mark.parametrize(("key", "value", "path"), [
    ("SLIM_OUTCOME", "pwned", ("variants", "slim", "outcome")),
    ("SLIM_DIGEST", "sha256:abc", ("variants", "slim", "digest")),
    ("HEAD_SHA", "f" * 39, ("headSha",)),
    ("HEAD_REPO", "someone/x`y", ("headRepo",)),
    ("REQUESTER_LOGIN", "octo`cat", ("request", "login")),
    ("BASE", "0.23", ("base",)),
    ("VERSION", "1.0.0 `x`", ("version",)),
    ("SLIM_DETAIL", "line\nbreak", ("variants", "slim", "detail")),
    ("GITHUB_WORKFLOW_SHA", "main", ("run", "workflowSha")),
], ids=lambda value: value if isinstance(value, str) and value.isupper() else "")
def test_invalid_values_never_enter_the_result(env, key, value, path):
    data = result(env, **{key: value})
    for part in path:
        data = data[part]

    assert data in (None, "unknown")


def test_tags_are_rendered_from_the_trusted_outputs_not_taken_from_them(env):
    data = result(env, SLIM_TAG="v9.9.9-pr1-aaaaaaa", DESKTOP_TAG="v9.9.9-pr1-aaaaaaa-desktop")

    assert data["variants"]["slim"]["tag"] == SLIM
    assert data["variants"]["desktop"]["tag"] == f"{SLIM}-desktop"


def test_main_writes_the_result_and_a_summary_without_the_title(env, tmp_path):
    assert report.main(env) == 0

    assert (tmp_path / "preview-result.json").is_file()
    data = json.loads((tmp_path / "preview-result.json").read_text(encoding="utf-8"))
    assert data["status"] == "published"
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8") if (tmp_path / "summary.md").exists() else ""
    assert "| slim | `docker.io/nousresearch/hermes-agent:" in summary
    assert "`octocat`" in summary and "`someone/hermes-agent`" in summary
    assert "TITLE-MUST-NOT-LEAK" not in summary
    assert "```json" in summary


@pytest.mark.parametrize(("outcome", "detail"), [
    ("existing", "metadata match: linux/amd64 and this head's six labels; the bytes were not compared"),
    ("existing", "the same manifest digest as this run's build"),
    ("conflict", "the tag holds another image"),
])
def test_the_summary_says_how_each_variant_was_matched(env, outcome, detail):
    # "existing" is not always a byte comparison: the summary carries publish's own words for it.
    text = report.summary(result(env, SLIM_OUTCOME=outcome, SLIM_DETAIL=detail))
    assert (f"| slim | `docker.io/nousresearch/hermes-agent:{SLIM}` | {outcome} | `{DIGEST['slim']}` | {detail} |"
            in text)
    assert "| variant | ref | outcome | digest | detail |" in text


def test_a_value_with_a_backtick_never_reaches_the_summary(env, tmp_path):
    report.main({**env, "HEAD_REPO": "someone/x`y", "REQUESTER_LOGIN": "a`b"})

    summary = (tmp_path / "summary.md").read_text(encoding="utf-8") if (tmp_path / "summary.md").exists() else ""
    assert summary
    assert "x`y" not in summary and "a`b" not in summary


def test_the_summary_strips_backticks_from_every_code_span(env):
    data = result(env)
    data["request"]["login"] = "a`b"
    data["headRepo"] = "x`y/z"

    text = report.summary(data)

    assert "a`b" not in text.split("```json")[0] and "x`y" not in text.split("```json")[0]
    assert "`ab`" in text and "`xy/z`" in text


@pytest.mark.parametrize(("status", "code"), [("published", 0), ("already-published", 0), ("partial", 1),
                                              ("failed", 1), ("denied", 1), ("ignored", 1), ("busy", 1),
                                              ("not-started", 1)])
def test_the_verdict_is_green_only_for_a_full_publish(tmp_path, status, code):
    (tmp_path / "preview-result.json").write_text(json.dumps({"schema": 1, "status": status}), encoding="utf-8")

    assert report.verdict({"RUNNER_TEMP": str(tmp_path)}) == code


def test_the_verdict_without_a_result_is_red(tmp_path):
    assert report.verdict({"RUNNER_TEMP": str(tmp_path)}) == 1
