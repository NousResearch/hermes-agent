"""The gate: only an exact ``/preview`` comment by a person on an upstream PR, on attempt 1."""
from __future__ import annotations

import copy
import json

import pytest

from scripts.ci.docker_preview import __main__ as cli
from scripts.ci.docker_preview import gate
from tests.ci.docker_preview.fakes import read_outputs

EVENT = {
    "action": "created",
    "repository": {"full_name": "NousResearch/hermes-agent"},
    "issue": {"number": 1234, "pull_request": {"url": "https://api.github.com/repos/NousResearch/hermes-agent/pulls/1234"},
              "title": "TITLE-MUST-NOT-LEAK"},
    "comment": {"id": 987654321, "body": "/preview", "user": {"login": "octocat", "id": 583231, "type": "User"}},
}


def run(tmp_path, event=None, **env_overrides):
    path = tmp_path / "event.json"
    path.write_text(json.dumps(EVENT if event is None else event), encoding="utf-8")
    env = {"GITHUB_EVENT_NAME": "issue_comment", "GITHUB_EVENT_PATH": str(path), "GITHUB_REPOSITORY": "NousResearch/hermes-agent",
           "GITHUB_RUN_ATTEMPT": "1", "GITHUB_OUTPUT": str(tmp_path / "out")}
    env.update(env_overrides)
    code = gate.main(env)
    return code, read_outputs(tmp_path / "out")


def edit(path, value):
    event = copy.deepcopy(EVENT)
    *parents, last = path
    target = event
    for key in parents:
        target = target[key]
    if value is DELETE:
        del target[last]
    else:
        target[last] = value
    return event


DELETE = object()


def test_an_exact_request_is_admitted_with_its_outputs(tmp_path, capsys):
    code, outputs = run(tmp_path)

    assert code == 0
    assert outputs == {"pr": "1234", "comment-id": "987654321", "requester-login": "octocat", "requester-id": "583231"}
    assert "TITLE-MUST-NOT-LEAK" not in capsys.readouterr().out


REFUSALS = {
    "event-push": (None, {"GITHUB_EVENT_NAME": "push"}),
    "event-pull_request": (None, {"GITHUB_EVENT_NAME": "pull_request_review_comment"}),
    "action-edited": (edit(("action",), "edited"), {}),
    "action-deleted": (edit(("action",), "deleted"), {}),
    "repository-payload": (edit(("repository", "full_name"), "someone/hermes-agent"), {}),
    "repository-env": (None, {"GITHUB_REPOSITORY": "someone/hermes-agent"}),
    "repository-missing": (edit(("repository",), DELETE), {}),
    "issue-not-pr": (edit(("issue", "pull_request"), DELETE), {}),
    "issue-pr-null": (edit(("issue", "pull_request"), None), {}),
    "issue-pr-string": (edit(("issue", "pull_request"), "yes"), {}),
    "body-capital": (edit(("comment", "body"), "/Preview"), {}),
    "body-trailing-word": (edit(("comment", "body"), "/preview x"), {}),
    "body-leading-word": (edit(("comment", "body"), "x /preview"), {}),
    "body-nbsp": (edit(("comment", "body"), "/preview\u00a0"), {}),
    "body-unicode-space": (edit(("comment", "body"), "\u2003/preview"), {}),
    "body-empty": (edit(("comment", "body"), ""), {}),
    "body-null": (edit(("comment", "body"), None), {}),
    "body-two-lines": (edit(("comment", "body"), "/preview\n/preview"), {}),
    "body-trailing-newline": (edit(("comment", "body"), "/preview\n"), {}),
    "body-trailing-crlf": (edit(("comment", "body"), "/preview\r\n"), {}),
    "body-trailing-space": (edit(("comment", "body"), "/preview "), {}),
    "body-leading-space": (edit(("comment", "body"), " /preview"), {}),
    "body-leading-tab": (edit(("comment", "body"), "\t/preview"), {}),
    "body-upper": (edit(("comment", "body"), "/PREVIEW"), {}),
    "body-url": (edit(("comment", "body"), "https://example.com/preview/x"), {}),
    "body-see": (edit(("comment", "body"), "see /preview"), {}),
    "body-please": (edit(("comment", "body"), "/preview please"), {}),
    "attempt-2": (None, {"GITHUB_RUN_ATTEMPT": "2"}),
    "attempt-empty": (None, {"GITHUB_RUN_ATTEMPT": ""}),
    "user-bot": (edit(("comment", "user", "type"), "Bot"), {}),
    "user-org": (edit(("comment", "user", "type"), "Organization"), {}),
    "user-id-zero": (edit(("comment", "user", "id"), 0), {}),
    "user-id-bool": (edit(("comment", "user", "id"), True), {}),
    "user-id-string": (edit(("comment", "user", "id"), "583231"), {}),
    "login-bot-suffix": (edit(("comment", "user", "login"), "dependabot[bot]"), {}),
    "login-40-chars": (edit(("comment", "user", "login"), "a" * 40), {}),
    "login-double-hyphen": (edit(("comment", "user", "login"), "a--b"), {}),
    "login-leading-hyphen": (edit(("comment", "user", "login"), "-ab"), {}),
    "login-trailing-hyphen": (edit(("comment", "user", "login"), "ab-"), {}),
    "login-newline": (edit(("comment", "user", "login"), "octocat\nx=1"), {}),
    "login-empty": (edit(("comment", "user", "login"), ""), {}),
    "comment-id-zero": (edit(("comment", "id"), 0), {}),
    "comment-id-string": (edit(("comment", "id"), "1"), {}),
    "issue-number-zero": (edit(("issue", "number"), 0), {}),
    "issue-number-too-big": (edit(("issue", "number"), 10_000_000), {}),
    "issue-number-bool": (edit(("issue", "number"), True), {}),
    "event-not-object": ([], {}),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_every_condition_refuses_on_its_own(tmp_path, capsys, case):
    event, env = REFUSALS[case]

    code, outputs = run(tmp_path, event, **env)

    assert code == 1
    assert outputs == {}
    lines = capsys.readouterr().out.splitlines()
    assert len([line for line in lines if line.startswith("::error ")]) == 1


def test_a_rerun_names_the_way_forward(tmp_path, capsys):
    run(tmp_path, None, GITHUB_RUN_ATTEMPT="2")

    assert "re-runs are refused; comment /preview again" in capsys.readouterr().out


def test_an_unreadable_event_file_refuses(tmp_path):
    env = {"GITHUB_EVENT_NAME": "issue_comment", "GITHUB_EVENT_PATH": str(tmp_path / "missing.json"),
           "GITHUB_REPOSITORY": "NousResearch/hermes-agent", "GITHUB_RUN_ATTEMPT": "1", "GITHUB_OUTPUT": str(tmp_path / "out")}

    assert gate.main(env) == 1


@pytest.mark.parametrize(("case", "kind"), [("body-capital", "ignored"), ("body-trailing-newline", "ignored"),
                                            ("body-leading-space", "ignored"), ("action-edited", "ignored"),
                                            ("issue-not-pr", "ignored"), ("event-push", "ignored"),
                                            ("attempt-2", "denied"), ("user-bot", "denied"), ("login-bot-suffix", "denied")])
def test_refusals_say_whether_it_was_a_request(case, kind):
    event, env = REFUSALS[case]
    values = {"event_name": env.get("GITHUB_EVENT_NAME", "issue_comment"), "event": EVENT if event is None else event,
              "repository": "NousResearch/hermes-agent", "run_attempt": env.get("GITHUB_RUN_ATTEMPT", "1")}

    with pytest.raises(gate.Refused) as refused:
        gate.check(**values)
    assert refused.value.kind == kind


@pytest.mark.parametrize("login", ["octocat", "a", "a-b", "A1-b2-C3", "a" * 39])
def test_login_pattern_accepts_github_logins(login):
    assert gate.LOGIN_PATTERN.fullmatch(login)


@pytest.mark.parametrize("login", ["a--b", "-a", "a-", "a" * 40, "dependabot[bot]", "a_b", "a.b", "", "\u00e9t\u00e9"])
def test_login_pattern_refuses_other_names(login):
    assert gate.LOGIN_PATTERN.fullmatch(login) is None


def test_the_cli_runs_the_gate(tmp_path, monkeypatch):
    path = tmp_path / "event.json"
    path.write_text(json.dumps(EVENT), encoding="utf-8")
    for key, value in {"GITHUB_EVENT_NAME": "issue_comment", "GITHUB_EVENT_PATH": str(path),
                       "GITHUB_REPOSITORY": "NousResearch/hermes-agent", "GITHUB_RUN_ATTEMPT": "1",
                       "GITHUB_OUTPUT": str(tmp_path / "out")}.items():
        monkeypatch.setenv(key, value)

    assert cli.main(["gate"]) == 0
    assert read_outputs(tmp_path / "out").get("pr") == "1234"
