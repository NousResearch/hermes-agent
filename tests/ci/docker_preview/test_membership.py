"""Team membership: only an active member of NousResearch/all-of-nous, checked with the members token.

Every answer other than HTTP 200 with ``state == "active"`` denies, and the public text never says why.
"""
from __future__ import annotations

import json

import pytest

from scripts.ci.docker_preview import __main__ as cli
from scripts.ci.docker_preview import github, membership
from tests.ci.docker_preview.fakes import Canned

USER = ("GET", "/users/octocat")
TEAM = ("GET", "/orgs/NousResearch/teams/all-of-nous/memberships/octocat")
ACTIVE = {USER: (200, {"login": "octocat", "id": 583231}), TEAM: (200, {"state": "active", "role": "member"})}


@pytest.fixture
def api(monkeypatch):
    """Every ``http_fetch`` the step builds answers from ``routes``; ``built`` records (base, token)."""
    state = {"routes": dict(ACTIVE), "built": [], "fetch": None}

    def http_fetch(base, token=None, **kwargs):
        state["built"].append((base, token))
        state["fetch"] = Canned(state["routes"])
        return state["fetch"]

    monkeypatch.setattr(github, "http_fetch", http_fetch)
    return state


def env_for(tmp_path, token="members-token", login="octocat", user_id=583231, **extra):
    path = tmp_path / "event.json"
    path.write_text(json.dumps({"comment": {"user": {"login": login, "id": user_id, "type": "User"}}}), encoding="utf-8")
    return {"MEMBERS_TOKEN": token, "GITHUB_EVENT_PATH": str(path), **extra}


def calls(api):
    return [] if api["fetch"] is None else [(method, path) for method, path, _ in api["fetch"].calls]


def test_an_active_member_is_allowed_after_both_reads(tmp_path, api):
    assert membership.main(env_for(tmp_path)) == 0
    assert api["built"] == [("https://api.github.com", "members-token")]
    assert calls(api) == [USER, TEAM]


@pytest.mark.parametrize("token", ["", None])
def test_no_token_denies_before_any_request(tmp_path, api, token):
    env = env_for(tmp_path)
    if token is None:
        del env["MEMBERS_TOKEN"]
    else:
        env["MEMBERS_TOKEN"] = token

    assert membership.main(env) == 1
    assert calls(api) == []


DENIALS = {
    "pending": {TEAM: (200, {"state": "pending"})},
    "inactive": {TEAM: (200, {"state": "inactive"})},
    "state-missing": {TEAM: (200, {"role": "member"})},
    "state-null": {TEAM: (200, {"state": None})},
    "state-case": {TEAM: (200, {"state": "Active"})},
    "body-list": {TEAM: (200, [{"state": "active"}])},
    "body-empty": {TEAM: (200, None)},
    "team-404": {TEAM: (404, None)},
    "team-401": {TEAM: (401, None)},
    # What GitHub answers when the App lacks Organization Members: Read.
    "team-403": {TEAM: (403, {"message": "Resource not accessible by integration"})},
    "team-500": {TEAM: (500, None)},
    "team-201": {TEAM: (201, {"state": "active"})},
    "team-redirect": {TEAM: github.FetchError("HTTP 301 redirect refused")},
    "team-timeout": {TEAM: github.FetchError("TimeoutError")},
    "team-not-json": {TEAM: github.FetchError("body is not JSON")},
    "user-404": {USER: (404, None)},
    "user-201": {USER: (201, {"login": "octocat", "id": 583231})},
    "user-500": {USER: (500, None)},
    "user-timeout": {USER: github.FetchError("TimeoutError")},
    "user-renamed": {USER: (200, {"login": "octocat", "id": 1})},
    "user-id-missing": {USER: (200, {"login": "octocat"})},
    "user-id-string": {USER: (200, {"login": "octocat", "id": "583231"})},
    "user-body-list": {USER: (200, [])},
}


@pytest.mark.parametrize("case", sorted(DENIALS))
def test_every_other_answer_denies(tmp_path, api, capsys, case):
    api["routes"].update(DENIALS[case])

    assert membership.main(env_for(tmp_path)) == 1
    out = capsys.readouterr().out
    assert "@octocat's request was not authorized" in out
    for detail in ("pending", "inactive", "404", "401", "403", "500", "state", "redirect", "Timeout", "JSON", "id"):
        assert detail not in out.replace("@octocat's request was not authorized", "")


@pytest.mark.parametrize("case", ["user-404", "user-renamed", "user-timeout"])
def test_a_login_that_does_not_match_the_comment_author_never_reaches_the_team_check(tmp_path, api, case):
    api["routes"].update(DENIALS[case])

    membership.main(env_for(tmp_path))

    assert TEAM not in calls(api)


@pytest.mark.parametrize(("login", "user_id"), [("a--b", 583231), ("octocat/../x", 583231), ("octocat", 0), ("octocat", True)])
def test_an_invalid_author_in_the_event_denies_without_a_request(tmp_path, api, login, user_id):
    assert membership.main(env_for(tmp_path, login=login, user_id=user_id)) == 1
    assert calls(api) == []


def test_no_environment_variable_moves_the_check(tmp_path, api):
    extra = {"ORG": "evil", "TEAM": "evil", "TEAM_SLUG": "evil", "GITHUB_REPOSITORY_OWNER": "evil",
             "PREVIEW_TEAM": "evil", "GITHUB_API_URL": "https://evil.test", "GITHUB_REPOSITORY": "evil/repo"}

    assert membership.main(env_for(tmp_path, **extra)) == 0
    assert calls(api) == [USER, TEAM]
    assert api["built"] == [("https://api.github.com", "members-token")]


def test_the_check_reads_through_any_fetch():
    fetch = Canned(ACTIVE)

    assert membership.is_active_member(fetch, "octocat", 583231) is True
    assert membership.is_active_member(Canned({**ACTIVE, TEAM: (200, {"state": "pending"})}), "octocat", 583231) is False


def test_the_cli_runs_the_membership_step(tmp_path, api, monkeypatch):
    for key, value in env_for(tmp_path).items():
        monkeypatch.setenv(key, value)

    api["routes"][TEAM] = (404, None)
    assert cli.main(["membership"]) == 1
    assert calls(api) == [USER, TEAM]
