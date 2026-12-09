"""The PR a request names: resolved once (open, upstream base, exact head), rechecked per variant."""
from __future__ import annotations

import copy

import pytest

from scripts.ci.docker_preview import __main__ as cli
from scripts.ci.docker_preview import github, pr
from tests.ci.docker_preview.fakes import Canned, read_outputs

HEAD = "1a2b3c4" + "d" * 33
PATH = ("GET", "/repos/NousResearch/hermes-agent/pulls/1234")
PULL = {"number": 1234, "state": "open", "merged": False, "title": "TITLE-MUST-NOT-LEAK", "body": "BODY-MUST-NOT-LEAK",
        "base": {"repo": {"full_name": "NousResearch/hermes-agent"}, "ref": "main"},
        "head": {"sha": HEAD, "ref": "branch-MUST-NOT-LEAK", "repo": {"full_name": "someone/hermes-agent"}}}


def pull(**changes):
    data = copy.deepcopy(PULL)
    for dotted, value in changes.items():
        *parents, last = dotted.split("__")
        target = data
        for key in parents:
            target = target[key]
        target[last] = value
    return data


@pytest.fixture
def api(monkeypatch):
    state = {"routes": {PATH: (200, pull())}, "built": [], "fetch": None}

    def http_fetch(base, token=None, **kwargs):
        state["built"].append((base, token))
        state["fetch"] = Canned(state["routes"])
        return state["fetch"]

    monkeypatch.setattr(github, "http_fetch", http_fetch)
    return state


def run(tmp_path, **env):
    values = {"GH_TOKEN": "gh-token", "PR": "1234", "GITHUB_OUTPUT": str(tmp_path / "out")}
    values.update(env)
    return pr.main(values), read_outputs(tmp_path / "out")


def test_an_open_fork_pr_resolves_to_its_head(tmp_path, api, capsys):
    code, outputs = run(tmp_path)

    assert code == 0
    assert outputs == {"head-sha": HEAD, "head-repo": "someone/hermes-agent"}
    assert api["built"] == [("https://api.github.com", "gh-token")]
    assert [(m, p) for m, p, _ in api["fetch"].calls] == [PATH]
    out = capsys.readouterr().out
    assert "MUST-NOT-LEAK" not in out and "MUST-NOT-LEAK" not in (tmp_path / "out").read_text()


def test_a_same_repository_pr_resolves_too():
    resolved = pr.resolve_pr(Canned({PATH: (200, pull(head__repo={"full_name": "NousResearch/hermes-agent"}))}), 1234)

    assert resolved == pr.Resolved(head_sha=HEAD, head_repo="NousResearch/hermes-agent")


REFUSALS = {
    "number-mismatch": (200, pull(number=1235)),
    "number-string": (200, pull(number="1234")),
    "closed": (200, pull(state="closed")),
    "merged": (200, pull(state="closed", merged=True)),
    "base-fork": (200, pull(base__repo={"full_name": "someone/hermes-agent"})),
    "base-missing": (200, pull(base=None)),
    "sha-short": (200, pull(head__sha=HEAD[:39])),
    "sha-upper": (200, pull(head__sha=HEAD.upper())),
    "sha-newline": (200, pull(head__sha=HEAD + "\n")),
    "head-repo-null": (200, pull(head__repo=None)),
    "head-repo-name-newline": (200, pull(head__repo={"full_name": "someone/hermes\nhead-sha=0"})),
    "head-repo-name-shape": (200, pull(head__repo={"full_name": "someone"})),
    "not-object": (200, []),
    "404": (404, None),
    "500": (500, None),
    "redirect": github.FetchError("HTTP 301 redirect refused"),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_every_other_answer_refuses(tmp_path, api, capsys, case):
    api["routes"][PATH] = REFUSALS[case]

    code, outputs = run(tmp_path)

    assert code == 1
    assert outputs == {}
    out = capsys.readouterr().out
    assert len([line for line in out.splitlines() if line.startswith("::error ")]) == 1
    assert "MUST-NOT-LEAK" not in out


@pytest.mark.parametrize("value", ["", "0", "01", "12345678", "1a", "-1", "1234\n"])
def test_an_invalid_pr_number_refuses_before_any_request(tmp_path, api, value):
    code, _ = run(tmp_path, PR=value)

    assert code == 1
    assert api["fetch"] is None or api["fetch"].calls == []


RECHECKS = {
    "same-head": ((200, pull()), "ok"),
    "head-moved": ((200, pull(head__sha="f" * 40)), "stale-head"),
    "closed": ((200, pull(state="closed")), "closed"),
    "closed-and-moved": ((200, pull(state="closed", head__sha="f" * 40)), "closed"),
    "number-mismatch": ((200, pull(number=99)), "error"),
    "not-object": ((200, None), "error"),
    "404": ((404, None), "error"),
    "500": ((500, None), "error"),
    "timeout": (github.FetchError("TimeoutError"), "error"),
}


@pytest.mark.parametrize("case", sorted(RECHECKS))
def test_recheck_names_what_changed(case):
    answer, expected = RECHECKS[case]
    fetch = Canned({PATH: answer})

    assert pr.recheck_pr(fetch, 1234, HEAD) == expected
    assert [(m, p) for m, p, _ in fetch.calls] == [PATH]


def test_the_cli_runs_resolve_pr(tmp_path, api, monkeypatch):
    for key, value in {"GH_TOKEN": "gh-token", "PR": "1234", "GITHUB_OUTPUT": str(tmp_path / "out")}.items():
        monkeypatch.setenv(key, value)

    assert cli.main(["resolve-pr"]) == 0
    assert read_outputs(tmp_path / "out").get("head-sha") == HEAD
