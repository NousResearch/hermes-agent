"""PR stacks are walked by base/head repository and ref, never by branch name alone.

The gh boundary answers from an in-memory GitHub (one base repo, one fork) that resolves the same
GraphQL fields GitHub does, so the walk, the repository-id checks and the ambiguity stop all run.
"""

import json
import re

import pytest

from hermes_cli import web_git

OURS, FORK = "R_ours", "R_fork"


def _pr(number, head, base, head_repo=OURS, state="OPEN"):
    return {"number": number, "state": state, "isDraft": False, "isCrossRepository": head_repo != OURS,
            "title": f"PR {number}", "url": f"https://github.com/o/r/pull/{number}", "headRefName": head,
            "baseRefName": base, "headRepository": {"id": head_repo},
            "baseRepository": {"id": OURS, "defaultBranchRef": {"name": "main"}}}


def _fake_gh(prs):
    def answer(query):
        if m := re.search(r"pullRequest\(number: (\d+)\)", query):
            return next((p for p in prs if p["number"] == int(m.group(1))), None)
        if m := re.search(r'pullRequests\(headRefName: "([^"]+)"', query):
            return {"nodes": [p for p in prs if p["headRefName"] == m.group(1)]}
        m = re.search(r'pullRequests\(baseRefName: "([^"]+)"', query)
        return {"nodes": [p for p in prs if p["baseRefName"] == m.group(1) and p["state"] == "OPEN"]}

    def gh(_cwd, args):
        if args[:2] == ["repo", "view"]:
            return True, "o/r\n", ""
        query = args[-1].removeprefix("query=")
        return True, json.dumps({"data": {"repository": {"id": OURS, "hit": answer(query)}}}), ""

    return gh


@pytest.fixture
def github(monkeypatch, tmp_path):
    def install(prs):
        monkeypatch.setattr(web_git, "_gh", _fake_gh(prs))
        return lambda number: web_git.review_pr_stack(str(tmp_path), number)["stack"]

    return install


def test_middle_of_three_sees_parent_and_child_and_a_fork_branch_of_the_same_name_never_links(github):
    stack_of = github([
        _pr(1, "feat/a", "main"),
        _pr(2, "feat/b", "feat/a"),
        _pr(3, "feat/c", "feat/b"),
        # A contributor's fork branches share our names: never parents, never children.
        _pr(9, "feat/a", "main", head_repo=FORK),
        _pr(8, "feat/c", "feat/b", head_repo=FORK, state="CLOSED"),
        _pr(7, "feat/x", "feat/c", head_repo=FORK),
        _pr(10, "feat/d", "feat/c"),
    ])

    stack = stack_of(2)

    assert [e["number"] for e in stack["chain"]] == [1, 2, 3]
    assert stack["focus"] == 2 and stack["root"] == "main"
    assert stack["chain"][0]["url"].endswith("/pull/1")
    # The fork PR targets OUR feat/c, so it really builds on #3, beside #10: a branch point.
    assert sorted(e["number"] for e in stack["children"]) == [7, 10]
    assert stack["ambiguousParents"] == [] and stack["truncated"] is False

    # A fork PR whose head and base names match is not its own parent, and its head branch
    # (which lives in the fork) has no children here.
    lone = github([_pr(5, "taubench", "taubench", head_repo=FORK), _pr(6, "y", "taubench")])(5)
    assert [e["number"] for e in lone["chain"]] == [5] and lone["children"] == []


def test_two_open_candidates_for_a_base_are_an_ambiguous_edge_not_a_guess(github):
    stack = github([
        _pr(1, "shared", "main"),
        _pr(4, "shared", "release"),
        _pr(2, "feat/b", "shared"),
    ])(2)

    assert [e["number"] for e in stack["chain"]] == [2]
    assert sorted(e["number"] for e in stack["ambiguousParents"]) == [1, 4]
    assert stack["root"] == "shared"
