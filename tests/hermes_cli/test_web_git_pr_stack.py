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


def _page(query, nodes):
    # GitHub returns at most `first` nodes and says whether more are left.
    first = int(re.search(r"first: (\d+)", query).group(1))
    return {"nodes": nodes[:first], "pageInfo": {"hasNextPage": len(nodes) > first}}


def _fake_gh(prs, clock=None, seconds_per_call=0.0):
    def answer(query):
        if m := re.search(r"pullRequest\(number: (\d+)\)", query):
            return next((p for p in prs if p["number"] == int(m.group(1))), None)
        if m := re.search(r'pullRequests\(headRefName: "([^"]+)"', query):
            return _page(query, [p for p in prs if p["headRefName"] == m.group(1)])
        m = re.search(r'pullRequests\(baseRefName: "([^"]+)"', query)
        return _page(query, [p for p in prs if p["baseRefName"] == m.group(1) and p["state"] == "OPEN"])

    def gh(_cwd, args, **_kw):
        if clock is not None:
            clock[0] += seconds_per_call
        if args[:2] == ["repo", "view"]:
            return True, "o/r\n", ""
        query = args[-1].removeprefix("query=")
        return True, json.dumps({"data": {"repository": {"id": OURS, "hit": answer(query)}}}), ""

    return gh


@pytest.fixture
def github(monkeypatch, tmp_path):
    def install(prs, seconds_per_call=0.0):
        clock = [0.0]
        monkeypatch.setattr(web_git, "_gh", _fake_gh(prs, clock, seconds_per_call))
        monkeypatch.setattr(web_git.time, "monotonic", lambda: clock[0])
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


def test_unread_pages_mark_the_stack_incomplete_instead_of_dropping_prs(github):
    # Eleven open PRs build on #1: one page holds ten, so the eleventh is unread.
    stack = github([_pr(1, "feat/a", "main"), *(_pr(n, f"feat/c{n}", "feat/a") for n in range(20, 31))])(1)
    assert len(stack["children"]) == 10 and stack["truncated"] is True

    # More same-named heads than one page: an unread one could be another parent, so no guess.
    heads = [_pr(n, "shared", "main", head_repo=FORK) for n in range(40, 80)]
    up = github([*heads, _pr(1, "shared", "main"), _pr(2, "feat/b", "shared")])(2)
    assert [e["number"] for e in up["chain"]] == [2] and up["truncated"] is True


def test_a_slow_walk_stops_inside_the_request_budget_and_says_so(github):
    chain = [_pr(1, "b1", "main"), *(_pr(n, f"b{n}", f"b{n - 1}") for n in range(2, 8))]
    stack = github(chain, seconds_per_call=4.0)(7)
    assert 1 < len(stack["chain"]) < 7 and stack["truncated"] is True


def _line(length):
    # #1 targets main; each next PR targets the one before it.
    return [_pr(1, "b1", "main"), *(_pr(n, f"b{n}", f"b{n - 1}") for n in range(2, length + 1))]


def test_hop_limit_cuts_only_a_stack_that_really_goes_on(github):
    hops = web_git._PR_STACK_HOPS
    # Exactly the hop limit of parents (and of children): every PR read, nothing cut.
    exact = github(_line(hops + 1))
    top, bottom = exact(hops + 1), exact(1)
    assert len(top["chain"]) == len(bottom["chain"]) == hops + 1
    assert top["truncated"] is bottom["truncated"] is False and top["partial"] is False
    # Shorter: whole and not cut.
    short = github(_line(hops - 2))(1)
    assert len(short["chain"]) == hops - 2 and short["truncated"] is False
    # One past the limit on either side: cut, but every read succeeded, so not partial.
    over = github(_line(hops + 2))
    assert over(hops + 2)["truncated"] is True and over(1)["truncated"] is True
    assert over(1)["partial"] is False


def test_a_failed_hop_read_is_partial_not_just_long(github, monkeypatch):
    stack_of = github(_line(10))
    real = web_git._gh

    def refuse_after_b8(cwd, args, **kw):
        # GitHub's secondary rate limit refusing one read in the middle of the walk.
        if 'baseRefName: "b8"' in args[-1]:
            return False, "", "HTTP 403: secondary rate limit"
        return real(cwd, args, **kw)

    monkeypatch.setattr(web_git, "_gh", refuse_after_b8)
    stack = stack_of(2)
    assert [e["number"] for e in stack["chain"]] == list(range(1, 9))
    assert stack["truncated"] is True and stack["partial"] is True
