"""Remote-gateway twin of the Desktop review pane's PR automation (hermes_cli/web_git.py).

"Merge when ready" may only ask GitHub to queue a merge; a repository or PR that cannot
queue it is refused before any write, and the review read stays read-only.
"""

import json

import pytest

from hermes_cli import web_git


def _script_gh(monkeypatch, *, auto_merge_allowed: bool, can_enable: bool, head: str = "head1"):
    calls: list[list[str]] = []

    def fake_gh(cwd, args):
        calls.append(args)
        query = next((a for a in args if a.startswith("query=")), "")
        if args[0] == "repo":
            return True, "acme/widgets\n", ""
        if "mergeQueue" in query:
            return True, json.dumps({"data": {"repository": {"mergeQueue": None}}}), ""
        if "autoMergeAllowed" in query:
            return True, json.dumps({"data": {"repository": {
                "nameWithOwner": "acme/widgets", "autoMergeAllowed": auto_merge_allowed,
                "mergeCommitAllowed": True, "squashMergeAllowed": True, "rebaseMergeAllowed": False,
                "pullRequest": {"id": "PR_1", "number": 7, "url": "https://github.com/acme/widgets/pull/7",
                                "state": "OPEN", "isDraft": False, "headRefOid": head, "baseRefName": "main",
                                "mergeStateStatus": "BLOCKED", "viewerCanEnableAutoMerge": can_enable,
                                "viewerCanDisableAutoMerge": False, "autoMergeRequest": None}}}}), ""
        return False, "", "unexpected gh call"

    monkeypatch.setattr(web_git, "_gh", fake_gh)
    monkeypatch.setattr(web_git, "_git_argv0_unusable", lambda *a, **k: False)
    return calls


def _wrote(calls) -> bool:
    return any("merge" in args or any("mutation" in a for a in args) for args in calls)


@pytest.mark.parametrize(
    ("allowed", "can_enable", "head", "reason"),
    [
        (False, False, "head1", "does not allow auto-merge"),
        (True, True, "head2", "head moved"),
        (True, False, "head1", "will not queue"),
    ],
)
def test_enable_refuses_without_any_write(monkeypatch, tmp_path, allowed, can_enable, head, reason):
    calls = _script_gh(monkeypatch, auto_merge_allowed=allowed, can_enable=can_enable, head=head)

    with pytest.raises(RuntimeError, match=reason):
        web_git.review_set_auto_merge(str(tmp_path), 7, True, "head1", "SQUASH")

    assert not _wrote(calls)


def test_merge_policy_reports_repo_rules_and_target(monkeypatch, tmp_path):
    _script_gh(monkeypatch, auto_merge_allowed=True, can_enable=True)

    policy = web_git.review_merge_policy(str(tmp_path), 7)

    assert policy["repo"] == {"autoMergeAllowed": True, "mergeQueue": False,
                              "methods": ["SQUASH", "MERGE"], "nameWithOwner": "acme/widgets"}
    assert policy["pr"]["headSha"] == "head1"
    assert policy["pr"]["autoMerge"] is None
