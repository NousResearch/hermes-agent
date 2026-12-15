"""Remote-gateway twin of the Desktop review pane's PR automation (hermes_cli/pr_automation).

"Merge when ready" may only ask GitHub to queue a merge on the repository the user
confirmed; anything else is refused before any write, and the writes that do happen
carry the confirmed PR id, method and head and are read back.
"""

import json

import pytest

from hermes_cli import web_git
from hermes_cli.pr_automation import review_merge_policy, review_set_auto_merge


class FakeGitHub:
    """A stateful stand-in for ``gh``: one PR whose auto-merge request the mutations change."""

    def __init__(self, *, allowed=True, can_enable=True, head="head1", auto=None, repo="acme/widgets",
                 mutation_error=""):
        self.allowed, self.can_enable, self.head, self.auto = allowed, can_enable, head, auto
        self.repo, self.mutation_error = repo, mutation_error
        self.calls: list[list[str]] = []
        self.mutations: list[dict] = []

    def __call__(self, cwd, args):
        self.calls.append(args)
        query = next((a[len("query="):] for a in args if a.startswith("query=")), "")
        fields = dict(a.split("=", 1) for a in args if "=" in a and not a.startswith("query="))
        if args[0] == "repo":
            return True, f"{self.repo}\n", ""
        if query.startswith("mutation"):
            self.mutations.append({"query": query.split("(", 1)[0], **fields})
            if self.mutation_error:
                return True, json.dumps({"data": None, "errors": [{"message": self.mutation_error}]}), ""
            if "enablePullRequestAutoMerge" in query:
                self.auto = {"mergeMethod": fields["method"], "enabledBy": {"login": "you"}}
            else:
                self.auto = None
            return True, json.dumps({"data": {}}), ""
        if "mergeQueue" in query:
            return True, json.dumps({"data": {"repository": {"mergeQueue": None}}}), ""
        if "autoMergeAllowed" in query:
            return True, json.dumps({"data": {"repository": {
                "nameWithOwner": self.repo, "autoMergeAllowed": self.allowed,
                "mergeCommitAllowed": True, "squashMergeAllowed": True, "rebaseMergeAllowed": False,
                "pullRequest": {"id": "PR_1", "number": 7, "url": f"https://github.com/{self.repo}/pull/7",
                                "state": "OPEN", "isDraft": False, "headRefOid": self.head, "baseRefName": "main",
                                "mergeStateStatus": "BLOCKED", "viewerCanEnableAutoMerge": self.can_enable,
                                "viewerCanDisableAutoMerge": self.auto is not None,
                                "autoMergeRequest": self.auto}}}}), ""
        return False, "", "unexpected gh call"


@pytest.fixture
def github(monkeypatch):
    def install(**kwargs):
        fake = FakeGitHub(**kwargs)
        monkeypatch.setattr(web_git, "_gh", fake)
        monkeypatch.setattr(web_git, "_git_argv0_unusable", lambda *a, **k: False)
        return fake
    return install


def _wrote(fake) -> bool:
    return bool(fake.mutations) or any("merge" in args for args in fake.calls)


@pytest.mark.parametrize(
    ("setup", "repo", "reason"),
    [
        ({"allowed": False, "can_enable": False}, "acme/widgets", "does not allow auto-merge"),
        ({"head": "head2"}, "acme/widgets", "head moved"),
        ({"can_enable": False}, "acme/widgets", "will not queue"),
        ({}, "acme/other", "no longer points at the repository"),
        ({}, "", "no longer points at the repository"),
    ],
)
def test_enable_refuses_without_any_write(github, tmp_path, setup, repo, reason):
    fake = github(**setup)

    with pytest.raises(RuntimeError, match=reason):
        review_set_auto_merge(str(tmp_path), 7, True, "head1", "SQUASH", repo)

    assert not _wrote(fake)


def test_enable_then_cancel_writes_the_confirmed_target_and_reads_back(github, tmp_path):
    fake = github()

    on = review_set_auto_merge(str(tmp_path), 7, True, "head1", "MERGE", "ACME/widgets")
    assert fake.mutations == [{"query": "mutation", "id": "PR_1", "method": "MERGE", "head": "head1"}]
    assert on["pr"]["autoMerge"] == {"enabledBy": "you", "method": "MERGE"}

    off = review_set_auto_merge(str(tmp_path), 7, False, repo="acme/widgets")
    assert fake.mutations[-1] == {"query": "mutation", "id": "PR_1"}
    assert off["pr"]["autoMerge"] is None
    assert not any(args[:2] == ["pr", "merge"] for args in fake.calls)


def test_cancel_refuses_another_repository_and_surfaces_mutation_errors(github, tmp_path):
    moved = github(auto={"mergeMethod": "SQUASH", "enabledBy": {"login": "you"}}, repo="acme/other")
    with pytest.raises(RuntimeError, match="no longer points"):
        review_set_auto_merge(str(tmp_path), 7, False, repo="acme/widgets")
    assert not moved.mutations

    failing = github(mutation_error="Pull request is in clean status")
    with pytest.raises(RuntimeError, match="Auto-merge not requested: Pull request is in clean status"):
        review_set_auto_merge(str(tmp_path), 7, True, "head1", "SQUASH", "acme/widgets")
    assert failing.auto is None


def test_merge_policy_reports_repo_rules_and_target(github, tmp_path):
    github()

    policy = review_merge_policy(str(tmp_path), 7)

    assert policy["repo"] == {"autoMergeAllowed": True, "mergeQueue": False,
                              "methods": ["SQUASH", "MERGE"], "nameWithOwner": "acme/widgets"}
    assert policy["pr"]["headSha"] == "head1"
    assert policy["pr"]["autoMerge"] is None
