"""Regression tests for #162602: _get_repo_tree pins commit SHA, not tree SHA."""

from tools.skills_hub_github import GitHubSource


def test_get_repo_tree_pins_commit_sha_instead_of_tree_sha(monkeypatch):
    src = GitHubSource(auth=None)
    calls = []

    def fake_json(url, **kwargs):
        calls.append(url)
        if url.endswith("/repos/owner/repo"):
            return {"default_branch": "main"}
        if url.endswith("/repos/owner/repo/commits/main"):
            return {"sha": "commit_sha_123"}
        if url.endswith("/repos/owner/repo/git/trees/commit_sha_123"):
            return {"sha": "tree_sha_999", "truncated": False, "tree": [{"path": "skills/demo/SKILL.md", "type": "blob"}]}
        return None

    monkeypatch.setattr(src, "_github_json", fake_json)
    tree = src._get_repo_tree("owner/repo")

    assert tree is not None
    assert src._tree_revisions["owner/repo"] == "commit_sha_123"
    assert any(u.endswith("/git/trees/commit_sha_123") for u in calls)


def test_get_repo_tree_does_not_store_tree_sha_when_commit_lookup_fails(monkeypatch):
    src = GitHubSource(auth=None)

    def fake_json(url, **kwargs):
        if url.endswith("/repos/owner/repo"):
            return {"default_branch": "main"}
        if url.endswith("/repos/owner/repo/commits/main"):
            return None
        if url.endswith("/repos/owner/repo/git/trees/main"):
            return {"sha": "tree_sha_999", "truncated": False, "tree": [{"path": "skills/demo/SKILL.md", "type": "blob"}]}
        return None

    monkeypatch.setattr(src, "_github_json", fake_json)
    tree = src._get_repo_tree("owner/repo")

    assert tree is not None
    assert "owner/repo" not in src._tree_revisions
