"""The author of an archive commit (``worktree_archive._commit_env``).

An archive commit is written by an automated path with nobody typing anything, so its author can
only be the identity the repo already has: the same resolution the desktop Review pane's commit
uses (``web_git._review_commit_env`` -> ``resolve_commit_identity``). Nothing in the commit path
writes a name or an address, the message names only the tree, and a checkout with no resolvable
identity is refused instead of being given a placeholder author.

Real git repos, no mocks. The identity is read through ``git var``, so the test sets it the way a
real checkout sets it: repo config, not a ``-c`` on the call.
"""

import os
import re
import subprocess
from pathlib import Path

import pytest

from hermes_cli import web_git, worktree_archive

NAME, EMAIL = "Test Identity", "test.identity@example.invalid"
IDENTITY_ENV = ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL",
                "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL")


def _git(args, cwd):
    result = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, check=False)
    assert result.returncode == 0, f"git {args}: {result.stderr}"
    return result.stdout.strip()


def _author(sha, cwd):
    return _git(["show", "-s", "--format=%an <%ae>", sha], cwd)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    for key in IDENTITY_ENV:
        monkeypatch.delenv(key, raising=False)
    origin = tmp_path / "origin.git"
    _git(["init", "-q", "--bare", "-b", "main", str(origin)], tmp_path)
    clone = tmp_path / "repo"
    _git(["init", "-q", "-b", "main", str(clone)], tmp_path)
    # The identity the archive commit must carry, set the way a real checkout sets it.
    _git(["config", "user.name", NAME], clone)
    _git(["config", "user.email", EMAIL], clone)
    (clone / ".gitignore").write_text(".worktrees/\n", encoding="utf-8")
    (clone / "a.txt").write_text("one\n", encoding="utf-8")
    _git(["add", "-A"], clone)
    _git(["commit", "-qm", "init"], clone)
    _git(["remote", "add", "origin", str(origin)], clone)
    (clone / ".worktrees").mkdir()
    return clone


def _tree(repo, name):
    path = repo / ".worktrees" / name
    _git(["worktree", "add", "-q", "-b", f"wt/{name}", str(path), "HEAD"], repo)
    (path / "notes.md").write_text("uncommitted\n", encoding="utf-8")
    return path


def _archives(cwd):
    return [line for line in _git(["for-each-ref", "--format=%(refname)",
                                   "refs/hermes/archive/"], cwd).splitlines() if line]


def test_the_archive_commit_author_is_the_repo_configured_identity(repo):
    wt = _tree(repo, "lane-author")
    arc = worktree_archive.snapshot_worktree(str(repo), wt, reason="sweep")
    assert _author(arc.sha, repo) == f"{NAME} <{EMAIL}>"
    assert _git(["show", "-s", "--format=%cn <%ce>", arc.sha], repo) == f"{NAME} <{EMAIL}>"
    # Exactly what git itself answers for this checkout: the commit is not relabelled.
    assert _author(arc.sha, repo) == _git(["var", "GIT_AUTHOR_IDENT"], repo).rsplit(" ", 2)[0]


def test_the_author_follows_the_configured_identity_when_the_repo_changes_it(repo):
    """Nothing is fixed here: the author is whatever the repo's config says at that moment."""
    wt = _tree(repo, "lane-change")
    _git(["config", "user.name", "Other Identity"], repo)
    _git(["config", "user.email", "other@example.invalid"], repo)
    arc = worktree_archive.snapshot_worktree(str(repo), wt, reason="sweep")
    assert _author(arc.sha, repo) == "Other Identity <other@example.invalid>"


def test_the_archive_message_names_only_the_tree_and_carries_no_attribution(repo):
    wt = _tree(repo, "lane-message")
    arc = worktree_archive.snapshot_worktree(str(repo), wt, reason="sweep")
    message = _git(["show", "-s", "--format=%B", arc.sha], repo)
    prose = message.split("{", 1)[0]  # the metadata JSON is data, not a byline
    assert prose.strip() == f"worktree archive: {wt.name}"
    assert not re.search(r"(?i)\b(ai|claude|gpt|copilot|bot|agent|assistant|generated)\b", prose)
    assert "hermes" not in prose.lower()
    assert not re.search(r"(?i)^(co-authored-by|signed-off-by|generated-by)", message, re.MULTILINE)
    # The metadata still parses: the message is neutral, not merely shorter.
    arc = worktree_archive.find_archive(str(repo), "lane-message")
    assert arc is not None and arc.meta.get("reason") == "sweep"


def test_no_identity_is_written_anywhere_in_the_commit_path():
    for module in (worktree_archive, web_git):
        path = Path(module.__file__ or "")
        assert path.is_file(), module.__name__
        src = path.read_text(encoding="utf-8")
        # Identity is resolved from the checkout, so the only literals allowed here are the
        # env-var keys themselves, never a value.
        assert not re.search(r'GIT_(?:AUTHOR|COMMITTER)_(?:NAME|EMAIL)"?\s*[:=]\s*"[^"]+"', src), module.__name__
        assert not re.search(r"[\w.-]+@[\w.-]+\.[A-Za-z]{2,}", src), module.__name__


def test_no_resolvable_identity_refuses_the_archive_and_keeps_the_tree(tmp_path, monkeypatch):
    clone = tmp_path / "repo"
    _git(["init", "-q", "-b", "main", str(clone)], tmp_path)
    # The root commit is made by the harness with an explicit -c; the repo itself has no identity,
    # which is the situation the archive must refuse rather than invent one.
    for key in IDENTITY_ENV:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    (clone / "a.txt").write_text("one\n", encoding="utf-8")
    _git(["-c", "user.name=boot", "-c", "user.email=boot@localhost", "add", "-A"], clone)
    _git(["-c", "user.name=boot", "-c", "user.email=boot@localhost", "commit", "-qm", "init"], clone)
    wt = _tree(clone, "lane-noidentity")
    with pytest.raises(worktree_archive.ArchiveError, match="identity"):
        worktree_archive.snapshot_worktree(str(clone), wt, reason="sweep")
    assert _archives(clone) == []
    assert (wt / "notes.md").read_text(encoding="utf-8") == "uncommitted\n"


def test_the_root_commit_of_a_new_folder_carries_the_resolved_identity(tmp_path, monkeypatch):
    folder = tmp_path / "new-project"
    folder.mkdir()
    for key in IDENTITY_ENV:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    # A folder that is not a repo yet has no config to read, so git's own precedence — the
    # environment — is the identity the root commit carries.
    for key in IDENTITY_ENV:
        monkeypatch.setenv(key, NAME if key.endswith("NAME") else EMAIL)
    web_git._ensure_repo(str(folder))
    assert _author("HEAD", folder) == f"{NAME} <{EMAIL}>"


def test_a_new_folder_with_no_identity_is_refused_before_any_commit(tmp_path, monkeypatch):
    folder = tmp_path / "no-identity"
    folder.mkdir()
    for key in IDENTITY_ENV:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    with pytest.raises(RuntimeError, match="identity"):
        web_git._ensure_repo(str(folder))
    refused = subprocess.run(["git", "rev-parse", "--verify", "--quiet", "HEAD"], cwd=str(folder),
                             capture_output=True, text=True, check=False)
    assert refused.returncode != 0, "init ran, but no commit was written under an invented author"
