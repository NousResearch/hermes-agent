"""Tests for hermes_cli.working_diff.collect_working_diff — the git collection
layer shared by the CLI and gateway ``/diff`` command.

Runs against real temporary git repositories (no mocks) so the staged /
unstaged / untracked semantics are proven against actual git behaviour.
"""

import shutil
import subprocess

import pytest

from hermes_cli.working_diff import collect_working_diff

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None, reason="git required for working-diff tests"
)


def _git(repo, *args):
    subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True,
        env={"HOME": str(repo), "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
             "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
             "PATH": __import__("os").environ["PATH"]},
    )


@pytest.fixture()
def repo(tmp_path):
    d = tmp_path / "repo"
    d.mkdir()
    _git(d, "init", "-q")
    _git(d, "config", "core.autocrlf", "false")
    (d / "tracked.py").write_text("print('hello')\n")
    _git(d, "add", "-A")
    _git(d, "commit", "-q", "-m", "init")
    return d


def test_clean_repo_reports_empty(repo):
    result = collect_working_diff(str(repo))
    assert result["success"] is True
    assert result.get("empty") is True
    assert result["diff"] == ""


def test_default_mode_keeps_staged_changes_separate_from_unstaged(repo):
    # staged edit, then a further unstaged edit on top of it
    (repo / "tracked.py").write_text("print('staged')\n")
    _git(repo, "add", "tracked.py")
    only_staged = collect_working_diff(str(repo))
    assert only_staged.get("empty") is None
    assert "+print('staged')" in only_staged["staged_diff"]
    assert only_staged["diff"] == ""

    (repo / "tracked.py").write_text("print('unstaged')\n")
    both = collect_working_diff(str(repo))
    assert "-print('hello')" in both["staged_diff"] and "+print('staged')" in both["staged_diff"]
    assert "-print('staged')" in both["diff"] and "+print('unstaged')" in both["diff"]
    assert "staged_diff" not in collect_working_diff(str(repo), mode="staged")


def test_unknown_mode_rejected(repo):
    result = collect_working_diff(str(repo), mode="bogus")
    assert result["success"] is False
    assert "bogus" in result["error"]




def test_non_ascii_untracked_file_does_not_raise(repo):
    """A non-ASCII filename + content must decode cleanly, not raise.

    Regression test for the UnicodeDecodeError observed on real Windows
    machines when git output contains UTF-8 multibyte sequences (Japanese
    filename/content here) and the platform locale is not UTF-8.
    """
    (repo / "日本語ファイル.py").write_text("x = 'こんにちは'\n", encoding="utf-8")

    result = collect_working_diff(str(repo))

    assert result["success"] is True
    assert any("日本語ファイル.py" in f for f in result["untracked"])
    assert "こんにちは" in result["diff"]


def test_cp932_content_is_lossy_but_never_raises(repo):
    """Non-UTF-8 blob content degrades to replacement characters, not a crash.

    Git emits blob bytes uninterpreted, so a repo whose files are cp932-encoded
    decodes lossily under the forced UTF-8 policy. That is the same trade-off
    checkpoint_manager's ``_run_git`` already makes (utf-8 + errors="replace"
    on every git call): a readable-but-lossy diff for legacy encodings, never
    an exception. This test pins the trade-off so it stays a documented choice.
    """
    legacy = repo / "legacy.txt"
    legacy.write_bytes("before=東京\n".encode("cp932"))
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "legacy")
    legacy.write_bytes("after=日本語\n".encode("cp932"))

    result = collect_working_diff(str(repo))

    assert result["success"] is True
    assert "legacy.txt" in result["diff"]


def test_external_differ_is_ignored(repo):
    # A user-configured external differ (diff.external in gitconfig, e.g.
    # difftastic) replaces the unified-diff output of every plain "git
    # diff". collect_working_diff must force the internal engine
    # (--no-ext-diff) so the collected output stays parseable unified diff.
    _git(repo, "config", "diff.external", "echo EXTERNAL-DIFF-GARBAGE")
    (repo / "tracked.py").write_text("print('changed')\n")
    (repo / "brand_new.py").write_text("print('new')\n")

    result = collect_working_diff(str(repo))

    assert result["success"] is True
    assert "EXTERNAL-DIFF-GARBAGE" not in result["diff"]
    # tracked change comes through the plain-diff call site
    assert "-print('hello')" in result["diff"]
    assert "+print('changed')" in result["diff"]
    # untracked file comes through the --no-index call site
    assert "+print('new')" in result["diff"]

    # staged call site (--cached) is covered too
    _git(repo, "add", "tracked.py")
    staged = collect_working_diff(str(repo), mode="staged")
    assert staged["success"] is True
    assert "EXTERNAL-DIFF-GARBAGE" not in staged["diff"]
    assert "+print('changed')" in staged["diff"]


def test_untracked_files_are_worktree_wide_from_a_subdirectory(repo):
    """``git diff`` is repo-wide from a subdirectory, so untracked files must be too (and use the same
    root-relative names); a pathspec narrows both the same way."""
    (repo / "sub").mkdir()
    (repo / "other").mkdir()
    (repo / "sub" / "here.py").write_text("x = 1\n")
    (repo / "other" / "elsewhere.py").write_text("y = 2\n")

    result = collect_working_diff(str(repo / "sub"))
    assert result["success"] is True
    assert sorted(result["untracked"]) == ["other/elsewhere.py", "sub/here.py"]
    assert "+++ b/other/elsewhere.py" in result["diff"]

    scoped = collect_working_diff(str(repo / "sub"), paths=["."])
    assert scoped["untracked"] == ["sub/here.py"]
    assert "elsewhere.py" not in scoped["diff"]
