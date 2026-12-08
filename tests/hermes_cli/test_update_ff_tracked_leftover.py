"""A tracked file left modified after the autostash blocks ``merge --ff-only`` although HEAD is an
ancestor of the target, so the update rolled back (#125437 facet U).

The field case: ``plugin-catalog/board-insights.yaml`` was committed with CRLF while
``.gitattributes`` says ``eol=lf``. Git reports it modified straight after checkout, after
``git stash push`` and after ``reset --hard``; the target renormalizes it. The leftover has to be
parked and the fast-forward retried, and no byte git did not save may be overwritten.
"""

import subprocess
from pathlib import Path

import pytest

import hermes_cli.main as cli_main
from hermes_cli import update_cmd, update_cmd_git, update_custody

_TRACKED = "plugin-catalog/board-insights.yaml"
_QUOTED = "plugin-catalog/böard insights.yaml"  # git quotes it in plain --name-only output
_CR = "plugin-catalog/board\rinsights.yaml"  # text-mode reads turn the CR into a newline


def _git(cwd, *args):
    return subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", *args],
        cwd=cwd, check=True, capture_output=True, text=True, encoding="utf-8",
    ).stdout


def _checkout(tmp_path, old_bytes: bytes, new_bytes: bytes, tracked_name: str = _TRACKED):
    """A checkout at ``old`` whose ``origin/main`` is ``new``; *_bytes* are the stored blobs.
    ``unchanged.txt`` is tracked with the same content in both commits."""
    repo = tmp_path / "repo"
    (repo / "plugin-catalog").mkdir(parents=True)
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    (repo / ".gitattributes").write_text("* text=auto\n*.yaml text eol=lf\n", encoding="utf-8")
    (repo / "unchanged.txt").write_bytes(b"same\n")
    _git(repo, "add", "unchanged.txt")
    tracked = repo / tracked_name
    shas = []
    for content in (old_bytes, new_bytes):
        tracked.write_bytes(content)
        blob = _git(repo, "hash-object", "-w", "--no-filters", "--", tracked_name).strip()
        _git(repo, "add", ".gitattributes")
        _git(repo, "update-index", "--add", "--cacheinfo", f"100644,{blob},{tracked_name}")
        _git(repo, "commit", "-qm", "c")
        shas.append(_git(repo, "rev-parse", "HEAD").strip())
    old, new = shas
    _git(repo, "update-ref", "refs/remotes/origin/main", new)
    _git(repo, "reset", "-q", "--hard", old)
    return repo, old, new


def test_a_file_git_cannot_make_clean_no_longer_stops_the_fast_forward(tmp_path, monkeypatch):
    """A CRLF blob under ``eol=lf`` is dirty however often it is stashed or reset; the update lands,
    the tree ends clean, no stash is left behind for bytes the target already carries, and an
    unrelated untracked file the first stash left on disk is still there."""
    repo, old, new = _checkout(tmp_path, b"name: board\r\nrepo: x\r\n", b"name: board\nrepo: x\n")
    assert _git(repo, "status", "--porcelain") == f" M {_TRACKED}\n"
    (repo / "notes.txt").write_bytes(b"mine\n")
    monkeypatch.setattr(cli_main, "PROJECT_ROOT", repo)

    update_cmd._move_checkout_to(["git"], "main", "origin/main", new, old)

    assert _git(repo, "rev-parse", "HEAD").strip() == new
    assert _git(repo, "status", "--porcelain") == "?? notes.txt\n"
    assert (repo / "notes.txt").read_bytes() == b"mine\n"
    assert _git(repo, "stash", "list") == ""


@pytest.mark.parametrize("name", [_TRACKED, _QUOTED, _CR])
def test_a_write_after_the_park_stash_is_never_reset(tmp_path, monkeypatch, name):
    """A stash holding the same filename must not license resetting bytes written after it, also
    for a name git quotes in its plain output or one holding a carriage return."""
    repo, old, new = _checkout(tmp_path, b"upstream-old\n", b"upstream-new\n", name)
    (repo / name).write_bytes(b"before-stash\n")
    monkeypatch.setattr(cli_main, "PROJECT_ROOT", repo)
    real = update_cmd_git._git_run

    def redirty_after_push(git_cmd, args, cwd=None, **kwargs):
        result = real(git_cmd, args, cwd=cwd, **kwargs)
        if list(args)[:2] == ["stash", "push"] and result.returncode == 0 and cwd is not None:
            (Path(cwd) / name).write_bytes(b"after-stash\n")
        return result

    monkeypatch.setattr(update_cmd_git, "_git_run", redirty_after_push)

    with pytest.raises(SystemExit):
        update_cmd._move_checkout_to(["git"], "main", "origin/main", new, old)

    assert _git(repo, "rev-parse", "HEAD").strip() == old
    assert (repo / name).read_bytes() == b"after-stash\n"
    stash_patch = _git(repo, "stash", "show", "-p")
    assert "before-stash" in stash_patch
    assert "after-stash" not in stash_patch


def test_the_park_stash_is_kept_while_it_holds_unique_staged_content(tmp_path, monkeypatch):
    """The worktree already matches the target, but the index holds a version that exists nowhere
    else; dropping the park stash would lose it."""
    repo, old, new = _checkout(tmp_path, b"upstream-old\n", b"upstream-new\n", "notes.yaml")
    (repo / "notes.yaml").write_bytes(b"staged-only\n")
    _git(repo, "add", "notes.yaml")
    (repo / "notes.yaml").write_bytes(b"upstream-new\n")
    monkeypatch.setattr(cli_main, "PROJECT_ROOT", repo)

    update_cmd._move_checkout_to(["git"], "main", "origin/main", new, old)

    assert _git(repo, "rev-parse", "HEAD").strip() == new
    stashes = _git(repo, "stash", "list", "--format=%H").split()
    assert len(stashes) == 1
    assert _git(repo, "show", f"{stashes[0]}^2:notes.yaml") == "staged-only\n"


def test_a_staged_edit_whose_worktree_copy_matches_head_keeps_the_park_stash(tmp_path, monkeypatch):
    """``stash show`` lists only worktree changes; a staged-only edit on a second file must still
    count before the stash is dropped."""
    repo, old, new = _checkout(tmp_path, b"upstream-old\n", b"upstream-new\n", "notes.yaml")
    (repo / "notes.yaml").write_bytes(b"upstream-new\n")
    (repo / "unchanged.txt").write_bytes(b"staged-only\n")
    _git(repo, "add", "unchanged.txt")
    (repo / "unchanged.txt").write_bytes(b"same\n")
    monkeypatch.setattr(cli_main, "PROJECT_ROOT", repo)

    update_cmd._move_checkout_to(["git"], "main", "origin/main", new, old)

    assert _git(repo, "rev-parse", "HEAD").strip() == new
    stashes = _git(repo, "stash", "list", "--format=%H").split()
    assert len(stashes) == 1
    assert _git(repo, "show", f"{stashes[0]}^2:unchanged.txt") == "staged-only\n"


def test_an_editor_save_after_the_reset_is_never_overwritten_by_the_target(tmp_path, monkeypatch):
    """The still-dirty CRLF blob takes the target's version only while its bytes are the ones the
    reset wrote; a save between the reset and that checkout stays on disk."""
    repo, old, new = _checkout(tmp_path, b"name: board\r\nrepo: x\r\n", b"name: board\nrepo: x\n")
    monkeypatch.setattr(cli_main, "PROJECT_ROOT", repo)
    real = update_custody.run_git

    def save_after_reset(git_cmd, args, **kwargs):
        result = real(git_cmd, args, **kwargs)
        if list(args)[:2] == ["reset", "--hard"] and result.returncode == 0:
            (repo / _TRACKED).write_bytes(b"name: board\r\nrepo: edited\r\n")
        return result

    monkeypatch.setattr(update_custody, "run_git", save_after_reset)

    with pytest.raises(SystemExit):
        update_cmd._move_checkout_to(["git"], "main", "origin/main", new, old)

    assert (repo / _TRACKED).read_bytes() == b"name: board\r\nrepo: edited\r\n"
    assert _git(repo, "rev-parse", "HEAD").strip() == old
