"""``hermes update`` moves only the local changes the update would collide with, and asks before stashing.

An untracked directory the update never writes (a 55 GB leftover worktree copy) used to be hashed into
the autostash and deleted from disk on every update; declining the restore then parked it in git stash.
"""

import subprocess
import sys

import pytest

import hermes_cli.main as cli_main
from hermes_cli import update_cmd, update_cmd_git, update_cmd_stash


def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def _behind_clone(tmp_path):
    up, work = tmp_path / "up", tmp_path / "work"
    up.mkdir()
    _git(up, "init", "-q", "-b", "main")
    for repo_cfg in (("user.email", "t@t"), ("user.name", "t")):
        _git(up, "config", *repo_cfg)
    (up / "a.txt").write_text("a\n")
    _git(up, "add", ".")
    _git(up, "commit", "-qm", "init")
    _git(tmp_path, "clone", "-q", str(up), str(work))
    (up / "pkg").mkdir()
    (up / "pkg" / "new.py").write_text("upstream\n")
    _git(up, "add", ".")
    _git(up, "commit", "-qm", "adds pkg/new.py")
    _git(work, "fetch", "-q", "origin")
    _git(work, "config", "status.showUntrackedFiles", "no")  # the scan must not inherit display settings
    (work / "a.txt").write_text("a\nmine\n")  # tracked edit
    (work / "pkg").mkdir()
    (work / "pkg" / "new.py").write_text("my copy\n")  # untracked, collides with the update
    (work / "stray").mkdir()
    (work / "stray" / "big.bin").write_text("x" * 4096)  # untracked, the update never writes here
    return work


_TARGETS = ("origin/main", "refs/heads/main")


def test_only_colliding_untracked_files_are_stashed(tmp_path):
    work = _behind_clone(tmp_path)

    ref = update_cmd_stash._stash_local_changes_if_needed(["git"], work, untracked_targets=_TARGETS)

    stashed = _git(work, "stash", "show", "--include-untracked", "--name-only", ref).split()
    assert sorted(stashed) == ["a.txt", "pkg/new.py"]
    assert (work / "stray" / "big.bin").read_text() == "x" * 4096
    _git(work, "merge", "--ff-only", "-q", "origin/main")  # the left-behind file blocks nothing


def test_declining_up_front_discards_without_a_stash_entry(tmp_path, monkeypatch):
    work = _behind_clone(tmp_path)
    monkeypatch.setattr("builtins.input", lambda *a: "n")

    ref = update_cmd_stash._stash_local_changes_if_needed(
        ["git"], work, untracked_targets=_TARGETS, ask_first=True)

    assert ref is None
    assert _git(work, "stash", "list") == ""
    assert (work / "a.txt").read_text() == "a\n"
    assert not (work / "pkg" / "new.py").exists()
    assert (work / "stray" / "big.bin").exists()
    _git(work, "merge", "--ff-only", "-q", "origin/main")


def test_up_to_date_checkout_never_offers_to_delete(tmp_path, monkeypatch):
    work = _behind_clone(tmp_path)
    _git(work, "stash", "push", "-q", "--include-untracked")
    _git(work, "merge", "--ff-only", "-q", "origin/main")
    (work / "a.txt").write_text("a\nmine\n")  # dirty, already on the target commit
    monkeypatch.setattr(cli_main, "PROJECT_ROOT", work)
    monkeypatch.chdir(work)
    for stream in (sys.stdin, sys.stdout):
        monkeypatch.setattr(stream, "isatty", lambda: True, raising=False)

    def refuse(*_a):
        raise AssertionError("asked keep/delete on an update with nothing to pull")
    monkeypatch.setattr("builtins.input", refuse)

    plan = update_cmd._prepare_checkout_for_update(
        ["git"], "main", "main", is_fork=False, assume_yes=False, gateway_mode=False,
        gw_input_fn=None, switch_branch=False, _windows_gateway_resume=None)

    assert plan.commit_count == 0
    assert "a.txt" in _git(work, "stash", "show", "--name-only", plan.auto_stash_ref)  # kept, not deleted


def _many_strays(work, count):
    names = [f"leftover_from_an_earlier_update_number_{i:04d}.tmp" for i in range(count)]
    for name in names:
        (work / name).write_text("x")
    return names


def test_more_left_entries_than_one_command_line_holds_are_stashed_too(tmp_path, capsys):
    # 1000 exclude pathspecs take ~70,000 characters: past Windows' 32,767 limit (#169430).
    work = _behind_clone(tmp_path)
    names = _many_strays(work, 1000)

    ref = update_cmd_stash._stash_local_changes_if_needed(["git"], work, untracked_targets=_TARGETS)

    stashed = set(_git(work, "stash", "show", "--include-untracked", "--name-only", ref).split())
    assert {"a.txt", "pkg/new.py"} <= stashed
    if update_cmd_stash._PATHSPEC_CHARS_MAX < 70_000:
        assert "Too many untracked entries (1001)" in capsys.readouterr().out
        assert set(names) <= stashed and (work / names[0]).exists()
        _git(work, "merge", "--ff-only", "-q", "origin/main")
        assert _git(work, "show", f"{ref}^3:{names[-1]}") == "x"
        assert _git(work, "show", f"{ref}^3:stray/big.bin") == "x" * 4096
    else:
        assert not set(names) & stashed and (work / names[0]).exists()


def test_left_entries_past_the_limit_are_stashed_and_restored(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(update_cmd_stash, "_PATHSPEC_CHARS_MAX", 40)
    work = _behind_clone(tmp_path)
    (work / "stray2.txt").write_text("mine\n")

    ref = update_cmd_stash._stash_local_changes_if_needed(["git"], work, untracked_targets=_TARGETS)

    assert "Too many untracked entries (2)" in capsys.readouterr().out
    stashed = _git(work, "stash", "show", "--include-untracked", "--name-only", ref).split()
    assert sorted(stashed) == ["a.txt", "pkg/new.py", "stray/big.bin", "stray2.txt"]
    assert update_cmd_stash._pending_autostash == (ref, 4)
    assert (work / "stray2.txt").read_text() == "mine\n"
    _git(work, "merge", "--ff-only", "-q", "origin/main")
    assert _git(work, "show", f"{ref}^3:stray2.txt") == "mine\n"


@pytest.mark.parametrize("settle", ["_discard_stashed_changes", "_restore_stashed_changes"])
def test_left_entries_past_the_limit_survive_settling_the_stash(tmp_path, monkeypatch, settle):
    monkeypatch.setattr(update_cmd_stash, "_PATHSPEC_CHARS_MAX", 40)
    work = _behind_clone(tmp_path)
    (work / "stray [2].txt").write_text("mine\n")
    (work / "pkg" / "new.py").write_text("mine = 1\n")  # restore rejects invalid Python
    ref = update_cmd_stash._stash_local_changes_if_needed(["git"], work, untracked_targets=_TARGETS)

    getattr(update_cmd_stash, settle)(["git"], work, ref)

    assert (work / "stray [2].txt").read_text() == "mine\n"
    assert (work / "stray" / "big.bin").read_text() == "x" * 4096
    assert _git(work, "stash", "list") == ""
    if settle == "_restore_stashed_changes":
        assert (work / "pkg" / "new.py").read_text() == "mine = 1\n"
        assert (work / "a.txt").read_text() == "a\nmine\n"


def test_declining_past_the_limit_still_deletes_only_colliding_files(tmp_path, monkeypatch):
    monkeypatch.setattr(update_cmd_stash, "_PATHSPEC_CHARS_MAX", 40)
    monkeypatch.setattr("builtins.input", lambda *a: "n")
    work = _behind_clone(tmp_path)
    (work / "stray2.txt").write_text("mine\n")

    ref = update_cmd_stash._stash_local_changes_if_needed(
        ["git"], work, untracked_targets=_TARGETS, ask_first=True)

    assert ref is None
    assert not (work / "pkg" / "new.py").exists()
    assert (work / "stray" / "big.bin").exists() and (work / "stray2.txt").exists()


def test_declining_deletes_many_untracked_files_in_several_git_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(update_cmd_stash, "_PATHSPEC_CHARS_MAX", 200)
    monkeypatch.setattr("builtins.input", lambda *a: "n")
    work = _behind_clone(tmp_path)
    names = _many_strays(work, 30)
    calls = []
    real_run = update_cmd_git._git_run

    def counting_run(git_cmd, args, *a, **kw):
        if args[0] == "clean":
            calls.append(args)
        return real_run(git_cmd, args, *a, **kw)

    monkeypatch.setattr(update_cmd_git, "_git_run", counting_run)

    # No target trees: every untracked entry is in the way and goes.
    ref = update_cmd_stash._stash_local_changes_if_needed(["git"], work, ask_first=True)

    assert ref is None
    assert not any((work / name).exists() for name in names)
    assert not (work / "stray").exists() and not (work / "pkg" / "new.py").exists()
    assert len(calls) > 1


def test_pathspec_batches_stay_under_the_limit(monkeypatch):
    monkeypatch.setattr(update_cmd_stash, "_PATHSPEC_CHARS_MAX", 20)
    specs = ["a" * 7, "b" * 7, "c" * 7, "d" * 30, "e"]
    batches = list(update_cmd_stash._pathspec_batches(specs))
    assert batches == [["a" * 7, "b" * 7], ["c" * 7], ["d" * 30], ["e"]]
