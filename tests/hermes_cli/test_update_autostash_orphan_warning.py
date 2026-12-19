"""Orphaned update-autostash surfacing (#63717 problem 6).

``hermes update`` can legitimately leave an autostash behind (--keep-stash
parks it; a conflicted restore preserves it), but nothing ever mentioned those
entries again — they persisted invisibly for weeks. ``hermes update`` now
warns about ``hermes-update-autostash-*`` entries older than the threshold.
Behavioral tests use real git repos; no production mocking of the code under
test.
"""

import re
import subprocess
from datetime import datetime, timedelta, timezone, UTC

import pytest

from hermes_cli import update_cmd
from tests.hermes_cli.test_update_target_identity import git, update_tree


def _git(cwd, *args, check=True):
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=check
    )


def _make_repo_with_autostash(tmp_path, age_days: float):
    """Real repo with one hermes-update-autostash entry aged ``age_days``."""
    import shutil

    if shutil.which("git") is None:
        pytest.skip("git not available")
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "tracked.txt").write_text("v1\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "init")

    (tmp_path / "tracked.txt").write_text("local change\n")
    stamp = (
        datetime.now(UTC) - timedelta(days=age_days)
    ).strftime("%Y%m%d-%H%M%S")
    name = f"hermes-update-autostash-{stamp}"
    _git(tmp_path, "stash", "push", "--include-untracked", "-m", name)
    return name


def test_old_autostash_is_surfaced(tmp_path, capsys):
    name = _make_repo_with_autostash(tmp_path, age_days=9)
    count = update_cmd._warn_orphaned_update_autostashes(["git"], tmp_path)
    out = capsys.readouterr().out
    assert count == 1
    assert "leftover update autostash" in out
    assert name in out
    assert "git stash apply" in out
    # Never a GC: the entry must still exist.
    listed = _git(tmp_path, "stash", "list").stdout
    assert name in listed


def test_fresh_autostash_is_not_flagged(tmp_path, capsys):
    _make_repo_with_autostash(tmp_path, age_days=1)
    count = update_cmd._warn_orphaned_update_autostashes(["git"], tmp_path)
    assert count == 0
    assert "leftover update autostash" not in capsys.readouterr().out


def test_a_fresh_park_is_named_when_the_age_filter_is_off(tmp_path, capsys):
    """The pre-stash call names every leftover entry regardless of age (even future-dated on clock skew)."""
    name = _make_repo_with_autostash(tmp_path, age_days=-1)
    short_sha = _git(tmp_path, "rev-parse", "refs/stash").stdout.strip()[:12]
    count = update_cmd._warn_orphaned_update_autostashes(["git"], tmp_path, max_age_days=0)
    out = capsys.readouterr().out
    assert count == 1
    assert "leftover update autostash" in out
    assert "still in git stash:" in out
    assert "check `git status` before applying" in out
    assert "git stash show -p --include-untracked <sha>" in out
    assert "git diff <sha>^1 <sha>^2" in out
    assert "git stash apply <sha>" in out
    assert "--index" in out
    assert "git stash list --format='%gd %H %s'" in out
    assert "match <sha>" in out
    assert short_sha in out
    assert name in out


def test_custom_positive_max_age_days_prints_configured_threshold(tmp_path, capsys):
    name = _make_repo_with_autostash(tmp_path, age_days=4)
    assert update_cmd._warn_orphaned_update_autostashes(["git"], tmp_path, max_age_days=None) == 0
    assert capsys.readouterr().out == ""
    assert update_cmd._warn_orphaned_update_autostashes(["git"], tmp_path, max_age_days=1) == 1
    assert "more than 1 day old:" in capsys.readouterr().out
    count = update_cmd._warn_orphaned_update_autostashes(["git"], tmp_path, max_age_days=3)
    out = capsys.readouterr().out
    assert count == 1
    assert "more than 3 days old:" in out
    assert name in out


def test_restore_message_names_restored_stash_ref(tmp_path, monkeypatch, capsys):
    import shutil
    from hermes_cli import update_cmd_stash

    if shutil.which("git") is None:
        pytest.skip("git not available")
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "tracked.txt").write_text("v1\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "init")
    (tmp_path / "tracked.txt").write_text("edited\n")
    _git(tmp_path, "stash", "push", "--include-untracked", "-m", "hermes-update-autostash-20261215-000000")
    stash_ref = _git(tmp_path, "rev-parse", "refs/stash").stdout.strip()
    monkeypatch.setattr(update_cmd, "_UPDATE_CRITICAL_MODULES", ())
    assert update_cmd_stash._restore_stashed_changes(["git"], tmp_path, stash_ref) is True
    out = capsys.readouterr().out
    assert f"Restored the local changes this update stashed ({stash_ref[:12]}), on top of the updated codebase." in out


@pytest.mark.parametrize("keep_stash", [False, True])
def test_cmd_update_keep_stash_preserves_default_age_threshold(update_tree, monkeypatch, capsys, keep_stash):  # health: allow F811 -- pytest injects the imported update_tree fixture by parameter name
    from hermes_cli import main as hermes_main

    t = update_tree
    git(t.clone, "checkout", "-q", "main")
    (t.clone / "old-parked.txt").write_text("old parked work\n", encoding="utf-8")
    old_stamp = (datetime.now(UTC) - timedelta(days=8)).strftime("%Y%m%d-%H%M%S")
    old_name = f"hermes-update-autostash-{old_stamp}"
    git(t.clone, "stash", "push", "--include-untracked", "-m", old_name)

    (t.clone / "parked.txt").write_text("parked work\n", encoding="utf-8")
    fresh_stamp = (datetime.now(UTC) - timedelta(hours=1)).strftime("%Y%m%d-%H%M%S")
    fresh_name = f"hermes-update-autostash-{fresh_stamp}"
    git(t.clone, "stash", "push", "--include-untracked", "-m", fresh_name)
    capsys.readouterr()

    t.args.channel, t.args.keep_stash = "main", keep_stash
    monkeypatch.setattr(hermes_main, "_sync_with_upstream_if_needed", update_cmd._sync_with_upstream_if_needed)
    monkeypatch.setattr(update_cmd, "_UPDATE_CRITICAL_MODULES", ())
    hermes_main.cmd_update(t.args)
    out = capsys.readouterr().out
    assert "leftover update autostash" in out
    assert old_name in out
    if keep_stash:
        assert fresh_name not in out
    else:
        assert fresh_name in out


def test_cmd_update_names_prior_park_and_restores_own_stash_with_distinct_shas(update_tree, monkeypatch, capsys):  # health: allow F811 -- pytest injects the imported update_tree fixture by parameter name
    from hermes_cli import main as hermes_main

    t = update_tree
    git(t.clone, "checkout", "-q", "main")
    (t.clone / "parked.txt").write_text("earlier parked work\n", encoding="utf-8")
    parked_stamp = (datetime.now(UTC) - timedelta(hours=1)).strftime("%Y%m%d-%H%M%S")
    parked_name = f"hermes-update-autostash-{parked_stamp}"
    git(t.clone, "stash", "push", "--include-untracked", "-m", parked_name)
    parked_sha = git(t.clone, "rev-parse", "refs/stash")[:12]

    gitignore = t.clone / ".gitignore"
    gitignore.write_text(gitignore.read_text(encoding="utf-8") + "# local ignore\n", encoding="utf-8")
    capsys.readouterr()

    t.args.channel, t.args.keep_stash = "main", False
    monkeypatch.setattr(hermes_main, "_sync_with_upstream_if_needed", update_cmd._sync_with_upstream_if_needed)
    monkeypatch.setattr(update_cmd, "_UPDATE_CRITICAL_MODULES", ())
    hermes_main.cmd_update(t.args)
    out = capsys.readouterr().out

    assert parked_name in out
    assert parked_sha in out
    m = re.search(
        r"Restored the local changes this update stashed \(([0-9a-f]{12})\), on top of the updated codebase\.",
        out,
    )
    assert m is not None
    assert m.group(1) != parked_sha
    assert "# local ignore" in gitignore.read_text(encoding="utf-8")
    assert parked_name in git(t.clone, "stash", "list")


def test_non_hermes_stash_is_ignored(tmp_path, capsys):
    import shutil

    if shutil.which("git") is None:
        pytest.skip("git not available")
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "tracked.txt").write_text("v1\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "init")
    (tmp_path / "tracked.txt").write_text("user's own WIP\n")
    _git(tmp_path, "stash", "push", "-m", "my own stash from 20200101-000000")
    count = update_cmd._warn_orphaned_update_autostashes(["git"], tmp_path)
    assert count == 0
    assert "leftover update autostash" not in capsys.readouterr().out


def test_unparseable_autostash_timestamp_left_alone(tmp_path, capsys):
    import shutil

    if shutil.which("git") is None:
        pytest.skip("git not available")
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "tracked.txt").write_text("v1\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "init")
    (tmp_path / "tracked.txt").write_text("change\n")
    _git(tmp_path, "stash", "push", "-m", "hermes-update-autostash-notadate")
    count = update_cmd._warn_orphaned_update_autostashes(["git"], tmp_path)
    assert count == 0
    assert update_cmd._warn_orphaned_update_autostashes(["git"], tmp_path, max_age_days=0) == 1
    assert "hermes-update-autostash-notadate" in capsys.readouterr().out


def test_git_failure_is_nonfatal(tmp_path):
    # Not a git repo at all — must return 0, not raise.
    assert update_cmd._warn_orphaned_update_autostashes(["git"], tmp_path) == 0


def test_ordinary_wip_stash_mentioning_prefix_is_ignored_at_zero_age(tmp_path, capsys):
    import shutil

    if shutil.which("git") is None:
        pytest.skip("git not available")
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "tracked.txt").write_text("v1\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "fix hermes-update-autostash- warning")

    # Ordinary unnamed WIP stash whose commit subject mentions the prefix.
    (tmp_path / "tracked.txt").write_text("wip change\n")
    _git(tmp_path, "stash", "push")

    # User stash whose own message mentions the prefix later in the string.
    (tmp_path / "tracked.txt").write_text("user change\n")
    _git(tmp_path, "stash", "push", "-m", "notes on hermes-update-autostash-20200101-000000")

    assert update_cmd._warn_orphaned_update_autostashes(["git"], tmp_path, max_age_days=0) == 0
    assert update_cmd._warn_orphaned_update_autostashes(["git"], tmp_path, max_age_days=None) == 0
    assert "leftover update autostash" not in capsys.readouterr().out
