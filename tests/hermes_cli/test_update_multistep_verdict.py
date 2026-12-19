"""The tree gate records the final verdict of a multi-step update before stash restore."""

import subprocess

import pytest

from hermes_cli import update_cmd_pause_gate as gate
from hermes_cli import update_pause_record as record


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout.strip()


@pytest.mark.parametrize("torn", [False, True])
def test_two_moves_record_original_baseline_before_later_edit(tmp_path, monkeypatch, torn):
    root = tmp_path / "checkout"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.name", "Test")
    git(root, "config", "user.email", "test@example.com")
    target = root / "changed.py"
    target.write_text("one\n", encoding="utf-8")
    git(root, "add", "changed.py")
    git(root, "commit", "-qm", "one")
    initial = git(root, "rev-parse", "HEAD")
    target.write_text("two\n", encoding="utf-8")
    git(root, "commit", "-qam", "two")
    intermediate = git(root, "rev-parse", "HEAD")
    target.write_text("three\n", encoding="utf-8")
    git(root, "commit", "-qam", "three")
    final = git(root, "rev-parse", "HEAD")
    git(root, "checkout", "-q", "--detach", initial)
    monkeypatch.setattr(record, "install_root", lambda: root)
    token = record.stamp_tree({"resume_needed": True, "profiles": {"default": 999999}}, root)
    record.mark_move(token, final)
    # Another absorbed pause must not be certified by this update's verdict.
    foreign = {**token["baselines"][0], "pause_id": "another-pause", "move_targets": [final]}
    token["baselines"].append(foreign)

    with gate._checkout_move(token, intermediate):
        git(root, "checkout", "-q", "--detach", intermediate)
    with gate._checkout_move(token, final):
        git(root, "checkout", "-q", "--detach", final)
        if torn:
            target.write_text("half-written\n", encoding="utf-8")
    assert final not in foreign.get("landed", {})
    token["baselines"].remove(foreign)
    record.write(token)

    if not torn:
        # A stash restore after the move can legitimately rewrite the same path.
        target.write_text("user edit restored\n", encoding="utf-8")
    saved = record.read()["token"]
    whole, reason = record.tree_is_whole(saved, root)
    assert whole is not torn, reason


def test_two_moves_restore_real_git_stash(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.name", "Test")
    git(root, "config", "user.email", "test@example.com")
    target = root / "changed.py"
    original = [f"line {n}\n" for n in range(30)]
    target.write_text("".join(original), encoding="utf-8")
    git(root, "add", "changed.py")
    git(root, "commit", "-qm", "one")
    initial = git(root, "rev-parse", "HEAD")
    updated = original.copy()
    updated[0] = "updated first line\n"
    target.write_text("".join(updated), encoding="utf-8")
    git(root, "commit", "-qam", "two")
    intermediate = git(root, "rev-parse", "HEAD")
    updated[1] = "updated second line\n"
    target.write_text("".join(updated), encoding="utf-8")
    git(root, "commit", "-qam", "three")
    final = git(root, "rev-parse", "HEAD")
    git(root, "checkout", "-q", "--detach", initial)
    original[-1] = "user edit\n"
    target.write_text("".join(original), encoding="utf-8")
    git(root, "stash", "push", "-q")

    monkeypatch.setattr(record, "install_root", lambda: root)
    token = record.stamp_tree({"resume_needed": True, "profiles": {"default": 999999}}, root)
    record.mark_move(token, final)
    with gate._checkout_move(token, intermediate):
        git(root, "checkout", "-q", "--detach", intermediate)
    with gate._checkout_move(token, final):
        git(root, "checkout", "-q", "--detach", final)
    with gate._checkout_move(token, paths=("changed.py",)) as step:
        git(root, "stash", "pop", "-q")
        step["whole"] = True

    assert target.read_text(encoding="utf-8").endswith("user edit\n")
    whole, reason = record.tree_is_whole(record.read()["token"], root)
    assert whole, reason
