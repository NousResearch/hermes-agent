"""Checkpoint file names must survive Git's machine-readable path output."""

import os

import pytest

from agent.checkpoints import manager as checkpoints


def test_safe_restore_preserves_exact_paths_and_user_edits(tmp_path, monkeypatch):
    _assert_safe_restore(tmp_path, monkeypatch, [" leading.txt", "报告.txt", "ordinary.txt"])


@pytest.mark.platforms("linux")
def test_safe_restore_preserves_posix_byte_paths(tmp_path, monkeypatch):
    _assert_safe_restore(tmp_path, monkeypatch, [b" raw-\xff.txt", b"carriage\rreturn.txt", b"crlf\r\nname.txt"])


def _assert_safe_restore(tmp_path, monkeypatch, names):
    names = [os.fsdecode(name) for name in names]
    work = tmp_path / "project"
    work.mkdir()
    (work / "AGENTS.md").write_text("Project instructions\n", encoding="utf-8")

    for name in names:
        (work / name).write_text("original\n", encoding="utf-8")
    preserved = work / " 用户修改.txt"
    preserved.write_text("original\n", encoding="utf-8")
    manager = checkpoints.CheckpointManager(enabled=True)
    assert manager.ensure_checkpoint(str(work))
    target = manager.list_checkpoints(str(work))[0]["hash"]

    for name in names:
        (work / name).write_text("agent edit\n", encoding="utf-8")
        manager.record_agent_write(str(work / name))
    preserved.write_text("agent edit\n", encoding="utf-8")
    manager.record_agent_write(str(preserved))
    preserved.write_text("user edit\n", encoding="utf-8")

    result = manager.restore(str(work), target, safe=True)

    assert result["success"]
    assert set(result["restored_files"]) == set(names)
    assert result["skipped_user_edits"] == [preserved.name]
    assert all((work / name).read_text(encoding="utf-8") == "original\n" for name in names)
    assert preserved.read_text(encoding="utf-8") == "user edit\n"


def test_size_cap_applies_to_leading_space_paths(tmp_path, monkeypatch):
    _assert_size_cap(tmp_path, monkeypatch, " oversized.bin")


@pytest.mark.platforms("linux")
def test_size_cap_applies_to_posix_byte_paths(tmp_path, monkeypatch):
    _assert_size_cap(tmp_path, monkeypatch, b" oversized-\xff.bin")


def _assert_size_cap(tmp_path, monkeypatch, name):
    name = os.fsdecode(name)
    work = tmp_path / "project"
    work.mkdir()
    (work / "small.txt").write_text("keep\n", encoding="utf-8")

    (work / name).write_bytes(b"x" * (1024 * 1024 + 1))
    manager = checkpoints.CheckpointManager(enabled=True, max_file_size_mb=1)
    assert manager.ensure_checkpoint(str(work))
    target = manager.list_checkpoints(str(work))[0]["hash"]
    store = checkpoints._store_path()

    included, _, _ = checkpoints._run_git(
        ["cat-file", "-e", f"{target}:small.txt"], store, str(work)
    )
    oversized_included, _, _ = checkpoints._run_git(
        ["cat-file", "-e", f"{target}:{name}"], store, str(work), allowed_returncodes={128}
    )
    assert included
    assert not oversized_included


def test_safe_restore_keeps_a_user_edit_whose_name_another_restored_name_globs(tmp_path):
    """`a[12].txt` restored from the plan must not also check out the user-edited `a1.txt`."""
    work = tmp_path / "project"
    work.mkdir()
    (work / "AGENTS.md").write_text("Project instructions\n", encoding="utf-8")
    agent_file, user_file = work / "a[12].txt", work / "a1.txt"
    for path in (agent_file, user_file):
        path.write_text("original\n", encoding="utf-8")
    manager = checkpoints.CheckpointManager(enabled=True)
    assert manager.ensure_checkpoint(str(work))
    target = manager.list_checkpoints(str(work))[0]["hash"]
    for path in (agent_file, user_file):
        path.write_text("agent edit\n", encoding="utf-8")
        manager.record_agent_write(str(path))
    user_file.write_text("user edit\n", encoding="utf-8")

    result = manager.restore(str(work), target, safe=True)

    assert result["success"]
    assert result["restored_files"] == [agent_file.name]
    assert result["skipped_user_edits"] == [user_file.name]
    assert agent_file.read_text(encoding="utf-8-sig") == "original\n"
    assert user_file.read_text(encoding="utf-8-sig") == "user edit\n"


def test_file_scoped_restore_still_expands_an_explicit_glob(tmp_path):
    work = tmp_path / "project"
    work.mkdir()
    selected = [work / "a1.txt", work / "a2.txt"]
    untouched = work / "other.txt"
    for path in (*selected, untouched):
        path.write_text("original\n", encoding="utf-8")
    manager = checkpoints.CheckpointManager(enabled=True)
    assert manager.ensure_checkpoint(str(work))
    target = manager.list_checkpoints(str(work))[0]["hash"]
    for path in (*selected, untouched):
        path.write_text("changed\n", encoding="utf-8")

    result = manager.restore(str(work), target, file_path="a*.txt")

    assert result["success"]
    assert all(path.read_text(encoding="utf-8-sig") == "original\n" for path in selected)
    assert untouched.read_text(encoding="utf-8-sig") == "changed\n"
