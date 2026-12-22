import json
import subprocess
import sys
from pathlib import Path

import pytest

from approval.skill_versions import list_skill_versions, rollback_skill, snapshot_skill
from tools.skill_manager_tool import apply_skill_pending


def test_interrupted_publish_restores_entire_live_tree(tmp_path, monkeypatch):
    root = tmp_path / "demo"
    root.mkdir()
    (root / "SKILL.md").write_bytes(b"old")
    (root / "helper").write_bytes(b"original")
    snapshot_skill("demo", root)
    (root / "SKILL.md").write_bytes(b"current")
    (root / "helper").write_bytes(b"new")
    rename = Path.rename

    def interrupt(path, target):
        if target == root and path.name == "candidate":
            raise KeyboardInterrupt
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", interrupt)
    with pytest.raises(KeyboardInterrupt):
        rollback_skill("demo", root)
    assert (root / "SKILL.md").read_bytes() == b"current"
    assert (root / "helper").read_bytes() == b"new"


def test_approved_edit_has_restorable_baseline(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "skills" / "demo"
    root.mkdir(parents=True)
    before = "---\nname: demo\ndescription: Example skill\n---\n# Original\n"
    (root / "SKILL.md").write_bytes(before.encode())
    result = apply_skill_pending({"action": "edit", "name": "demo", "content": before + "Changed\n"})
    assert json.loads(result)["success"], result
    assert list_skill_versions("demo")[0]["reason"] == "pre-approval:edit"
    rollback_skill("demo", root)
    assert (root / "SKILL.md").read_bytes() == before.encode()


@pytest.mark.parametrize("stage", ["before", "previous", "demo"])
def test_next_approved_write_recovers_after_process_exit(tmp_path, monkeypatch, stage):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "skills" / "demo"
    root.mkdir(parents=True)
    before = "---\nname: demo\ndescription: Example skill\n---\n# Original\n"
    (root / "SKILL.md").write_text(before, encoding="utf-8")
    snapshot_skill("demo", root)
    (root / "SKILL.md").write_text(before + "Edited\n", encoding="utf-8")
    child = """
import os, sys
from pathlib import Path
from approval import skill_versions as v
rename = v._rename_tree
def terminate(source, dest):
    if sys.argv[2] == "before":
        os._exit(79)
    rename(source, dest)
    if dest.name == sys.argv[2]:
        os._exit(79)
v._rename_tree = terminate
v.rollback_skill("demo", Path(sys.argv[1]))
"""
    process = subprocess.run([sys.executable, "-c", child, str(root), stage],
                             cwd=Path(__file__).resolve().parents[2], timeout=60, check=False)
    assert process.returncode == 79
    assert root.exists() == (stage != "previous")
    result = apply_skill_pending({"action": "write_file", "name": "demo", "file_path": "references/new.md",
                                  "file_content": "recovered"})
    assert json.loads(result)["success"], result
    assert (root / "SKILL.md").read_text(encoding="utf-8") == before
    assert not list(root.parent.glob(".skill-restore-*"))


def test_repeated_recovery_does_not_restore_rejected_version(tmp_path):
    root = tmp_path / "demo"
    root.mkdir()
    skill = root / "SKILL.md"
    skill.write_bytes(b"baseline")
    snapshot_skill("demo", root)
    skill.write_bytes(b"rejected")
    rollback_skill("demo", root)
    rollback_skill("demo", root)
    assert skill.read_bytes() == b"baseline"
    assert len(list_skill_versions("demo")) == 2


def test_binary_rollback_handles_both_tree_shape_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "demo"
    (root / "bin").mkdir(parents=True)
    (root / "bin" / "asset").write_bytes(bytes([255, 0, 1]))
    (root / "helper").write_bytes(b"run")
    (root / "helper").chmod(0o755)
    mode = (root / "helper").stat().st_mode
    snapshot_skill("demo", root)
    (root / "bin" / "asset").unlink()
    (root / "bin").rmdir()
    (root / "bin").write_bytes(b"file")
    (root / "helper").unlink()
    (root / "helper").mkdir()
    rollback_skill("demo", root)
    assert (root / "bin" / "asset").read_bytes() == bytes([255, 0, 1])
    assert (root / "helper").stat().st_mode == mode


def test_same_millisecond_snapshot_retains_newest(tmp_path, monkeypatch):
    from approval import skill_versions

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "demo"
    root.mkdir()
    monkeypatch.setattr(skill_versions.time, "time", lambda: 100.0)
    (root / "SKILL.md").write_text("before")
    first = snapshot_skill("demo", root)
    (root / "SKILL.md").write_text("after")
    second = snapshot_skill("demo", root, max_versions=1)
    assert int(second["version_id"].split("_")[0]) > int(first["version_id"].split("_")[0])
    assert list_skill_versions("demo")[0]["sha256"] == second["sha256"]


@pytest.mark.platforms("linux", "macos")
def test_rollback_refuses_link_alias_without_changing_destination(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "demo"
    root.mkdir()
    first, second = root / "a.txt", root / "b.txt"
    first.write_bytes(b"A")
    second.write_bytes(b"B")
    snapshot_skill("demo", root)
    first.unlink()
    first.symlink_to(second)
    with pytest.raises(ValueError, match="links"):
        rollback_skill("demo", root)
    assert first.is_symlink() and second.read_bytes() == b"B"


def test_rollback_preserves_an_external_edit_during_staging(tmp_path, monkeypatch):
    from approval import skill_versions

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "demo"
    root.mkdir()
    live = root / "SKILL.md"
    live.write_text("baseline")
    snapshot_skill("demo", root)
    live.write_text("degraded")
    rename = skill_versions._rename_tree

    def concurrent_edit(source, destination):
        if source == root:
            live.write_text("operator edit")
        rename(source, destination)

    monkeypatch.setattr(skill_versions, "_rename_tree", concurrent_edit)
    with pytest.raises(ValueError, match="changed"):
        rollback_skill("demo", root)
    assert live.read_text() == "operator edit"


def test_snapshot_names_and_pruning_are_independent(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "demo"
    root.mkdir()
    (root / "empty").mkdir()
    for name in ("a", "a-", "a_", "a."):
        snapshot_skill(name, root, max_versions=1)
    for name in ("a", "a-", "a_", "a."):
        assert [row["skill"] for row in list_skill_versions(name)] == [name]
    (root / "empty").rmdir()
    rollback_skill("a-", root)
    assert (root / "empty").is_dir()


@pytest.mark.parametrize("large", [False, True])
def test_approved_batch_snapshots_once_or_skips_oversize(tmp_path, monkeypatch, large):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "skills" / "demo"
    root.mkdir(parents=True)
    (root / "SKILL.md").write_text("---\nname: demo\ndescription: Example skill\n---\n# Original\n")
    if large:
        for index in range(3):
            (root / f"asset{index}").write_bytes(b"x" * 800_000)
    ops = [{"action": "write_file", "name": "demo", "file_path": f"references/{i}.md",
            "file_content": "updated"} for i in range(3)]
    result = apply_skill_pending({"action": "batch", "operations": ops})
    assert json.loads(result)["success"], result
    assert len(list_skill_versions("demo")) == (0 if large else 1)
    if not large:
        version = list_skill_versions("demo")[0]["version_id"]
        subprocess.run([sys.executable, "-m", "approval.skill_versions", "demo", "--restore", version],
                       timeout=30, check=True)
        assert not (root / "references").exists()


@pytest.mark.platforms("linux", "macos")
def test_snapshot_preserves_writable_mode_and_skips_linked_skill_edit(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "skills" / "demo"
    root.mkdir(parents=True)
    skill = root / "SKILL.md"
    content = "---\nname: demo\ndescription: Example skill\n---\n# Original\n"
    skill.write_text(content)
    skill.chmod(0o666)
    version = snapshot_skill("demo", root)
    skill.chmod(0o644)
    rollback_skill("demo", root, version["version_id"])
    assert skill.stat().st_mode & 0o777 == 0o666
    (root / "alias").symlink_to(skill)
    previous = list_skill_versions("demo")
    result = apply_skill_pending({"action": "edit", "name": "demo", "content": content + "Changed\n"})
    assert json.loads(result)["success"], result
    assert list_skill_versions("demo") == previous


def test_oversized_flat_approval_remains_editable(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "skills" / "demo"
    root.mkdir(parents=True)
    content = "---\nname: demo\ndescription: Example skill\n---\n# Original\n"
    (root / "SKILL.md").write_text(content)
    for index in range(3):
        (root / f"asset{index}").write_bytes(b"x" * 800_000)
    result = apply_skill_pending({"action": "edit", "name": "demo", "content": content + "Changed\n"})
    assert json.loads(result)["success"], result
    assert "Changed" in (root / "SKILL.md").read_text()
    assert list_skill_versions("demo") == []


def test_empty_package_and_foreign_record_are_isolated(tmp_path, monkeypatch):
    from approval.skill_versions import _history_dir

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    root = tmp_path / "empty"
    root.mkdir()
    version = snapshot_skill("empty", root)
    other = _history_dir("empty-")
    other.mkdir()
    filename = version["version_id"] + ".json"
    (other / filename).write_bytes((_history_dir("empty") / filename).read_bytes())
    assert list_skill_versions("empty-") == []
    (root / "extra").write_text("changed")
    rollback_skill("empty", root, version["version_id"])
    assert not list(root.iterdir())
