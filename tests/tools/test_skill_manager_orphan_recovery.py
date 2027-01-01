"""Regression for NousResearch/hermes-agent#156511: explicit restoration of orphan skills."""

import json
import pytest

from tools.skill_manager_tool import _create_skill, _find_skill, skill_manage


SKILL_MD = (
    "---\nname: probe-skill\ndescription: A synthetic test skill.\n---\n"
    "# Probe skill\n\nRun the probe.\n"
)


@pytest.fixture
def skills_root(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    root = home / "skills"
    root.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    return root


def test_orphan_skill_directory_recovers_through_write_file(skills_root):
    orphan = skills_root / "research" / "probe-skill"
    scripts = orphan / "scripts"
    scripts.mkdir(parents=True)
    script = scripts / "run.py"
    script.write_text("print('hi')\n")

    assert _find_skill("probe-skill") is None
    # Preserve the create policy: an occupied directory is never adopted implicitly.
    refused = _create_skill("probe-skill", SKILL_MD, category="research")
    assert refused["success"] is False
    assert "file_path='SKILL.md'" in refused["error"]

    blocked = json.loads(skill_manage(
        action="write_file", name="probe-skill",
        file_path="scripts/extra.py", file_content="print('extra')\n"))
    assert blocked["success"] is False

    restored = json.loads(skill_manage(
        action="write_file", name="probe-skill",
        file_path="SKILL.md", file_content=SKILL_MD))
    assert restored["success"] is True, restored
    assert (orphan / "SKILL.md").read_text() == SKILL_MD
    assert script.read_text() == "print('hi')\n"
    assert _find_skill("probe-skill")["path"] == orphan


def test_ledger_rollback_of_a_restore_keeps_the_files_it_found(skills_root):
    from tools import skill_ledger
    orphan = skills_root / "research" / "probe-skill"
    (orphan / "scripts").mkdir(parents=True)
    (orphan / "scripts" / "run.py").write_text("print('hi')\n")
    restored = json.loads(skill_manage(
        action="write_file", name="probe-skill", file_path="SKILL.md", file_content=SKILL_MD))
    assert restored["success"] is True, restored

    entry = skill_ledger.list_entries(skill="probe-skill")[0]
    ok, msg = skill_ledger.rollback_entry(entry["id"])  # `hermes curator rollback <id>`

    assert ok, msg
    # Undoing the restore removes the SKILL.md it wrote, never the files that were already there.
    assert [p.name for p in orphan.rglob("*") if p.is_file()] == ["run.py"]


def test_orphan_skill_recovery_requires_unambiguous_name(skills_root):
    for category in ("research", "development"):
        (skills_root / category / "probe-skill").mkdir(parents=True)
    denied = json.loads(skill_manage(
        action="write_file", name="probe-skill",
        file_path="SKILL.md", file_content=SKILL_MD))
    assert denied["success"] is False
    assert "Multiple orphan directories" in denied["error"]

    resolved = json.loads(skill_manage(
        action="write_file", name="research/probe-skill",
        file_path="SKILL.md", file_content=SKILL_MD))
    assert resolved["success"] is True, resolved
    assert not (skills_root / "development" / "probe-skill" / "SKILL.md").exists()

    # A category folder holding skills is never an orphan: it must not become a skill itself.
    category = json.loads(skill_manage(
        action="write_file", name="research",
        file_path="SKILL.md", file_content=SKILL_MD.replace("probe-skill", "research")))
    assert category["success"] is False
    assert not (skills_root / "research" / "SKILL.md").exists()


def test_failed_batch_leaves_the_folder_as_it_was(skills_root):
    # The repair and its supporting edits are one batch: a later failure must undo all of it.
    orphan = skills_root / "research" / "probe-skill"
    (orphan / "scripts").mkdir(parents=True)
    script = orphan / "scripts" / "run.py"
    script.write_text("print('mine')\n")
    restore = {"action": "write_file", "name": "probe-skill", "file_path": "SKILL.md", "file_content": SKILL_MD}
    overwrite = {**restore, "file_path": "scripts/run.py", "file_content": "print('new')\n"}

    failed = json.loads(skill_manage(action="", name="", operations=[
        restore, overwrite, {"action": "patch", "name": "probe-skill", "old_string": "absent", "new_string": "x"}]))
    assert failed["success"] is False and "all touched skills rolled back" in failed["error"]
    assert [p.name for p in orphan.rglob("*") if p.is_file()] == ["run.py"]
    assert script.read_text() == "print('mine')\n"

    done = json.loads(skill_manage(action="", name="", operations=[restore, overwrite]))
    assert done["success"] is True, done
    assert script.read_text() == "print('new')\n" and (orphan / "SKILL.md").read_text() == SKILL_MD


def test_approving_a_staged_restore_never_discards_a_newer_edit(skills_root, monkeypatch):
    import approval.write_approval as wa
    from tools import skill_manager_tool as smt

    orphan = skills_root / "research" / "probe-skill"
    (orphan / "scripts").mkdir(parents=True)
    script = orphan / "scripts" / "run.py"
    script.write_text("print('mine')\n")
    restore = {"action": "write_file", "name": "probe-skill", "file_path": "SKILL.md", "file_content": SKILL_MD}
    overwrite = {**restore, "file_path": "scripts/run.py", "file_content": "print('new')\n"}
    monkeypatch.setattr(wa, "write_approval_enabled", lambda *a, **k: True)
    staged = json.loads(skill_manage(action="", name="", operations=[restore, overwrite]))
    assert staged.get("staged"), staged

    script.write_text("print('edited since')\n")
    record = wa.list_pending(wa.SKILLS)[0]
    refused = json.loads(smt.apply_skill_pending(record["payload"]))
    assert refused["success"] is False, refused
    assert script.read_text() == "print('edited since')\n" and not (orphan / "SKILL.md").exists()

    # Two such folders: a bare name would mean the other one once the first is restored.
    monkeypatch.setattr(wa, "write_approval_enabled", lambda *a, **k: False)
    (skills_root / "development" / "probe-skill").mkdir(parents=True)
    unclear = json.loads(skill_manage(action="", name="", operations=[
        {**restore, "name": "development/probe-skill"}, overwrite]))
    assert unclear["success"] is False and "Multiple orphan directories" in unclear["error"]
    assert not (skills_root / "development" / "probe-skill" / "SKILL.md").exists()


def test_a_folder_inside_a_skill_is_not_restored_as_a_skill(skills_root):
    (skills_root / "foo" / "examples").mkdir(parents=True)
    (skills_root / "foo" / "SKILL.md").write_text(SKILL_MD.replace("probe-skill", "foo"))
    (skills_root / "lost" / "scripts").mkdir(parents=True)
    for name in ("examples", "foo/examples", "lost/scripts"):
        denied = json.loads(skill_manage(action="write_file", name=name, file_path="SKILL.md", file_content=SKILL_MD))
        assert denied["success"] is False, name


def test_category_containing_only_orphan_skills_is_not_a_skill(skills_root):
    # A category with no surviving SKILL.md also needs category protection.
    orphan = skills_root / "research" / "probe-skill"
    script = orphan / "scripts" / "run.py"
    script.parent.mkdir(parents=True)
    script.write_text("print('hi')\n")

    rejected = json.loads(skill_manage(
        action="write_file", name="research",
        file_path="SKILL.md", file_content=SKILL_MD.replace("probe-skill", "research")))
    assert rejected["success"] is False, rejected
    assert not (skills_root / "research" / "SKILL.md").exists()

    # Qualified recovery still works for the actual orphan leaf.
    restored = json.loads(skill_manage(
        action="write_file", name="research/probe-skill",
        file_path="SKILL.md", file_content=SKILL_MD))
    assert restored["success"] is True, restored
    assert script.read_text() == "print('hi')\n"
