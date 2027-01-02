"""Usage records say what happened to a skill: a review opening it is not use, an edit reaches the record views use."""
import json

import pytest

from tools import skill_provenance, skill_usage, skills_tool


@pytest.mark.parametrize("origin, uses", [("foreground", 1), (skill_provenance.BACKGROUND_REVIEW, 0)])
def test_only_foreground_views_count_as_use(tmp_path, monkeypatch, origin, uses):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    skill = tmp_path / "skills" / "label-printing"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: label-printing\ndescription: Print labels.\n---\n\n# Labels\n\nUse tray 2.\n")
    monkeypatch.setattr(skills_tool, "SKILLS_DIR", tmp_path / "skills")
    token = skill_provenance.set_current_write_origin(origin)
    try:
        assert json.loads(skills_tool._skill_view_with_bump({"name": "label-printing"}))["success"]
    finally:
        skill_provenance.reset_current_write_origin(token)
    record = skill_usage.get_record("label-printing")
    assert (record["use_count"], record["view_count"], bool(record["last_used_at"])) == (uses, uses, bool(uses))


def test_an_edit_reaches_the_same_record_however_the_skill_is_addressed(tmp_path, monkeypatch):
    from tools.skill_manager_tool import skill_manage

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(skills_tool, "SKILLS_DIR", tmp_path / "skills")
    body = "---\nname: label-printing\ndescription: Print labels.\n---\n\n# Labels\n\nUse tray 2.\n"

    def run(**op):
        assert json.loads(skill_manage(**op))["success"], op

    run(action="create", name="label-printing", category="office", content=body)
    run(action="patch", name="office/label-printing", old_string="tray 2", new_string="tray 3")
    assert set(skill_usage.load_usage()) == {"label-printing"}
    assert skill_usage.get_record("label-printing")["patch_count"] == 1
    # A second folder may share the display name. Creating or deleting it leaves the first skill's record alone.
    skill_usage.set_pinned("label-printing", True)
    run(action="create", name="label-printing-old", category="attic", content=body)
    run(action="delete", name="attic/label-printing-old")
    assert skill_usage.get_record("label-printing")["pinned"]
