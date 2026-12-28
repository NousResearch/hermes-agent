"""A background review opening a skill is not the skill being used."""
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
