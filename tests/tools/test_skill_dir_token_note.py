"""A SKILL.md edit copied from skill_view must not lose ${HERMES_SKILL_DIR} silently."""
import json
from unittest.mock import patch

import pytest

from tools.skill_manager_tool import skill_manage


def batch(**op):
    return json.loads(skill_manage("", "", operations=[{"name": "demo", "action": "patch", **op}]))

TOKEN = "${HERMES_SKILL_DIR}"
SRC = f"---\nname: demo\ndescription: Use when testing.\n---\n\n# Demo\n\nRun `{TOKEN}/scripts/a.py`.\n"


@pytest.fixture
def skill(tmp_path):
    with patch("tools.skills_tool.SKILLS_DIR", tmp_path), \
            patch("agent.skill_utils.get_all_skills_dirs", return_value=[tmp_path]):
        assert json.loads(skill_manage("create", "demo", content=SRC))["success"]
        yield tmp_path / "demo"


def test_rewrite_from_view_is_saved_as_sent_and_reported(skill):
    sent = SRC.replace(TOKEN, str(skill))
    result = batch(content=sent)
    assert result["success"] and (skill / "SKILL.md").read_text() == sent
    assert TOKEN in result["results"][0].get("path_note", "")


def test_patch_from_view_names_the_token(skill):
    old = f"Run `{skill}/scripts/a.py`."
    result = batch(old_string=old, new_string=old + " Twice.")
    assert not result["success"] and (skill / "SKILL.md").read_text() == SRC
    assert "SKILL.md stores" in result["error"]


def test_literal_and_sibling_paths_stay_quiet(skill):
    literal = SRC + f"Backup of {skill}-extra and {skill}.\n"
    for content in (literal, literal + "More.\n"):
        result = batch(content=content)
        assert result["success"] and "path_note" not in result["results"][0]
        assert (skill / "SKILL.md").read_text() == content


def test_patch_swapping_token_for_path_is_reported(skill):
    result = batch(old_string=TOKEN, new_string=str(skill))
    assert (skill / "SKILL.md").read_text() == SRC.replace(TOKEN, str(skill))
    assert TOKEN in result["results"][0].get("path_note", "")
