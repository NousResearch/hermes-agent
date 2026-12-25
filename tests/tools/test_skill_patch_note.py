"""A skill patch that landed on merely similar text must say so in the reply the agent sees."""
import json

import pytest


@pytest.fixture
def skills(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / "skills").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home / "skills"


SKILL = """---
name: desk
description: Use when running the desk. Apply its rules.
---

# desk

- When the west bench dries out: water it for six minutes.
"""


def _patch(old, new):
    from tools.skill_manager_tool import skill_manage
    assert json.loads(skill_manage("", "", operations=[{"name": "desk", "action": "create", "content": SKILL}]))["success"]
    return json.loads(skill_manage("", "", operations=[
        {"name": "desk", "action": "patch", "old_string": old, "new_string": new}]))


def test_approximate_patch_is_reported(skills):
    reply = _patch("- When the east bench dries out: water it for six minutes.",
                   "- When the east bench dries out: water it for nine minutes.")
    assert "Non-exact match" in reply["results"][0].get("note", "")
    assert "skill_view" in reply["results"][0]["note"]
    assert "nine minutes" in (skills / "desk" / "SKILL.md").read_text()


def test_exact_patch_stays_quiet(skills):
    reply = _patch("six minutes", "nine minutes")
    assert reply["success"] and "note" not in reply["results"][0]
