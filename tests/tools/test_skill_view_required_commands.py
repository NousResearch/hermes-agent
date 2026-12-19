"""`skill_view` validates the `required_commands` frontmatter key.

Both readiness fields used to be hardcoded empty, so a skill whose CLI was never installed
still reported `readiness_status: available` and only failed later, at command runtime, with
no hint that a prerequisite was missing (#169637).
"""

import json
from unittest.mock import patch

from tools.skills_tool import skill_view


def _make_skill(skills_dir, name, frontmatter_extra=""):
    skill_dir = skills_dir / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        f"""\
---
name: {name}
description: Description for {name}.
{frontmatter_extra}---

# {name}

Step 1: Do the thing.
""",
        encoding="utf-8",
    )
    return skill_dir


def test_missing_required_command_is_reported_as_setup_needed(tmp_path):
    with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
        _make_skill(
            tmp_path,
            "needs-cli",
            frontmatter_extra="required_commands: [definitely-not-installed-cli]\n",
        )
        result = json.loads(skill_view("needs-cli"))

    assert result["success"] is True
    assert result["required_commands"] == ["definitely-not-installed-cli"]
    assert result["missing_required_commands"] == ["definitely-not-installed-cli"]
    assert result["setup_needed"] is True
    assert result["readiness_status"] == "setup_needed"


def test_present_required_command_keeps_the_skill_available(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "shutil.which",
        lambda cmd: "/usr/local/bin/mytool" if cmd == "mytool" else None,
    )
    with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
        _make_skill(tmp_path, "has-cli", frontmatter_extra="required_commands: [mytool]\n")
        result = json.loads(skill_view("has-cli"))

    assert result["required_commands"] == ["mytool"]
    assert result["missing_required_commands"] == []
    assert result["setup_needed"] is False
    assert result["readiness_status"] == "available"


def test_skill_without_required_commands_is_unchanged(tmp_path):
    with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
        _make_skill(tmp_path, "plain-skill")
        result = json.loads(skill_view("plain-skill"))

    assert result["required_commands"] == []
    assert result["missing_required_commands"] == []
    assert result["setup_needed"] is False
