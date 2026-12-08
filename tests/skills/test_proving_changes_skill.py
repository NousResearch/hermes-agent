"""proving-changes: the skill reaches the agent intact through its slash command."""
import re
import shutil
from pathlib import Path
from unittest.mock import patch

from agent.skill_commands import build_skill_invocation_message, scan_skill_commands

REPO = Path(__file__).resolve().parents[2]
SKILL_DIR = REPO / "optional-skills" / "software-development" / "proving-changes"
SECTIONS = ["When to Use", "Prerequisites", "How to Run", "Quick Reference", "Procedure",
            "Pitfalls", "Verification"]


def test_slash_command_delivers_the_base_run_procedure(tmp_path):
    """Installed under a skills dir, `/proving-changes` loads the whole procedure."""
    skills_root = tmp_path / "skills"
    shutil.copytree(SKILL_DIR, skills_root / "software-development" / "proving-changes")
    with patch("tools.skills_tool.SKILLS_DIR", skills_root):
        assert "/proving-changes" in scan_skill_commands()
        message = build_skill_invocation_message("/proving-changes", "the add() fix")
    assert message is not None
    assert "git worktree add {scratch_dir}/base {base_sha}" in message
    assert "never `git stash`" in message
    assert "the add() fix" in message


def test_sections_follow_the_modern_order():
    body = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    headings = re.findall(r"^## (.+)$", body, flags=re.MULTILINE)
    positions = [headings.index(s) for s in SECTIONS]
    assert positions == sorted(positions), headings
