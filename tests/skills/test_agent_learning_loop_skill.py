"""Contract tests for the optional agent-learning-loop skill.

Frontmatter rules are covered for every skill by ``test_authoring_standards.py``.
"""

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
SKILL = ROOT / "optional-skills/mlops/agent-learning-loop/SKILL.md"
GUIDE = ROOT / "apps/docs/content/en/developer-guide/agent-learning-loop.md"
LOCAL_ASSET = re.compile(r"\b(?:scripts|references|templates|assets)/[\w./-]*\w")


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_required_sections_are_present_in_order():
    text = _text(SKILL)
    headings = [
        "# Agent Learning Loop Skill",
        "## When to Use",
        "## Prerequisites",
        "## How to Run",
        "## Quick Reference",
        "## Procedure",
        "## Pitfalls",
        "## Verification",
    ]
    positions = [text.index(heading) for heading in headings]
    assert positions == sorted(positions)


def test_docs_use_profile_safe_state_paths():
    skill_docs = SKILL.parent.rglob("*.md")
    combined = "\n".join(_text(path) for path in skill_docs) + _text(GUIDE)
    assert "$HERMES_HOME" in combined
    assert "~/.hermes" not in combined


def test_referenced_local_assets_ship_with_the_skill():
    referenced = set(LOCAL_ASSET.findall(_text(SKILL)))
    shipped = {
        path.relative_to(SKILL.parent).as_posix()
        for path in SKILL.parent.rglob("*")
        if path.is_file() and path != SKILL
    }
    assert referenced == shipped
