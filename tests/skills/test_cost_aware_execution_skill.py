from pathlib import Path
import yaml

from agent.skill_commands import (
    skill_command_collision_note,
    skill_matches_platform,
    slugify_skill_name,
)


def _load_skill_frontmatter() -> dict:
    repo_root = Path(__file__).resolve().parents[2]
    skill_md = repo_root / "skills" / "productivity" / "cost-aware-execution" / "SKILL.md"
    assert skill_md.exists(), f"SKILL.md not found at {skill_md}"

    content = skill_md.read_text(encoding="utf-8")
    parts = content.split("---", 2)
    assert len(parts) >= 3, "SKILL.md is missing valid YAML frontmatter"

    frontmatter = yaml.safe_load(parts[1])
    assert isinstance(frontmatter, dict), "Frontmatter must parse to a dictionary"
    return frontmatter


def test_skill_frontmatter_and_metadata():
    """Verify SKILL.md frontmatter complies with authoring standards."""
    frontmatter = _load_skill_frontmatter()

    assert frontmatter.get("name") == "cost-aware-execution"

    description = frontmatter.get("description", "")
    assert description, "Skill description is missing"
    assert len(description) <= 60, f"Description is {len(description)} chars (max 60)"

    platforms = frontmatter.get("platforms")
    assert platforms == ["linux", "macos", "windows"]

    tags = frontmatter.get("metadata", {}).get("hermes", {}).get("tags")
    assert isinstance(tags, list) and len(tags) > 0


def test_skill_command_registration_helpers():
    """Exercise real Hermes skill command helpers for slug, collision, and platform checks."""
    frontmatter = _load_skill_frontmatter()
    name = frontmatter["name"]

    assert slugify_skill_name(name) == "cost-aware-execution"
    assert skill_command_collision_note(name) is None
    assert skill_matches_platform(frontmatter) is True
