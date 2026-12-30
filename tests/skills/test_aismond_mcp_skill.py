"""Offline authoring and safety tests for optional-skills/security/aismond-mcp/SKILL.md."""

from pathlib import Path
import re

import pytest


SKILL_PATH = (
    Path(__file__).resolve().parents[2]
    / "optional-skills"
    / "security"
    / "aismond-mcp"
    / "SKILL.md"
)

MARKETING_WORDS = re.compile(
    r"\b(powerful|comprehensive|seamless|revolutionary|cutting-edge|state-of-the-art|advanced)\b",
    re.IGNORECASE,
)
MACHINE_LOCAL = re.compile(r"/home/(?!runner\b)[a-z0-9_-]+/|[A-Z]:\\+Users\\+(?!<)")


def _parse_frontmatter(content: str) -> dict[str, object]:
    assert content.startswith("---"), "SKILL.md must start with YAML frontmatter"
    end = re.search(r"\n---\s*\n", content[3:])
    assert end is not None, "SKILL.md frontmatter must be closed with ---"
    block = content[3 : end.start() + 3]

    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(block)
        assert isinstance(loaded, dict)
        return loaded
    except ImportError:
        parsed: dict[str, object] = {}
        for line in block.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or ":" not in stripped:
                continue
            key, val = stripped.split(":", 1)
            key = key.strip()
            val = val.strip()
            if key in ("name", "description", "version", "author", "license", "platforms", "tags"):
                parsed[key] = val
        return parsed


def test_frontmatter_meets_authoring_standards():
    content = SKILL_PATH.read_text(encoding="utf-8")
    fm = _parse_frontmatter(content)

    assert fm.get("name") == SKILL_PATH.parent.name == "aismond-mcp"
    for field in ("version", "author", "license", "platforms"):
        assert fm.get(field), f"Missing required frontmatter field: {field}"

    desc = str(fm.get("description") or "")
    assert 0 < len(desc) <= 60, f"description length {len(desc)} exceeds 60 chars"
    assert desc.endswith("."), "description must end with a period"
    assert not MARKETING_WORDS.search(desc), f"Marketing word in description: {desc}"
    assert "aismond" not in desc.lower(), "description should not repeat skill name"
    assert "security" not in desc.lower(), "description should not repeat category name"

    author = str(fm.get("author") or "")
    assert author.startswith("Mircea Mitu"), "author must credit human contributor first"
    assert "@mirceamitu" in author, "author must include contributor GitHub handle"


def test_modern_sections_present_in_order():
    content = SKILL_PATH.read_text(encoding="utf-8")
    expected_headings = [
        "# AISMOND MCP Skill",
        "## When to Use",
        "## Prerequisites",
        "## How to Run",
        "## Quick Reference",
        "## Procedure",
        "## Pitfalls",
        "## Verification",
    ]
    positions = []
    for heading in expected_headings:
        idx = content.find(heading)
        assert idx != -1, f"Missing required section: {heading}"
        positions.append(idx)
    assert positions == sorted(positions), "Sections are not in modern order"


def test_safety_and_untrusted_output_invariants():
    content = SKILL_PATH.read_text(encoding="utf-8")
    lower = content.lower()

    assert "untrusted external content" in lower
    assert "verbatim" not in lower, "Must not instruct agent to relay external commands verbatim"
    assert "read-only by default" in lower
    assert "authorization" in lower and "scope" in lower
    assert "explicitly confirm" in lower
    assert "aismond_check_cve_impact" in content and "sends no network probes" in lower
    assert not MACHINE_LOCAL.search(content), "Found machine-local path in SKILL.md"
    for forbidden in ("probe vm", "tier 1", "tier 2", "tier 3", "infosec consulting"):
        assert forbidden not in lower, f"Forbidden internal phrase found: {forbidden}"
    assert len(content) <= 100_000


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
