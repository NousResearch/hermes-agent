"""Contract tests for optional-skills/research/agent-reach/SKILL.md."""

from __future__ import annotations

import re
from pathlib import Path

import hermes_yaml as yaml

REPO = Path(__file__).resolve().parents[2]
SKILL_MD = REPO / "optional-skills" / "research" / "agent-reach" / "SKILL.md"


def _parse_frontmatter(text: str) -> tuple[dict, str]:
    assert text.startswith("---\n"), "SKILL.md must start with YAML frontmatter"
    match = re.search(r"\n---\s*\n", text[3:])
    assert match is not None, "SKILL.md frontmatter must be closed with ---"
    fm = yaml.safe_load(text[3 : match.start() + 3])
    assert isinstance(fm, dict)
    return fm, text[match.end() + 3 :]


def test_agent_reach_skill_frontmatter_and_sections() -> None:
    text = SKILL_MD.read_text(encoding="utf-8")
    fm, body = _parse_frontmatter(text)

    assert fm["name"] == "agent-reach"
    assert len(fm["description"]) <= 60
    assert fm["description"].endswith(".")
    assert fm["license"] == "MIT"
    assert set(fm["platforms"]) == {"linux", "macos", "windows"}
    hermes_meta = fm["metadata"]["hermes"]
    assert hermes_meta["category"] == "research"
    assert hermes_meta["tags"]

    expected_headings = [
        "## When to Use",
        "## Prerequisites",
        "## How to Run",
        "## Quick Reference",
        "## Procedure",
        "## Pitfalls",
        "## Verification",
    ]
    positions = [body.index(heading) for heading in expected_headings]
    assert positions == sorted(positions), "sections must follow modern authoring order"


def test_agent_reach_skill_is_read_only_and_uses_native_tools() -> None:
    text = SKILL_MD.read_text(encoding="utf-8")
    assert "read-only" in text.lower()
    assert "`terminal`" in text
    assert "`web_extract`" in text
    assert "https://agent-reach.ai/mcp" in text
    assert "https://github.com/Panniantong/Agent-Reach" in text
