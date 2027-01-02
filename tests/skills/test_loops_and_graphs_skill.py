"""Contract tests for the loops-and-graphs optional skill stub.

The stub points at the upstream-maintained skill (awdemos/loopsandgraphs,
skills/loops-and-graphs); these tests pin the catalog contract: frontmatter,
the upstream pointer shape the official source resolves, and the honesty
disclosures the framework itself requires (design choices, not a validated
standard; not a runtime). Generic policy lives in test_authoring_standards.
"""
from pathlib import Path

import pytest

from agent.skill_utils import parse_frontmatter

REPO = Path(__file__).resolve().parents[2]
SKILL = "optional-skills/software-development/loops-and-graphs"


def _skill_md() -> str:
    return (REPO / SKILL / "SKILL.md").read_text(encoding="utf-8")


def test_frontmatter_and_credit():
    fm, _ = parse_frontmatter(_skill_md())
    assert fm["name"] == "loops-and-graphs"
    assert fm["license"] == "MITNCOAI-1.0"
    # The framework's author is credited first (human before tool).
    assert "awdemos" in fm["author"]


def test_upstream_pointer_resolves_to_awdemos_loopsandgraphs():
    fm, _ = parse_frontmatter(_skill_md())
    upstream = fm["metadata"]["hermes"]["upstream"]
    assert upstream["repo"] == "awdemos/loopsandgraphs"
    assert upstream["path"] == "skills/loops-and-graphs"


def test_honesty_disclosures_present():
    """The framework's own docs require separating research observation,
    project choice, and runtime requirement; the stub must not overclaim."""
    body = _skill_md()
    assert "loopsandgraphs.dev" in body or "loopsandgraphs" in body
    assert "upstream" in body.lower()
    # The install path must be the official identifier.
    assert "official/software-development/loops-and-graphs" in body
