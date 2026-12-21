"""Contract tests for the adversarial-review optional skill.

The skill's value is a protocol the agent must be able to execute verbatim:
repo rules win, the bundled v1.1 fallback protocol ships next to SKILL.md,
and every core lens has a verdict slot. These tests pin the document
contract (frontmatter, referenced files, lens coverage) — not whether an
agent obeys the instructions. Generic policy lives in test_authoring_standards.
"""
from pathlib import Path

import pytest

from agent.skill_utils import parse_frontmatter

REPO = Path(__file__).resolve().parents[2]
SKILL = "optional-skills/software-development/adversarial-review"

# The seven core lenses of the ADVERSARIAL_REVIEW.md v1.1 standard.
CORE_LENSES = (
    "security",
    "correctness",
    "spec-compliance",
    "performance",
    "abuse",
    "operational",
    "governance",
)


def _skill_md() -> str:
    return (REPO / SKILL / "SKILL.md").read_text(encoding="utf-8")


def test_frontmatter_and_credit():
    fm, _ = parse_frontmatter(_skill_md())
    assert fm["name"] == "adversarial-review"
    assert fm["version"] == "1.1.0"
    assert fm["license"] == "MIT"
    # The standard's author is credited first (human before tool).
    assert "awdemos" in fm["author"]


def test_default_protocol_reference_ships_and_is_routed():
    """The fallback protocol must exist as a skill file and be referenced by
    a skill-relative path, so an install that copies the tree keeps it."""
    skill_dir = REPO / SKILL
    ref = skill_dir / "references" / "default-protocol.md"
    assert ref.is_file(), "references/default-protocol.md missing from the skill tree"
    body = _skill_md()
    assert "references/default-protocol.md" in body, (
        "SKILL.md must route to the bundled protocol by skill-relative path"
    )
    proto = ref.read_text(encoding="utf-8")
    assert "v1.1" in proto, "bundled protocol must declare the standard version it mirrors"
    assert "challenger" in proto.lower(), "bundled protocol must include the reviewer-challenger loop"


def test_all_core_lenses_have_verdict_slots():
    body = _skill_md()
    for lens in CORE_LENSES:
        assert f"`{lens}`" in body or f"| {lens} " in body or f"|{lens} " in body, (
            f"core lens {lens!r} missing from the Quick Reference lens table"
        )
    assert "COVERED" in body and "SKIPPED" in body, (
        "every lens must end COVERED or SKIPPED with a reason"
    )


def test_evidence_and_reconciliation_obligations_present():
    body = _skill_md()
    assert "UNVERIFIED" in body, "unconfirmed suspicions must have a named destination"
    assert "Reconcil" in body, "the challenger's verdicts must be reconciled, not silently dropped"
    assert "DISAGREE_EVIDENCE" in body and "DISAGREE_CONCERN" in body, (
        "typed disagreement labels are part of the standard's contract"
    )


def test_repo_rules_take_precedence_with_version_gate():
    """A repo's own ADVERSARIAL_REVIEW.md overrides the skill only at v1.1.0+;
    older copies lack the challenger rule and must be flagged, not followed."""
    body = _skill_md()
    assert "ADVERSARIAL_REVIEW.md" in body
    assert "1.1.0" in body or "v1.1" in body
