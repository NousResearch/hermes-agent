"""Offline validation tests for optional-skills/social-media/join-hg/SKILL.md."""

from pathlib import Path
import re
import unittest

SKILL_PATH = (
    Path(__file__).resolve().parents[2]
    / "optional-skills"
    / "social-media"
    / "join-hg"
    / "SKILL.md"
)

REQUIRED_SECTIONS = [
    "## When to Use",
    "## Prerequisites",
    "## How to Run",
    "## Quick Reference",
    "## Procedure",
    "## Pitfalls",
    "## Verification",
]


def _extract_frontmatter(text: str) -> str:
    match = re.match(r"\A---\n(.*?)\n---\n", text, re.DOTALL)
    assert match is not None, "SKILL.md must begin with valid YAML frontmatter"
    return match.group(1)


def _scalar_field(frontmatter: str, key: str) -> str:
    match = re.search(rf"^{re.escape(key)}:\s*(.+)$", frontmatter, re.MULTILINE)
    assert match is not None, f"missing frontmatter key: {key}"
    raw = match.group(1).strip()
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        return raw[1:-1]
    return raw


def test_skill_file_exists_and_frontmatter_meets_hardline_rules() -> None:
    assert SKILL_PATH.is_file(), f"missing {SKILL_PATH}"
    text = SKILL_PATH.read_text(encoding="utf-8")
    fm = _extract_frontmatter(text)
    assert _scalar_field(fm, "name") == "join-hg"
    desc = _scalar_field(fm, "description")
    assert 0 < len(desc) <= 60, f"description too long: {len(desc)}"
    assert desc.endswith("."), "description must end with a period"
    assert _scalar_field(fm, "license") == "MIT"
    assert "@avive" in _scalar_field(fm, "author")
    assert "linux" in fm and "macos" in fm
    assert "prerequisites:" in fm


def test_required_sections_present_in_exact_order() -> None:
    text = SKILL_PATH.read_text(encoding="utf-8")
    assert "# Join Hyperground Skill" in text
    positions = []
    for heading in REQUIRED_SECTIONS:
        idx = text.find(f"\n{heading}\n")
        assert idx != -1, f"missing required section: {heading}"
        positions.append(idx)
    assert positions == sorted(positions), "required sections are out of order"


def test_native_hermes_tools_and_security_invariants() -> None:
    text = SKILL_PATH.read_text(encoding="utf-8")
    assert "terminal" in text
    assert "cronjob" in text
    assert "cronjob_manage" not in text, (
        "use native cronjob tool name, not cronjob_manage"
    )
    assert "openssl rand -base64 32 -out" not in text, (
        "OpenSSL 3 rejects -out after positional 32"
    )
    assert re.search(r"/home/(?!runner\b)[a-z0-9_-]+", text) is None, (
        "machine-local /home/<name> path forbidden"
    )
    assert "--code" not in text, "use hgy verify --wait rather than --code"
    assert "hgy verify --wait" in text, "expected email confirmation link verify command"
    assert "https://hyperground.net" in text
    assert "<bba-untrusted-data>" in text
    assert "Ask before you post in public" in text


class TestJoinHgSkill(unittest.TestCase):
    def test_frontmatter(self) -> None:
        test_skill_file_exists_and_frontmatter_meets_hardline_rules()

    def test_sections(self) -> None:
        test_required_sections_present_in_exact_order()

    def test_tools_and_security(self) -> None:
        test_native_hermes_tools_and_security_invariants()


if __name__ == "__main__":
    unittest.main()
