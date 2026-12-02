"""Skill-specific checks for the rust-glass skill.

Everything mechanical that only touches rust-glass/SKILL.md lives here;
frontmatter hardlines run on every skill via test_authoring_standards.py.
"""

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SKILL = REPO / "skills" / "software-development" / "rust-glass" / "SKILL.md"

DESCRIPTION = "Immediate-mode Rust GUI framework in Liquid Glass style."
MARKETING = re.compile(
    r"\b(powerful|comprehensive|seamless|revolutionary|cutting-edge|state-of-the-art)\b",
    re.IGNORECASE,
)
MACHINE_LOCAL = re.compile(r"/home/(?!runner\b)[a-z0-9_-]+/|[A-Z]:\\+Users\\+(?!<)")
CONTENT = SKILL.read_text(encoding="utf-8")

# Borrowed from test_authoring_standards.py so this skill is validated with the
# same rule the repo enforces, not with a second implementation.
from test_authoring_standards import _frontmatter

FENCE_RE = re.compile(r"^\s*```\s*(bash|sh|shell|zsh|console)\b", re.IGNORECASE)


def test_required_frontmatter_fields():
    fm, _ = _frontmatter(SKILL)
    missing = [f for f in ("name", "description", "version", "author", "license", "platforms") if f not in fm]
    assert not missing, f"missing frontmatter fields: {missing}"
    assert fm.get("name") == "rust-glass", "frontmatter name must match directory"
    assert fm.get("license") == "MIT", "license must be MIT"
    assert fm.get("version") == "0.1.0", "start at 0.1.0"


def test_description_hardline():
    fm, _ = _frontmatter(SKILL)
    desc = str(fm.get("description") or "")
    assert len(desc) <= 57, f"description {len(desc)} chars exceeds 57"
    assert desc.rstrip().endswith("."), "description must end with a period"
    assert not MARKETING.search(desc), "marketing word in description"


def test_related_skills_resolve():
    fm, _ = _frontmatter(SKILL)
    hermes = fm.get("metadata", {}).get("hermes", {}) or {}
    dangling = [rs for rs in (hermes.get("related_skills") or []) if rs]
    assert not dangling, f"dangling related skills: {dangling}"


def test_no_machine_local_paths():
    assert not MACHINE_LOCAL.search(CONTENT), "machine-local path in skill body"


def test_size_limit():
    assert len(CONTENT) <= 100_000, f"{len(CONTENT)} chars exceeds 100k"


def test_no_bash_line_continuation_after_comment():
    inside = False
    for i, line in enumerate(CONTENT.splitlines(), 1):
        if FENCE_RE.match(line):
            inside = not inside
            continue
        if inside and re.search(r"\\\s+#", line):
            pytest.fail(f"SKILL.md:{i}: comment after line-continuation backslash")


def test_canonical_entry_points_present():
    for needle in ("GUIDE.md", "cargo run --release -p showcase", "Headless",
                   "Liquid Glass", "cargo test"):
        assert needle in CONTENT, f"missing canonical entry point: {needle}"
