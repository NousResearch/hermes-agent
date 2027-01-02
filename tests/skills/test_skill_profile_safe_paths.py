"""Contract: shipped skills never hardcode ``~/.hermes/skills/`` for their own path.

Hardcoded ``~/.hermes/skills/<category>/<name>/...`` breaks under named profiles
(``$HERMES_HOME/skills/...``), project-local skills, and ``skills.external_dirs``.
Hand-editing the installed copy makes ``hermes skills update`` skip the skill
forever (#177274).

Shipped ``SKILL.md`` files must use ``${HERMES_SKILL_DIR}`` (substituted at load
time by ``agent.skill_preprocessing``) or ``$HERMES_HOME`` / ``HERMES_HOME`` for
snippets that run outside ``SKILL.md`` preprocessing (e.g. ``references/*.md`` or
Python imports).
"""

import re
from pathlib import Path

from agent.skill_preprocessing import preprocess_skill_content

REPO = Path(__file__).resolve().parents[2]
TREES = (REPO / "skills", REPO / "optional-skills")


def _skill_roots():
    return sorted({p.parent for tree in TREES for p in tree.rglob("SKILL.md")})


def _hardcoded_self_refs(root: Path) -> list[str]:
    """Return ``relpath:lineno: snippet`` for hardcoded ``~/.hermes/skills/...`` refs to *root*."""
    name = re.escape(root.name)
    # Match ~/.hermes/skills/.../<name> (with or without a category directory,
    # e.g. maps previously referenced ~/.hermes/skills/maps/scripts/maps_client.py).
    self_ref = re.compile(rf"~/\.hermes/skills/(?:[\w.-]+/)*{name}\b")
    hits = []
    targets = [root / "SKILL.md"]
    refs = root / "references"
    if refs.is_dir():
        targets.extend(sorted(refs.rglob("*.md")))
    for path in targets:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            for match in self_ref.finditer(line):
                hits.append(f"{path.relative_to(REPO)}:{lineno}: {match.group(0)}")
    return hits


def test_shipped_skills_do_not_hardcode_default_home_for_own_paths():
    offenders = []
    for root in _skill_roots():
        offenders.extend(_hardcoded_self_refs(root))
    assert not offenders, (
        "Shipped skills hardcode ~/.hermes/skills/ for their own directory "
        "(use ${HERMES_SKILL_DIR} in SKILL.md, or HERMES_HOME in references/Python):\n"
        + "\n".join(f"  {item}" for item in offenders)
    )


def test_skill_dir_token_expands_under_named_profile(tmp_path):
    profile_skill_dir = (
        tmp_path / "profiles" / "work" / "skills" / "research" / "grounded-citations"
    )
    raw = (REPO / "skills" / "research" / "grounded-citations" / "SKILL.md").read_text(
        encoding="utf-8"
    )
    rendered = preprocess_skill_content(
        raw, profile_skill_dir, skills_cfg={"template_vars": True, "inline_shell": False}
    )
    assert f'S="{profile_skill_dir}/scripts/sources.py"' in rendered
    assert "${HERMES_SKILL_DIR}" not in rendered
    assert "~/.hermes/skills/" not in rendered
