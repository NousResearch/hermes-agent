"""Contract checks for the optional Pi CLI delegation skill."""
from __future__ import annotations

from pathlib import Path

from agent.skill_utils import SKILL_PROMPT_DESC_LIMIT, parse_frontmatter

REPO = Path(__file__).resolve().parents[2]
SKILL_PATH = REPO / "optional-skills" / "autonomous-ai-agents" / "pi" / "SKILL.md"


def test_pi_skill_frontmatter_and_metadata():
    raw = SKILL_PATH.read_text(encoding="utf-8")
    assert raw.startswith("---")

    metadata, body = parse_frontmatter(raw)
    assert metadata["name"] == "pi"
    assert len(metadata["description"]) <= SKILL_PROMPT_DESC_LIMIT
    assert metadata["description"].endswith(".")
    assert "shroomgaze" in metadata["author"]
    assert not metadata["author"].startswith("Hermes Agent")
    assert metadata["license"] == "MIT"
    assert set(metadata["platforms"]) == {"linux", "macos", "windows"}

    hermes_meta = metadata["metadata"]["hermes"]
    assert "Pi" in hermes_meta["tags"]
    for sibling in hermes_meta["related_skills"]:
        assert (
            (REPO / "skills" / "autonomous-ai-agents" / sibling / "SKILL.md").is_file()
            or (REPO / "optional-skills" / "autonomous-ai-agents" / sibling / "SKILL.md").is_file()
        ), f"missing related skill: {sibling}"

    assert body.strip()


def test_pi_skill_documents_core_cli_modes_and_safety_rules():
    _, body = parse_frontmatter(SKILL_PATH.read_text(encoding="utf-8"))

    for required in (
        "@earendil-works/pi-coding-agent",
        "pi -p",
        "--mode json",
        "--no-session",
        "--tools read,grep,find,ls",
        "--no-approve",
        "pi auth check",
        "terminal(",
        "Done when:",
    ):
        assert required in body, f"missing required guidance: {required}"
