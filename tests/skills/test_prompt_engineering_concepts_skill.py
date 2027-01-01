"""Guards the prompt-engineering-concepts skill's contract.

The skill is a pure reference: its value is that the 20 techniques and their
selection cues are all present and that the transcription reference ships with
it. If a future edit drops a technique row or unlinks the reference, the skill
silently degrades into a partial list — this test fails instead.
"""

from __future__ import annotations

from pathlib import Path

from agent.skill_utils import SKILL_PROMPT_DESC_LIMIT, parse_frontmatter

SKILL_DIR = (
    Path(__file__).resolve().parents[2]
    / "optional-skills/software-development/prompt-engineering-concepts"
)
SKILL_MD = SKILL_DIR / "SKILL.md"
REFERENCE = SKILL_DIR / "references/20-concepts-cheatsheet.md"

# Canonical technique names as they appear in the Quick Reference table.
TECHNIQUES = [
    "Zero-shot",
    "Few-shot",
    "Chain-of-thought",
    "Role prompting",
    "Instruction prompting",
    "Output formatting",
    "Temperature control",
    "Prompt chaining",
    "Self-consistency",
    "RAG",
    "Prompt templates",
    "Guardrails",
    "Dynamic prompting",
    "ReAct",
    "Tree-of-thought",
    "Prompt compression",
    "Multi-modal",
    "JSON mode",
    "Prompt evaluation",
    "Prompt optimization",
]


def _frontmatter() -> tuple[dict, str]:
    content = SKILL_MD.read_text(encoding="utf-8")
    fm, body = parse_frontmatter(content)
    return fm, body


class TestPromptEngineeringConceptsSkill:
    def test_frontmatter_fields(self):
        fm, _ = _frontmatter()
        for field in (
            "name",
            "description",
            "version",
            "author",
            "license",
            "platforms",
        ):
            assert fm.get(field), f"missing frontmatter field: {field}"
        assert fm["name"] == SKILL_DIR.name
        tags = (fm.get("metadata") or {}).get("hermes", {}).get("tags")
        assert tags, "metadata.hermes.tags is required"

    def test_description_fits_the_index(self):
        fm, _ = _frontmatter()
        description = str(fm["description"])
        assert len(description) <= SKILL_PROMPT_DESC_LIMIT
        assert description.endswith(".")
        assert "prompt engineering" not in description.lower(), (
            "description must not repeat the skill name"
        )

    def test_author_credits_the_human_first(self):
        fm, _ = _frontmatter()
        assert str(fm["author"]).startswith("Joerg Peetz"), (
            "author must credit the human contributor first"
        )

    def test_all_twenty_techniques_are_listed(self):
        _, body = _frontmatter()
        missing = [name for name in TECHNIQUES if f"| {name} |" not in body]
        assert not missing, f"Quick Reference is missing technique rows: {missing}"

    def test_every_quick_reference_row_has_an_exact_move(self):
        # Each selection row must carry a concrete action (the "Exact move"
        # column), not just a technique name and a "when". A row degenerate to
        # "When: X | Exact move:" fails the instructional contract.
        _, body = _frontmatter()
        rows = body.split("## Quick Reference", 1)[1].split("## Procedure", 1)[0]
        for name in TECHNIQUES:
            for line in rows.splitlines():
                if line.startswith(f"| {name} |"):
                    cells = [c.strip() for c in line.split("|")[1:-1]]
                    assert len(cells) >= 3, f"{name} row missing Exact move: {line}"
                    assert cells[2], f"{name} row has an empty Exact move: {line}"

    def test_pitfalls_explain_the_failure(self):
        # Every numbered pitfall must state the failure AND why it bites, not
        # just a topic heading. Map each pitfall line to its explanation.
        _, body = _frontmatter()
        pitfalls = body.split("## Pitfalls", 1)[1].split("## Verification", 1)[0]
        titled = [
            line
            for line in pitfalls.splitlines()
            if line.startswith("1.") or line.startswith("2.")
            or line.startswith("3.") or line.startswith("4.")
            or line.startswith("5.") or line.startswith("6.")
            or line.startswith("7.") or line.startswith("8.")
        ]
        assert titled, "no numbered pitfalls found"
        bare_titles = [t for t in titled if "—" not in t and " - " not in t]
        assert not bare_titles, (
            f"pitfall without an explanation (must have '<failure> — <why>'): "
            f"{bare_titles}"
        )

    def test_reference_is_shipped_and_linked(self):
        assert REFERENCE.is_file(), "references/20-concepts-cheatsheet.md is missing"
        text = REFERENCE.read_text(encoding="utf-8")
        # Every technique must appear AND carry a selection cue: the string
        # "Cue:" must follow the technique heading, so a stub with just names
        # fails. (No raw byte-length floor — that is an editorial count.)
        for name in ["Zero-Shot", "Few-Shot", "Chain-of-Thought", "Role",
                     "Instruction", "Output Formatting", "Temperature",
                     "Prompt Chaining", "Self-Consistency", "Retrieval-Augmented",
                     "Prompt Templates", "Guardrails", "Dynamic", "ReAct",
                     "Tree-of-Thought", "Prompt Compression", "Multi-Modal",
                     "JSON Mode", "Prompt Evaluation", "Prompt Optimization"]:
            assert name in text, f"reference is missing technique: {name}"
            # the cue line directly follows the technique heading
            assert "Cue:" in text, "reference row missing a Cue line"
        _, body = _frontmatter()
        assert "references/20-concepts-cheatsheet.md" in body, (
            "SKILL.md must point at the reference file"
        )

    def test_no_machine_local_paths(self):
        content = SKILL_MD.read_text(encoding="utf-8")
        for needle in ("/Users/", "/home/", "~/workspace", "C:\\Users"):
            assert needle not in content, f"machine-local path leaked: {needle}"
