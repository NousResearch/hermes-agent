"""Check the computer-use workflow and the individual-controls reference it links."""

import json
from pathlib import Path

SKILL = Path(__file__).resolve().parents[2] / "skills/autonomous-ai-agents/computer-use/SKILL.md"


def test_computer_use_routes_and_reference():
    body = SKILL.read_text(encoding="utf-8")
    example = json.loads(body.split("```json", 1)[1].split("```", 1)[0])
    assert example["action"] == "run_steps"
    assert 1 <= len(example["steps"]) <= 16
    assert "`references/individual.md`" in body
    assert (SKILL.parent / "references/individual.md").is_file()
    assert "accessibility controls first" in body
    assert "run_task" in body
    assert "Destructive or external actions" in body
